"""``TeamDesigner`` as a kernel: turns designs into teams, drawing afresh at every episode what a ``TeamSearchConfig`` leaves random."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import warp as wp
from poke_env.data import GenData, to_id_str

from ..configs import FormatConfig, TeamSearchConfig
from ..showdown import seed_parameter_catalogs
from ..spaces import TeamDesignSpace
from .rng import Seed, below, draw, next_seed
from .state import MOVES, TEAM, Batch, old_hidden_power, old_hidden_type
from .tables import ABILITY_IDS, GENDERS, HIDDEN_TYPES, ITEM_IDS, MOVE_IDS, SPECIES, STATS, Tables

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

SIX = ("hp", *STATS)
RANDOM, DEFAULT = -1, -2  # in place of a designed value; the default ability is a species' first
ATTEMPTS = 100  # to find a species that poke-env can tell from its teammates


@lru_cache(maxsize=None)
def designs_of(gen: int) -> dict:
    """What Showdown says about a generation's teams (``tools/parity/export_designs.py``)"""
    return json.loads((Path(__file__).parent / "data" / f"gen{gen}_designs.json").read_text())


def design_space(config: TeamSearchConfig) -> TeamDesignSpace:
    use_bundled_values(config)
    return TeamDesignSpace(config)


def bundled_format(format_id: str, showdown_path: Path) -> FormatConfig:
    """A format's rules without Node"""
    gen = int(format_id[3])
    formats = designs_of(gen)["formats"]
    if format_id not in formats:
        raise ValueError(f"the Warp engine does not play {format_id!r}, only {', '.join(formats)}; use backend='showdown'")
    return FormatConfig(**formats[format_id], showdown_path=Path(showdown_path))


def use_bundled_values(config: TeamSearchConfig) -> dict:
    """Hand the package the legal values of a config's format, so that it does not ask Node for them. Returns them."""
    gen, tables = config.format.generation, Tables(config.format.generation)
    data = designs_of(gen)
    catalog, gens = data["catalog"], tuple(sorted(set(config.generations_allowed or ())))
    key = config.format.format_id, str(Path(config.format.showdown_path).resolve())
    seed_parameter_catalogs({(*key, (), ()): catalog})  # all of them, which the observation's numbers come from
    types = tuple(sorted({kind.lower() for kind in config.types_allowed or ()}))
    kept = [name for name in catalog["species"] if (not gens or data["since"][name] in gens)
            and (not types or {kind.lower() for kind in tables.species[to_id_str(name)]["types"]} & set(types))]
    allowed = set(kept)
    catalog = dict(catalog, species=kept, aliases={alias: name for alias, name in catalog["aliases"].items() if name in allowed},
                   **{key: {name: values for name, values in catalog[key].items() if name in allowed}
                      for key in ("moves", "ability", "gender", "tera_type")})
    seed_parameter_catalogs({(*key, gens, types): catalog})
    return catalog


@wp.struct
class Designs:
    seed: wp.array(dtype=Seed)
    size: int
    # The designed values, or RANDOM or DEFAULT: [slot, lane]
    species: wp.array2d(dtype=int)
    item: wp.array2d(dtype=int)
    nature: wp.array2d(dtype=int)
    ability: wp.array2d(dtype=int)
    gender: wp.array2d(dtype=int)
    happiness: wp.array2d(dtype=int)
    tera_type: wp.array2d(dtype=int)
    moves: wp.array3d(dtype=int)
    evs: wp.array3d(dtype=int)
    ivs: wp.array3d(dtype=int)
    # Limits
    level_mean: wp.float32
    level_std: wp.float32
    min_level: int
    max_level: int
    ev_cap: int
    ev_budget: int
    iv_cap: int
    iv_budget: int
    # Legal values
    all_species: wp.array(dtype=int)
    items: wp.array(dtype=int)
    natures: wp.array2d(dtype=int)
    learned: wp.array(dtype=int)
    abilities: wp.array(dtype=int)
    tera_types: wp.array(dtype=int)
    mon: wp.array2d(dtype=int)  # by species: first move, moves, first ability, abilities, first Tera type, Tera types, genders, two of them,
    # the species that it battles as, whether it has the Gigantamax factor
    confused: wp.array2d(dtype=wp.uint8)
    hidden_types: wp.array(dtype=int)


Given = wp.array(dtype=Designs)
Six = wp.types.vector(length=6, dtype=int)


@wp.func
def random(d: Given, i: int, n: int) -> int:
    seed = next_seed(d[0].seed[i])
    d[0].seed[i] = seed
    return below(draw(seed), n)


@wp.func
def unit(d: Given, i: int) -> float:
    """In (0, 1)"""
    seed = next_seed(d[0].seed[i])
    d[0].seed[i] = seed
    return (float(draw(seed) >> wp.uint32(8)) + 0.5) / 16777216.0


@wp.func(inline=False)
def allocation(d: Given, i: int, cap: int, budget: int) -> Six:
    """``sample_parameter`` of a ``stat_allocation``: spends the budget over the stats in a random order"""
    order = Six(0, 1, 2, 3, 4, 5)
    for k in range(5):
        other = 5 - k
        pick = random(d, i, other + 1)
        kept = order[other]
        order[other] = order[pick]
        order[pick] = kept
    out = Six()
    left = int(budget)
    for k in range(6):
        least = wp.max(0, left - cap * (5 - k))
        most = wp.min(cap, left)
        value = least + random(d, i, most - least + 1)
        out[order[k]] = value
        left -= value
    return out


@wp.func(inline=False)
def draw_species(d: Given, b: Batch, i: int, s: int, slot: int) -> int:
    species = int(0)
    for attempt in range(ATTEMPTS):
        species = d[0].all_species[random(d, i, d[0].all_species.shape[0])]
        clear = bool(True)
        for k in range(slot):
            clear = clear and d[0].confused[species, b[0].start_species[s, k, i]] == wp.uint8(0)
        if clear:
            break
    return species


@wp.func(inline=False)
def build(d: Given, b: Batch, i: int, s: int, slot: int):
    """``_yield_team_once`` for one Pokemon"""
    species = d[0].species[slot, i] + 0
    if species == RANDOM:
        species = draw_species(d, b, i, s, slot)
    b[0].start_species[s, slot, i] = d[0].mon[species, 9]
    b[0].gigantamax[s, slot, i] = d[0].mon[species, 10]
    level = float(d[0].level_mean)
    if d[0].level_std > 0.0:
        level += d[0].level_std * wp.sqrt(-2.0 * wp.log(unit(d, i))) * wp.cos(2.0 * wp.pi * unit(d, i))
    height = wp.clamp(int(wp.round(level)), d[0].min_level, d[0].max_level)
    b[0].level[s, slot, i] = height

    for k in range(MOVES):
        b[0].start_moves[s, slot, k, i] = d[0].moves[slot, k, i]
        b[0].start_pp[s, slot, k, i] = -1
    if d[0].moves[slot, 0, i] == RANDOM:
        first = d[0].mon[species, 0]
        count = d[0].mon[species, 1]
        for k in range(MOVES):
            b[0].start_moves[s, slot, k, i] = -1
            while k < count:
                move = d[0].learned[first + random(d, i, count)]
                new = bool(True)
                for other in range(k):
                    new = new and b[0].start_moves[s, slot, other, i] != move
                if new:
                    b[0].start_moves[s, slot, k, i] = move
                    break

    ability = d[0].ability[slot, i] + 0
    if ability == DEFAULT:
        ability = d[0].abilities[d[0].mon[species, 2]]
    elif ability == RANDOM:
        ability = d[0].abilities[d[0].mon[species, 2] + random(d, i, d[0].mon[species, 3])]
    b[0].start_ability[s, slot, i] = ability
    gender = d[0].gender[slot, i] + 0
    if gender == RANDOM:
        gender = d[0].mon[species, 7 + random(d, i, d[0].mon[species, 6])]
    b[0].start_gender[s, slot, i] = gender
    item = d[0].item[slot, i] + 0
    if item == RANDOM:
        item = d[0].items[random(d, i, d[0].items.shape[0])]
    b[0].start_item[s, slot, i] = item
    nature = d[0].nature[slot, i] + 0
    if nature == RANDOM:
        nature = random(d, i, d[0].natures.shape[0])
    b[0].raised[s, slot, i] = d[0].natures[nature, 0]
    b[0].lowered[s, slot, i] = d[0].natures[nature, 1]
    happiness = d[0].happiness[slot, i] + 0
    if happiness == RANDOM:
        happiness = random(d, i, 256)
    if b[0].gen > 8:
        tera = d[0].tera_type[slot, i] + 0
        if tera < 0:
            pick = int(0)  # the default is the first
            if tera == RANDOM:
                pick = random(d, i, d[0].mon[species, 5])
            tera = d[0].tera_types[d[0].mon[species, 4] + pick]
        b[0].tera_type[s, slot, i] = tera
    b[0].happiness[s, slot, i] = wp.where(happiness == 0, 255, happiness)  # poke-env packs 0 as if it was not given

    evs = Six()
    ivs = Six()
    for k in range(6):
        evs[k] = d[0].evs[slot, k, i]
        ivs[k] = d[0].ivs[slot, k, i]
    if evs[0] == RANDOM:
        evs = allocation(d, i, d[0].ev_cap, d[0].ev_budget)
    if ivs[0] == RANDOM:
        ivs = allocation(d, i, d[0].iv_cap, d[0].iv_budget)
    if b[0].gen < 3:  # a DV is half an IV
        for k in range(6):
            ivs[k] = ivs[k] & 30
    if evs[0] + evs[1] + evs[2] + evs[3] + evs[4] + evs[5] == 0:
        evs = Six(252, 252, 252, 252, 252, 252)  # Showdown's validator takes a team without EVs for one that did not give them
    kind = int(0)
    power = int(0)
    for k in range(6):
        place = wp.where(k == 5, 3, wp.where(k >= 3, k + 1, k))  # Hidden Power reads Speed before the special stats
        kind += (ivs[k] & 1) << place
        power += ((ivs[k] >> 1) & 1) << place
        if k > 0:
            b[0].spread[s, slot, k - 1, i] = ivs[k] + evs[k] // 4
    b[0].hidden_type[s, slot, i] = d[0].hidden_types[kind * 15 // 63]
    b[0].hidden_power[s, slot, i] = power * 40 // 63 + 30
    if b[0].gen < 3:
        b[0].hidden_type[s, slot, i] = d[0].hidden_types[old_hidden_type(ivs[1], ivs[2])]
        b[0].hidden_power[s, slot, i] = old_hidden_power(ivs[1], ivs[2], ivs[5], ivs[3])
    b[0].hp_spread[s, slot, i] = ivs[0] + evs[0] // 4
    b[0].start_hp[s, slot, i] = -1
    b[0].start_status[s, slot, i] = 0
    b[0].shiny[s, slot, i] = 0


@wp.kernel
def _build(d: Given, b: Batch, side: int, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        b[0].size[side, i] = d[0].size
        for slot in range(d[0].size):
            build(d, b, i, side, slot)


class TeamDesigns:
    """The designs of an engine's lanes, and the teams they become. ``values`` holds their arrays on the host until ``give`` sends them."""

    def __init__(self, engine, config: TeamSearchConfig, seeds: np.ndarray):
        if config.team_size > TEAM:
            raise ValueError(f"the Warp engine plays teams of at most {TEAM} Pokemon, not {config.team_size}; use backend='showdown'")
        self.engine, self.config, t, device = engine, config, engine.tables, engine.device
        catalog, dex, size, lanes = use_bundled_values(config), GenData.from_gen(t.gen).pokedex, config.team_size, engine.lanes
        self.natures = {name: k for k, name in enumerate(catalog["nature"])}
        d, number = Designs(), lambda values: wp.array(np.array(values), dtype=int, device=device)  # noqa: E731
        d.size, d.level_mean, d.level_std, d.min_level = size, config.level_mean, config.level_std, config.format.min_level
        d.max_level = min(config.format.max_level, 100)
        d.ev_cap, d.ev_budget, d.iv_cap, d.iv_budget = config.ev_per_stat_cap, config.ev_budget, config.iv_max, config.iv_budget
        row = lambda name: t.species_id[to_id_str(name)]  # noqa: E731
        d.all_species = number([row(name) for name in catalog["species"] if catalog["moves"][name]])  # Pokestar Studios props have none
        d.items = number([ITEM_IDS[to_id_str(item)] if item else 0 for item in catalog["item"]])
        places = {stat: k + 1 for k, stat in enumerate(STATS)}
        pairs = [t.natures[(name or "serious").lower()] for name in catalog["nature"]]  # Gens 1 and 2 have none
        d.natures = number([(places[up], places[down]) if up != down else (0, 0) for up, down in pairs])
        d.hidden_types = number([t.type_id.get(name, 0) for name in HIDDEN_TYPES])
        mon, learned, known, tera_types = np.zeros((len(SPECIES), 11), np.int32), [], [], []
        bases, parts = {}, {}
        for name in catalog["species"]:
            moves, kinds = catalog["moves"][name], [t.type_id[kind] for kind in catalog["tera_type"][name] if kind]
            abilities, genders = [ABILITY_IDS[to_id_str(x or "noability")] for x in catalog["ability"][name]], [GENDERS[x] for x in catalog["gender"][name]]
            genders += [0] * (2 - len(genders))
            mon[row(name)] = [len(learned), len(moves), len(known), len(abilities), len(tera_types), len(kinds), len(catalog["gender"][name]),
                *genders,
                              row(name.removesuffix("-Gmax")), name.endswith("-Gmax")]
            known += abilities
            tera_types += kinds
            learned += [MOVE_IDS[to_id_str(move)] for move in moves]
            bases.setdefault(to_id_str(dex.get(to_id_str(name), {}).get("baseSpecies", name)), []).append(row(name))
            parts[row(name)] = {to_id_str(name), *map(to_id_str, name.split("-"))}
        confused = np.zeros((len(SPECIES),) * 2, np.uint8)  # ``species_are_trackable`` of each pair
        for k, names in parts.items():
            for name in names:
                confused[bases.get(name, []), k] = 1
        d.mon, d.learned, d.abilities, d.tera_types = number(mon), number(learned), number(known), number(tera_types or [0])
        d.confused = wp.array(confused | confused.T, dtype=wp.uint8, device=device)

        default = dict(species=RANDOM, item=0, nature=self.natures["Serious" if t.gen > 2 else None], ability=DEFAULT, gender=RANDOM, happiness=255, tera_type=DEFAULT,
            moves=RANDOM,
                       evs=RANDOM, ivs=config.format.iv_max)
        modes = dict(species=config.species, item=config.items, nature=config.natures, ability=config.abilities, gender=config.gender,
                     happiness=config.happiness, tera_type=config.tera_types, moves=config.moves, evs=config.evs, ivs=config.ivs)
        wide = dict(moves=(size, MOVES), evs=(size, 6), ivs=(size, 6))
        self.values = {name: np.full((*wide.get(name, (size,)), lanes), RANDOM if modes[name].value == "random" else value, np.int32)
                       for name, value in default.items()}
        self.arrays, self._given = d, None
        self.give({})
        self.reseed(seeds)

    def reseed(self, seeds: np.ndarray):
        self.arrays.seed = wp.array(np.asarray(seeds, np.uint32), dtype=Seed, device=self.engine.device)
        self._given = wp.array([self.arrays], dtype=Designs, device=self.engine.device)

    def give(self, designs: dict[int, dict]):
        """Set the designs of these lanes, members of the ``TeamDesignSpace``"""
        lanes = {}
        for lane, design in designs.items():
            lanes.setdefault(id(design), (design, []))[1].append(lane)
        for design, at in lanes.values():
            for slot in range(self.arrays.size):
                for name, value in design.get(f"pokemon_{slot}", {}).items():
                    self.values[name][(slot, slice(None), at) if name in ("moves", "evs", "ivs") else (slot, at)] = self._row(name, value)
        for name, value in self.values.items():
            setattr(self.arrays, name, wp.array(value, dtype=int, device=self.engine.device))
        if self._given is not None:
            self._given = wp.array([self.arrays], dtype=Designs, device=self.engine.device)

    def _row(self, name: str, value):
        if name == "moves":
            return np.array([MOVE_IDS[to_id_str(move)] for move in value] + [-1] * (MOVES - len(value)))
        if name in ("evs", "ivs"):
            return np.array([value[stat] for stat in SIX])
        if name == "item":
            return ITEM_IDS[to_id_str(value)] if value else 0
        if name in ("species", "ability"):
            return (ABILITY_IDS if name == "ability" else self.engine.tables.species_id)[to_id_str(value or "noability")]
        if name == "tera_type":
            return self.engine.tables.type_id[value]
        return value if name == "happiness" else {"nature": self.natures, "gender": GENDERS}[name][value]

    def fill(self, batch: wp.array, side: int, mask: wp.array):
        """Write the teams of the lanes in ``mask`` to a side of a batch"""
        wp.launch(_build, dim=self.engine.lanes, inputs=[self._given, batch, side, mask], device=self.engine.device)
