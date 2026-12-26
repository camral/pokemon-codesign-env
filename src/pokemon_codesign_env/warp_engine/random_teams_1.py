"""Showdown's generator of random teams for Gen 1 (data/random-battles/gen1/teams.ts) as a kernel. Its data has moves in four lists per Pokemon, no
roles."""

import numpy as np
import warp as wp

from .random_teams import hit_points
from .rng import Seed, below, draw, next_seed
from .state import MOVES, TEAM, Batch, old_hidden_power, old_hidden_type
from .tables import GENDERS, HIDDEN_TYPES, MOVE_IDS, A, M

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

LISTS = ("comboMoves", "exclusiveMoves", "essentialMoves", "moves")
COMBO, EXCLUSIVE, ESSENTIAL, POOL = range(len(LISTS))
LONGEST = 9  # moves in a list
SPAMMED = ("Electric", "Psychic", "Water", "Ice", "Ground", "Fire")  # of these a team has at most two weaknesses each
Slots = wp.types.vector(length=TEAM, dtype=int)
Bag = wp.types.vector(length=LONGEST, dtype=int)


@wp.struct
class Generator:
    # Data, by Pokemon in the order of the original's pool
    species: wp.array(dtype=int)
    level: wp.array(dtype=int)
    gender: wp.array(dtype=int)
    hp: wp.array(dtype=int)
    kinds: wp.array(dtype=int)  # bits of its types
    weak: wp.array(dtype=int)  # bits of SPAMMED
    length: wp.array2d(dtype=int)  # [mon, LISTS]
    listed: wp.array3d(dtype=int)  # [mon, LISTS, LONGEST]: rows of moves
    physical: wp.array(dtype=int)  # by the row of a move: whether it uses Attack
    hidden_types: wp.array(dtype=int)
    types: int
    # Work, per lane
    seed: wp.array(dtype=Seed)
    bag: wp.array2d(dtype=wp.int16)
    rejected: wp.array2d(dtype=wp.int16)
    moves: wp.array2d(dtype=int)
    size: wp.array(dtype=int)
    failed: wp.array(dtype=int)


Gen = wp.array(dtype=Generator)


@wp.func
def random(g: Gen, i: int, n: int) -> int:
    seed = next_seed(g[0].seed[i])
    g[0].seed[i] = seed
    return below(draw(seed), n)


@wp.func
def knows(g: Gen, i: int, move: int) -> bool:
    for k in range(g[0].size[i]):
        if g[0].moves[k, i] == move:
            return True
    return False


@wp.func
def add(g: Gen, i: int, move: int):
    if not knows(g, i, move):
        g[0].moves[g[0].size[i], i] = move
        g[0].size[i] = g[0].size[i] + 1


@wp.func(inline=False)
def random_set(g: Gen, b: Batch, i: int, s: int, slot: int, mon: int):
    """``randomSet``, written to the battle's team"""
    g[0].size[i] = 0
    count = g[0].length[mon, COMBO]
    if count > 0 and count <= MOVES:
        if random(g, i, 2) < 1:
            for k in range(count):
                add(g, i, g[0].listed[mon, COMBO, k])
    if g[0].size[i] < MOVES and g[0].length[mon, EXCLUSIVE] > 0:
        add(g, i, g[0].listed[mon, EXCLUSIVE, random(g, i, g[0].length[mon, EXCLUSIVE])])
    for k in range(g[0].length[mon, ESSENTIAL]):
        if g[0].size[i] < MOVES:
            add(g, i, g[0].listed[mon, ESSENTIAL, k])
    bag = Bag()
    left = int(g[0].length[mon, POOL])
    for k in range(left):
        bag[k] = g[0].listed[mon, POOL, k]
    while left > 0 and g[0].size[i] < MOVES:
        drawn = random(g, i, left)
        add(g, i, bag[drawn])
        left -= 1
        bag[drawn] = bag[left]

    size = g[0].size[i] + 0
    level = g[0].level[mon]
    hp_ev = int(255)  # enough for four Substitutes
    if knows(g, i, M.substitute):
        while hp_ev > 3:
            if hit_points(g[0].hp[mon], 30, hp_ev, level) % 4 != 0:
                break
            hp_ev -= 4
    uses_attack = knows(g, i, M.mimic) or knows(g, i, M.transform)
    for k in range(size):
        uses_attack = uses_attack or g[0].physical[g[0].moves[k, i]] != 0
    attack = wp.where(uses_attack, 30, 2)
    b[0].hp_spread[s, slot, i] = 30 + hp_ev // 4
    for stat in range(5):
        b[0].spread[s, slot, stat, i] = 30 + 255 // 4
    if not uses_attack:
        b[0].spread[s, slot, 0, i] = attack
    b[0].hidden_type[s, slot, i] = g[0].hidden_types[old_hidden_type(attack, 30)]
    b[0].hidden_power[s, slot, i] = old_hidden_power(attack, 30, 30, 30)

    for k in range(size - 1):
        other = k + random(g, i, size - k)
        move = g[0].moves[k, i] + 0
        g[0].moves[k, i] = g[0].moves[other, i] + 0
        g[0].moves[other, i] = move
    for k in range(MOVES):
        b[0].start_moves[s, slot, k, i] = -1
        if k < size:
            b[0].start_moves[s, slot, k, i] = g[0].moves[k, i]
        b[0].start_pp[s, slot, k, i] = -1
    b[0].shiny[s, slot, i] = 0
    b[0].start_hp[s, slot, i] = -1
    b[0].start_status[s, slot, i] = 0
    b[0].start_species[s, slot, i] = g[0].species[mon]
    b[0].start_item[s, slot, i] = 0
    b[0].start_ability[s, slot, i] = A.noability
    b[0].level[s, slot, i] = level
    b[0].start_gender[s, slot, i] = g[0].gender[mon]
    b[0].happiness[s, slot, i] = 255
    b[0].raised[s, slot, i] = 0
    b[0].lowered[s, slot, i] = 0


@wp.func(inline=False)
def crowded(g: Gen, mon: int, chosen: Slots, size: int) -> bool:
    """Whether the team has two of one of its types or weaknesses already, or a Pokemon of level 100 as this one is"""
    for kind in range(g[0].types):
        alike = int(0)
        weak = int(0)
        for k in range(size):
            alike += (g[0].kinds[chosen[k]] >> kind) & 1
            weak += (g[0].weak[chosen[k]] >> kind) & 1
        if (((g[0].kinds[mon] >> kind) & 1) != 0 and alike >= 2) or (((g[0].weak[mon] >> kind) & 1) != 0 and weak >= 2):
            return True
    if g[0].level[mon] == 100:
        for k in range(size):
            if g[0].level[chosen[k]] == 100:
                return True
    return False


@wp.func(inline=False)
def random_team(g: Gen, b: Batch, i: int, s: int):
    """``randomTeam``"""
    random(g, i, g[0].types)  # the type of a Monotype team
    left = int(g[0].species.shape[0])
    for k in range(left):
        g[0].bag[k, i] = wp.int16(k)
    size = int(0)
    refused = int(0)
    chosen = Slots()
    while left > 0 and size < TEAM:
        drawn = random(g, i, left)
        mon = int(g[0].bag[drawn, i])
        left -= 1
        g[0].bag[drawn, i] = wp.int16(int(g[0].bag[left, i]))
        if crowded(g, mon, chosen, size):
            g[0].rejected[refused, i] = wp.int16(mon)
            refused += 1
            continue
        random_set(g, b, i, s, size, mon)
        chosen[size] = mon
        size += 1
    while size < TEAM and refused > 0:
        drawn = random(g, i, refused)
        mon = int(g[0].rejected[drawn, i])
        refused -= 1
        g[0].rejected[drawn, i] = wp.int16(int(g[0].rejected[refused, i]))
        random_set(g, b, i, s, size, mon)
        size += 1
    g[0].failed[i] = int(size < TEAM)
    b[0].size[s, i] = size


@wp.kernel
def generate(g: Gen, b: Batch, side: int, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        random_team(g, b, i, side)


def build(engine, seeds: np.ndarray) -> Generator:
    t, lanes, device = engine.tables, engine.lanes, engine.device
    g, mons = Generator(), t.random["mons"]
    number = lambda values, dtype=int: wp.array(np.array(values), dtype=dtype, device=device)  # noqa: E731
    species, types = [t.species[name] for name in mons], t.type_id

    def weak(kinds, attack) -> bool:
        return not any(t.immune[types[attack], types[kind]] for kind in kinds) and sum(t.effect[types[attack], types[kind]] for kind in kinds) > 0
    g.species, g.level = number([t.species_id[name] for name in mons]), number([mon["level"] for mon in mons.values()])
    g.gender, g.hp = number([GENDERS.get(mon["gender"], -1) for mon in species]), number([mon["baseStats"]["hp"] for mon in species])
    g.kinds = number([sum(1 << types[kind] for kind in mon["types"]) for mon in species])
    g.weak = number([sum(1 << k for k, attack in enumerate(SPAMMED) if weak(mon["types"], attack)) for mon in species])
    g.length = number([[len(mon[name]) for name in LISTS] for mon in mons.values()])
    g.listed = number([[[*(MOVE_IDS[move] for move in mon[name]), *[0] * (LONGEST - len(mon[name]))] for name in LISTS] for mon in mons.values()])
    g.physical = number([name in t.random["physical"] for name in MOVE_IDS])
    g.hidden_types, g.types = number([types.get(name, 0) for name in HIDDEN_TYPES]), len(types)
    g.seed = wp.array(np.asarray(seeds, np.uint32), dtype=Seed, device=device)
    g.bag, g.rejected = (wp.zeros((len(mons), lanes), dtype=wp.int16, device=device) for _ in range(2))
    g.moves = wp.zeros((MOVES, lanes), dtype=int, device=device)
    g.size, g.failed = (wp.zeros(lanes, dtype=int, device=device) for _ in range(2))
    return g
