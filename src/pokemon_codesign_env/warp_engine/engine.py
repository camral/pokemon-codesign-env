"""Gen 4 singles battles in Warp, equal to Pokemon Showdown's: a batch of battles, its kernels and the arrays they work on.

Each kernel function follows the Showdown function named in its docstring, including every random draw it takes and their order,
so a battle with the same seed, teams and choices stays equal to the real simulator. The rules are in ``state``, ``events``, ``effects``,
``damage``, ``hits``, ``moves`` and ``turn``, each building on the ones before it.
"""

import numpy as np
import warp as wp

from .messages import ENDS, STARTS, Script, preview_lines
from .rng import Seed
from .state import MOVES, NUMBERS, STATE, TEAM, TEAMS, Batch, Battles
from .tables import ABILITY_IDS, CONDITIONS, GENDERS, ITEM_IDS, MOVE_IDS, STATS, STATUS, Tables
from .turn import MOVE, NO_ACTION, SWITCH, TERA, WAIT, choose, legal, start_battle  # noqa: F401

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})
SKIP = -2
ACTIONS = MOVES + TEAM  # 0-3 use a move, 4-9 switch to that party position
ALL_ACTIONS = TERA + MOVES  # from Gen 6 also 10-25: a move with one of the mechanics of poke-env's action space, of which 22-25 Terastallize



def action_count(gen: int) -> int:
    """The size of poke-env's action space: Gens 6 to 9 each add a mechanic that a move can be used with"""
    return ACTIONS + MOVES * max(0, gen - 5)


@wp.kernel
def _start(b: Batch, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        start_battle(b, i)


@wp.kernel
def _step(b: Batch, actions: wp.array2d(dtype=int)):
    i = wp.tid()
    if actions[0, i] == SKIP:
        b[0].log_length[i] = 0
        return
    choose(b, i, actions[0, i], actions[1, i])


@wp.kernel
def _legal(b: Batch, out: wp.array3d(dtype=int)):
    s, action, i = wp.tid()
    out[s, action, i] = int(b[0].ended[i] == 0 and legal(b, i, s, action))


@wp.kernel
def _random_actions(b: Batch, key: int, actions: wp.array2d(dtype=int)):
    s, i = wp.tid()
    count = int(0)
    options = wp.where(b[0].gen < 6, ACTIONS, ALL_ACTIONS)
    for action in range(options):
        count += int(legal(b, i, s, action))
    chosen = int(NO_ACTION)
    if count > 0:
        pick = int(wp.randi(wp.rand_init(key, 2 * i + s), 0, count))
        for action in range(options):
            if legal(b, i, s, action):
                if pick == 0:
                    chosen = action
                pick -= 1
    actions[s, i] = chosen


@wp.kernel
def _restart_ended(b: Batch, count: wp.array(dtype=int)):
    i = wp.tid()
    if b[0].ended[i] != 0:
        wp.atomic_add(count, 0, 1)
        start_battle(b, i)


class Engine:
    """A batch of battles. ``teams[lane][side]`` lists dicts of species, level, nature, ivs, evs and moves, and optionally ability, item, gender,
    happiness, teraType, gigantamax (Showdown ids), and the hp, status and pp to start with. ``hpType`` is the type of its Hidden Power if the
    IVs do not say. Fainted Pokemon come last. Without ``teams``, fill in the arrays of
    ``state.TEAMS`` and ``reset``. With ``preview`` the battles have a Team Preview, where ``start_order`` is what the players chose."""

    def __init__(self, teams: list | None, seeds: np.ndarray, gen: int = 4, device=None, preview: bool = False):
        self.tables, self.device, self.lanes, self.preview = Tables(gen), wp.get_device(device), len(seeds), preview
        t, b = self.tables, Battles()
        for name in ("effect", "immune", "condition_immune", "hook", "spec", "listed", "kinds", "duration", "no_copy", "species_table",
                     "species_stats", "base_species", "z_moves", "z_by_type", "z_users", "residual", "plate_forme", "metronome_pool"):
            setattr(b, name, self.array(getattr(t, name)))
        b.move, b.ability_table, b.item_table = self.array(t.moves), self.array(t.ability), self.array(t.item)
        b.announced = self.array([(name in STARTS) + 2 * (name in ENDS) for name in CONDITIONS])
        for name in NUMBERS:
            setattr(b, name, t.no_type if name == "no_type" else t.type_id.get(name.capitalize(), -1))
        b.gen, b.preview = gen, int(preview)
        self.sheet_names = tuple(TEAMS)
        for name, value in (self.team_arrays(teams) if teams else {}).items():
            setattr(b, name, self.array(value))
        for name, shape in TEAMS.items() if not teams else ():
            setattr(b, name, wp.zeros((*shape, self.lanes), dtype=int, device=self.device))
        if not teams:
            b.start_order.assign(np.tile(np.arange(TEAM)[None, :, None], (2, 1, self.lanes)))
        for name, shape in STATE.items():
            setattr(b, name, wp.zeros((*shape, self.lanes), dtype=int, device=self.device))
        b.seed = wp.array(np.asarray(seeds, dtype=np.uint32), dtype=Seed, device=self.device)
        self.battles, self._batch = b, wp.array([b], dtype=Battles, device=self.device)
        if teams:
            self.reset()

    def array(self, value):
        return wp.array(np.ascontiguousarray(value), dtype=int, device=self.device)

    def team_arrays(self, teams) -> dict[str, np.ndarray]:
        t, count = self.tables, len(teams)
        shape = (count, 2, TEAM)
        out = {name: np.zeros(shape, np.int32) for name in ("level", "hp_spread", "start_gender", "happiness", "hidden_type", "hidden_power",
                                                            "start_ability", "raised", "lowered", "shiny", "start_species",
                                                            "start_item", "tera_type", "gigantamax")}
        out |= dict(size=np.zeros((count, 2), np.int32), spread=np.zeros((*shape, len(STATS)), np.int32),
                    start_moves=np.full((*shape, MOVES), -1, np.int32), start_pp=np.full((*shape, MOVES), -1, np.int32),
                    start_order=np.tile(np.arange(TEAM, dtype=np.int32), (count, 2, 1)), start_hp=np.full(shape, -1, np.int32),
                    start_status=np.zeros(shape, np.int32))
        for lane, sides in enumerate(teams):
            for s, team in enumerate(sides):
                out["size"][lane, s] = len(team)
                for slot, mon in enumerate(team):
                    at = lane, s, slot
                    species = t.species[mon["species"]]
                    plus, minus = t.natures[mon["nature"]]
                    if t.gen < 3:  # a DV is half an IV
                        mon = dict(mon, ivs={stat: iv & 30 for stat, iv in mon["ivs"].items()})
                    kind, power = t.hidden_power(mon["ivs"])
                    row = dict(level=mon["level"], hp_spread=mon["ivs"]["hp"] + mon["evs"]["hp"] // 4,
                               start_gender=GENDERS.get(mon.get("gender") or species["gender"], -1),
                               happiness=mon.get("happiness", 255), shiny=bool(mon.get("shiny")), hidden_type=t.type_id.get(mon.get("hpType") or kind, 0),
                               hidden_power=power, start_ability=ABILITY_IDS[mon.get("ability")
                                       or "noability"], raised=STATS.index(plus) + 1 if plus != minus else 0,
                               lowered=STATS.index(minus) + 1 if plus != minus else 0, start_species=t.species_id[mon["species"]],
                               start_item=ITEM_IDS[mon["item"]] if mon.get("item") else 0, gigantamax=bool(mon.get("gigantamax")),
                               tera_type=t.type_id[mon.get("teraType") or species["types"][0]] if t.gen == 9 else 0)
                    for name, value in row.items():
                        out[name][at] = value
                    out["spread"][at] = [mon["ivs"][stat] + mon["evs"][stat] // 4 for stat in STATS]
                    out["start_moves"][at][:len(mon["moves"])] = [MOVE_IDS[name] for name in mon["moves"]]
                    out["start_hp"][at], out["start_status"][at] = mon.get("hp", -1), STATUS[mon.get("status", "")]
                    out["start_pp"][at][:len(mon["moves"])] = mon.get("pp", -1)
        return {name: np.moveaxis(value, 0, -1) for name, value in out.items()}

    def reset(self, mask=None):
        """Start the battles of ``mask``, or all, with the teams in place"""
        mask = np.ones(self.lanes, dtype=bool) if mask is None else mask
        mask = mask if isinstance(mask, wp.array) else wp.array(mask, dtype=bool, device=self.device)
        wp.launch(_start, dim=self.lanes, inputs=[self._batch, mask], device=self.device)

    def step(self, actions: wp.array):
        """Play ``actions[side, lane]`` until each battle asks for another choice or ends. A battle with SKIP waits."""
        wp.launch(_step, dim=self.lanes, inputs=[self._batch, actions], device=self.device)

    def lines(self, lanes=None, players=("Player 1", "Player 2")) -> list[list[str]]:
        """What Showdown's log says about the last step (or the start) of these battles"""
        b, lanes = self.battles, range(self.lanes) if lanes is None else lanes
        log, length = b.log.numpy(), b.log_length.numpy()
        facts = np.stack([getattr(b, name).numpy() for name in ("start_species", "level", "gender", "shiny")], -1)
        return [Script(self.tables, facts[:, :, k], players).lines(log[:, :length[k], k].T) for k in lanes]

    def previews(self) -> list[list[str]]:
        """What Showdown's log says at Team Preview, nothing in battles without one"""
        if not self.preview:
            return [[]] * self.lanes
        size, facts = self.battles.size.numpy(), np.stack([getattr(self.battles, name).numpy() for name in
                                                           ("start_species", "level", "gender", "start_item")], -1)
        return [preview_lines(self.tables, [facts[s, :size[s, k], k] for s in range(2)]) for k in range(self.lanes)]

    def legal(self) -> wp.array:
        """``[side, action, lane]``: 1 where a side may choose the action now"""
        out = wp.zeros((2, ACTIONS if self.tables.gen < 6 else ALL_ACTIONS, self.lanes), dtype=int, device=self.device)
        wp.launch(_legal, dim=out.shape, inputs=[self._batch, out], device=self.device)
        return out
