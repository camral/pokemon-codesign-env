"""The Warp engine must stay equal to the real Showdown simulator, state and generator, at every decision of battles between random choices."""

import json
import logging
import os
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from poke_env.battle import Battle, Move, Pokemon  # noqa: E402
from poke_env.data import to_id_str  # noqa: E402
from poke_env.environment import SinglesEnv  # noqa: E402
from poke_env.player import MaxBasePowerPlayer, Player, SimpleHeuristicsPlayer  # noqa: E402
from poke_env.player.battle_order import SingleBattleOrder  # noqa: E402

from pokemon_codesign_env.configs import FormatConfig  # noqa: E402
from pokemon_codesign_env.envs.base import HumanVisibleSinglesEnv  # noqa: E402
from pokemon_codesign_env.envs.pokemon_league_env import LEAGUE_STATE_PREFIX, STATUS_CODES, LeagueTeam  # noqa: E402
from pokemon_codesign_env.envs.pokemon_league_env import _snapshot_team, get_pokemon_league  # noqa: E402
from pokemon_codesign_env.observations import HumanVisibleBattleEncoder  # noqa: E402
from pokemon_codesign_env.protocol import Gen4ProtocolAdapter  # noqa: E402
from pokemon_codesign_env.spaces import species_are_trackable  # noqa: E402
from pokemon_codesign_env.team_pool import validate_team_batch  # noqa: E402
from pokemon_codesign_env.warp_engine import league, play, random_teams  # noqa: E402
from pokemon_codesign_env.bundled import designs_of  # noqa: E402
from pokemon_codesign_env.warp_engine.random_teams import RandomTeams  # noqa: E402
from pokemon_codesign_env.warp_engine.sheets import read_sheet  # noqa: E402
from pokemon_codesign_env.warp_engine.state import NO_MOVE, TEAMS  # noqa: E402
from pokemon_codesign_env.warp_engine.turn import WAIT  # noqa: E402
from pokemon_codesign_env.warp_engine.engine import MOVE, MOVES, NO_ACTION, SWITCH, TEAM, Engine  # noqa: E402
from pokemon_codesign_env.warp_engine.tables import ABILITY_IDS, COLUMN, CONDITIONS, GENERATIONS, ITEM_IDS, MOVE_IDS  # noqa: E402
from pokemon_codesign_env.warp_engine.tables import SPECIES, SPORTS, STATUS, Tables  # noqa: E402
from pokemon_codesign_env.warp_engine.vector_env import SUPPORTED  # noqa: E402
from pokemon_codesign_env.warp_engine.view import Observer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHOWDOWN = ROOT / "pokemon-showdown"
BATTLES = int(os.environ.get("WARP_PARITY_BATTLES", 150))
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
REQUEST = {"wait": 0, "move": MOVE, "switch": SWITCH}


def random_team(rng: random.Random, tables: Tables, pools: dict) -> list[dict]:
    """Any species, move, ability and item. Few levels and spreads, so that speed ties are common."""
    def pick():
        item = rng.choice(pools["item"]) if rng.random() < 0.8 else ""
        name = rng.choice(pools["species"])
        if tables.species[name]["num"] in pools.get("stones", ()) and rng.random() < 0.8:
            item = rng.choice(pools["stones"][tables.species[name]["num"]])
        moves = rng.sample(pools["move"], min(rng.randint(1, 4), len(pools["move"])))
        if pools.get("crystals") and rng.random() < 0.9:
            by_type, own = pools["crystals"]
            if name in own and rng.random() < 0.7:
                item, moves[0] = own[name][0], own[name][1] if own[name][1] not in moves else moves[0]
            else:
                item = by_type.get(list(tables.type_id)[tables.moves[MOVE_IDS[rng.choice(moves)], COLUMN["type"]]], item)
        return dict(species=name, level=rng.choice(pools["level"]), nature=rng.choice(sorted(tables.natures)) if tables.gen > 2 else "serious",
                    moves=moves,
                    ability="noability" if tables.gen < 3 else rng.choice(pools["ability"] if not pools.get("own") or rng.random() < 0.1 else tables.species[name]["abilities"]),
                    item=item, happiness=rng.choice([255, 255, 0, 100]), shiny=rng.random() < 0.1,
                    gender=tables.species[name]["gender"] or rng.choice(["M", "F", ""]),
                    ivs={stat: rng.choice([0, 31, rng.randrange(32)]) for stat in STATS}, evs={stat: rng.choice([0, 0, 85, 252]) for stat in STATS},
                    **(dict(teraType=rng.choice(pools.get("tera") or list(tables.type_id))) if tables.gen == 9 else {}),
                    **(dict(gigantamax=rng.random() < 0.7) if tables.species[name].get("gMax") else {}))
    return [pick() for _ in range(rng.randint(1, 6))]


def carry_over(rng: random.Random, team: list[dict], tables: Tables) -> list[dict]:
    """Give a team what is left of it after a battle, as a hard League does"""
    for mon in team:
        most = tables.stats(mon)[0]
        mon["hp"], mon["status"] = rng.choice([0, most, rng.randint(1, most)]), rng.choice(["", *STATUS])
        mon["pp"] = [rng.randint(0, int(tables.moves[MOVE_IDS[name], COLUMN["pp"]])) for name in mon["moves"]]
        if mon["hp"] == 0:
            mon["status"] = ""
    if not any(mon["hp"] for mon in team):
        team[0]["hp"] = 1
    return sorted(team, key=lambda mon: mon["hp"] == 0)


def packed(team: list[dict], tables: Tables) -> str:
    def one(mon):
        spread = [",".join(str(mon[key][stat]) for stat in STATS) for key in ("evs", "ivs")]
        ability = mon["ability"] or "noability" * (tables.gen < 3)  # as the validator does: an empty one would become the species' first
        return "|".join([mon["species"], "", mon["item"], ability, ",".join(mon["moves"]), mon["nature"], spread[0], mon["gender"] or "",
                         spread[1], "S" if mon.get("shiny") else "", str(mon["level"]),
                         f"{mon['happiness']},{mon.get('hpType') or ''},{state(mon) if 'hp' in mon else ''},{'G' if mon.get('gigantamax') else ''},,{mon.get('teraType') or ''}"])

    def state(mon):
        digits = lambda value, size: np.base_repr(value, 36).lower().zfill(size)  # noqa: E731
        return LEAGUE_STATE_PREFIX + digits(mon["hp"], 3) + STATUS_CODES[mon["status"] or None] + "".join(digits(pp, 2) for pp in mon["pp"])
    return "]".join(map(one, team))


GENERATE = """const { Teams } = require("./dist/sim/teams"), seeds = JSON.parse(require("fs").readFileSync(0));
process.stdout.write(JSON.stringify(seeds.map(seed => Teams.generate(process.argv[1], { seed }))))"""


VALIDATED = """const { Teams } = require("./dist/sim/teams"), seeds = JSON.parse(require("fs").readFileSync(0));
const validator = require("./dist/sim/team-validator").TeamValidator.get(process.argv[1].replace("randombattle", "customgame"));
process.stdout.write(JSON.stringify(seeds.map(seed => {
    const team = Teams.unpack(Teams.pack(Teams.generate(process.argv[1], { seed }))), problems = validator.validateTeam(team);
    if (problems) throw new Error(problems.join("; "));
    return team;
})))"""  # as a battle gets them: the validator may also change a team


def random_battle_teams(seeds: list[str], gen: int = 4, script: str = GENERATE) -> list[list[dict]]:
    """The teams that Showdown generates for its random battles"""
    done = subprocess.run(["node", "-e", script, f"gen{gen}randombattle"], cwd=SHOWDOWN, input=json.dumps(seeds), capture_output=True,
                          text=True, check=True)
    move = lambda name: "hiddenpower" if name.startswith("hiddenpower") else name  # noqa: E731
    kind = lambda mon: next((name[11:].capitalize() for name in mon["moves"] if name.startswith("hiddenpower")), None)  # noqa: E731
    return [[dict(species=to_id_str(mon["species"]), level=mon["level"], nature="serious", moves=[move(to_id_str(name)) for name in mon["moves"]],
                  ability=to_id_str(mon["ability"]), item=to_id_str(mon["item"]), gender=mon["gender"], happiness=255, shiny=mon.get("shiny", False),
                  ivs=mon["ivs"], evs=mon["evs"], hpType=kind(mon), teraType=mon.get("teraType"),
                  gigantamax=mon.get("gigantamax", False)) for mon in team] for team in json.loads(done.stdout)]


def play_in_showdown(records: list[dict]) -> list[dict]:
    workers = min(8, os.cpu_count() or 1)

    def run(chunk):
        done = subprocess.run(["node", str(ROOT / "tools/parity/reference.js"), str(SHOWDOWN)], input="\n".join(map(json.dumps, chunk)),
                              capture_output=True, text=True, check=True)
        return [json.loads(line) for line in done.stdout.splitlines()]
    with ThreadPoolExecutor(workers) as pool:
        results = [result for part in pool.map(run, [records[k::workers] for k in range(workers)]) for result in part]
    return sorted(results, key=lambda result: result["id"])


SHAPES = dict(hp=(2, 6), max_hp=(2, 6), status=(2, 6), status_time=(2, 6), item=(2, 6), pp=(2, 6, 4), order=(2, 6), boosts=(2, 7), request=(2,),
              on=(2, len(CONDITIONS)), turns=(2, len(CONDITIONS)),
              data=(2, len(CONDITIONS)), ability=(2,), forme=(2,), types=(2, 2), extra_type=(2,), stat=(2, 5), speed=(2,), slot_move=(2,
                      4), last_move=(2,), last_item=(2,), legal=(2, 26),
              modified=(2, 5), last_damage=())  # these two only in Gen 1
KEPT = {"confusion", "stall", "substitute", "stockpile", "furycutter", "rollout", "iceball", "metronome", "bide", "spikes", "toxicspikes", "encore",
        "disable", "choicelock", "twoturnmove", "lockedmove", "gmaxchistrike", "residualdmg"}
UNKEPT = [k for k, name in enumerate(CONDITIONS) if name not in KEPT]
UNTIMED = [CONDITIONS.index("futuremove"), CONDITIONS.index("wish")]
IGNORED = {"rolloutstorage", "trapper", "trapped"}  # links and leftovers of Showdown that nothing reads


def party_orders(results: list[dict]) -> np.ndarray:
    """``start_order`` of the battles that Showdown began with ``orders``"""
    return np.array([[[int(x) - 1 for x in order] + list(range(len(order), 6)) for order in result["orders"]] for result in results]).transpose(1, 2, 0)


def flat(state: dict, tables: Tables) -> dict[str, np.ndarray]:
    """A reference snapshot in the engine's arrays, without the lane axis."""
    out = dict(seed=np.array([int(x) for x in state["seed"].split(",")]), turn=np.array(state["turn"]), ended=np.array(int(state["ended"])))
    out |= {name: np.zeros(shape, dtype=int) for name, shape in SHAPES.items()}
    out["slot_move"][:] = -1
    out["last_damage"] = np.array(state["lastDamage"])

    def put(s, conditions):
        for name, (duration, value) in conditions.items():
            k = CONDITIONS.index(name + "field" * (name in SPORTS and tables.gen > 5))
            out["on"][s, k], out["turns"][s, k] = 1, duration
            out["data"][s, k] = value if not isinstance(value, str) else MOVE_IDS[value]
    put(0, state["field"])
    for s, side in enumerate(state["sides"]):
        out["boosts"][s], out["request"][s] = side["boosts"], REQUEST[side["request"]]
        out["order"][s, :len(side["order"])] = side["order"]
        out["legal"][s, side["legal"]] = 1
        for slot, mon in enumerate(side["mons"]):
            out["hp"][s, slot], out["max_hp"][s, slot] = mon["hp"], mon["maxhp"]
            out["status"][s, slot], out["status_time"][s, slot] = STATUS[mon["status"]], mon["statusTime"] if mon["status"] else 0
            out["item"][s, slot] = ITEM_IDS.get(mon["item"], 0)
            out["pp"][s, slot, :len(mon["pp"])] = mon["pp"]
        put(s, side["conditions"])
        out["ability"][s], out["forme"][s], out["speed"][s] = ABILITY_IDS[side["ability"]], tables.species_id[side["species"]], side["speed"]
        out["types"][s] = [*(tables.type_id.get(kind, tables.no_type + (kind == "???")) for kind in side["types"]), tables.no_type][:2]
        out["extra_type"][s] = 1 + tables.type_id[side["added"]] if side["added"] else 0
        out["stat"][s] = side["stats"]
        out["modified"][s] = side["modified"] or 0
        out["slot_move"][s, :len(side["moves"])] = [MOVE_IDS[name] for name in side["moves"]]
        out["last_move"][s] = {"": -1, "recharge": -2}.get(side["lastMove"], MOVE_IDS.get(side["lastMove"], 0))
        out["last_item"][s] = ITEM_IDS.get(side["lastItem"], 0)
    return out


def joined(lines: list[str], side: int | None = None) -> list[str]:
    """Showdown's lines without the second copy of a line made for one side, nor a line that only the other side gets"""
    kept, k = [], 0
    while k < len(lines):
        if lines[k].startswith("|split|"):
            if lines[k + 2] or side is None or lines[k] == f"|split|p{side + 1}":
                kept.append(lines[k + 1])
            k += 3
        else:
            kept.append(lines[k])
            k += 1
    return kept


def told(lines: list[str]) -> list[str]:
    """Showdown's lines without what is no part of the battle: the preamble, times and notes"""
    if "|start" in lines:
        lines = lines[lines.index("|start") + 1:]
    lines = joined(lines)
    timed = [k for k, line in enumerate(lines) if line.startswith("|t:|")]
    dropped = {*timed, *(k - 1 for k in timed)}  # a blank comes before the time
    return [line for k, line in enumerate(lines) if k not in dropped and line and not line.startswith("|debug|")]


def compare_lines(engine: Engine, results: list[dict], decision: int) -> list[str]:
    lanes = [lane for lane, result in enumerate(results) if decision < len(result["states"])]
    problems = []
    for lane, got in zip(lanes, engine.lines(lanes)):
        expected = told(results[lane]["told"][decision])
        if got != expected:
            k = next((k for k, (x, y) in enumerate(zip(got, expected)) if x != y), min(len(got), len(expected)))
            problems.append(f"battle {lane} decision {decision} log warp {got[k:k + 2]} showdown"
                            f" {expected[k:k + 2]} after {expected[max(k - 3, 0):k]}")
    return problems


def compare(engine: Engine, results: list[dict], decision: int) -> list[str]:
    b, problems = engine.battles, []
    mine = {name: np.moveaxis(getattr(b, name).numpy().copy(), -1, 0) for name in ("turn", "ended", *(name for name in SHAPES if name != "legal"))}
    legal = np.moveaxis(engine.legal().numpy(), -1, 0)
    mine["legal"], mine["seed"] = np.pad(legal, ((0, 0), (0, 0), (0, 26 - legal.shape[-1]))), b.seed.numpy()
    mine["status"][np.moveaxis(b.fainted.numpy(), -1, 0) != 0] = 0
    mine["status_time"] = np.where(np.isin(mine["status"], [STATUS["slp"], STATUS["tox"]]), mine["status_time"], 0)
    mine["on"] = (mine["on"] != 0).astype(int)
    mine["on"][:, :, [CONDITIONS.index(name) for name in IGNORED]] = 0
    mine["data"][:, :, CONDITIONS.index("lockedmove")] = np.moveaxis(b.extra.numpy(), -1, 0)[:, :, CONDITIONS.index("lockedmove")] if engine.tables.gen > 2 else 0
    for name in ("turns", "data"):
        mine[name] = np.where(mine["on"] != 0, mine[name], 0)
    mine["data"][:, :, UNKEPT] = 0
    slot_pp, in_play = np.moveaxis(b.slot_pp.numpy(), -1, 0), np.moveaxis(b.in_play.numpy(), -1, 0)
    for lane, result in enumerate(results):
        if decision >= len(result["states"]):
            continue
        state = result["states"][decision]
        for s in range(2):
            mine["pp"][lane, s, mine["order"][lane, s, 0]] = slot_pp[lane, s]
        for name, expected in flat(state, engine.tables).items():
            got = mine[name][lane]
            if name == "turns" and engine.tables.gen > 4:  # Showdown compares turn numbers here
                expected[:, UNTIMED] = got[:, UNTIMED]
            if name in ("on", "turns", "data"):
                expected[:, [CONDITIONS.index(x) for x in IGNORED]] = 0
            if state["ended"] and name not in ("seed", "ended", "hp"):
                continue
            pairs = [(got, expected)]
            if name in ("order", "max_hp"):  # empty places have no meaning
                pairs = [(got[s][:len(side["mons"])], expected[s][:len(side["mons"])]) for s, side in enumerate(state["sides"])]
            elif name in ("ability", "forme", "types", "extra_type", "stat", "modified", "speed", "last_move", "boosts"):  # nor has the place of a fainted Pokemon
                pairs = [(got[s], expected[s]) for s in range(2) if in_play[lane, s]]
            if not all(np.array_equal(x, y) for x, y in pairs):
                where = [f"{index if name not in ('on', 'turns', 'data') else [index[0], CONDITIONS[index[1]]]}: warp {x[tuple(index)] if x.ndim else x} showdown {y[tuple(index)] if y.ndim else y}" for x, y in pairs
                         for index in np.argwhere(np.atleast_1d(x != y)).tolist()] if name != "seed" else ""
                problems.append(f"battle {lane} decision {decision} {name} {where}")
    if b.problem.numpy().any():
        problems.append(f"engine problems {np.unique(b.problem.numpy())} in {np.flatnonzero(b.problem.numpy())[:5]}")
    return problems


class PokeEnv:
    """What the Showdown backend's poke-env player makes of a battle, fed with Showdown's messages and requests instead of by a server"""

    def __init__(self, side: int, encoder, gen: int = 4):
        self.side, self.encoder, self.adapter = side, encoder, Gen4ProtocolAdapter() if gen == 4 else mock.Mock(adapt=lambda messages: messages)
        self.battle = Battle("battle-1", f"Player {side + 1}", logging.getLogger("poke-env"), gen=gen)
        self.errors, self.stuck = [], False

    def update(self, lines: list[str], request: str | None):
        try:
            for message in self.adapter.adapt([[">battle-1"], *(line.split("|") for line in joined(lines, self.side))])[1:]:
                if len(message) < 2 or message[1] == "bigerror" or message[1] in Player.MESSAGES_TO_IGNORE:
                    continue
                if message[1] == "win":
                    self.battle.won_by(message[2])
                elif message[1] == "tie":
                    self.battle.tied()
                else:
                    self.battle.parse_message(message)
        except Exception as error:  # the client drops the rest of the update
            self.errors.append(f"{type(error).__name__} {error} at {'|'.join(message)}")
        if request:
            try:
                self.battle.parse_request(json.loads(request), False)
            except AssertionError:  # poke-env cannot offer a Mimic learned by Sketch: the player never answers, and the Showdown backend times out
                self.stuck = True

    def carry(self, request: str, team: list[dict]):
        """``PokemonLeagueEnv._with_carried_pp``"""
        for mon, asked in zip(team, json.loads(request)["side"]["pokemon"]):
            own_moves = self.battle.team[asked["ident"]]._moves._base_moves
            for name, pp in zip(mon["moves"], mon.get("pp", ())):
                own_moves.setdefault(Move.retrieve_id(name), Move(Move.retrieve_id(name), self.battle.gen, raw_id=name))._current_pp = pp

    def observation(self) -> dict[str, np.ndarray]:
        mask = np.array(SinglesEnv.get_action_mask(self.battle), dtype=np.int8)
        if not mask.any():
            mask[0] = 1
        return self.encoder.encode(self.battle) | {"action_mask": mask}


def followed(players: list, results: list[dict], decision: int):
    """The players whose battle goes on at this decision and whom poke-env has not lost: battle, result, side, player"""
    for lane, result in enumerate(results):
        if players[lane] is not None and decision < len(result["states"]):
            yield from ((lane, result, side, player) for side, player in enumerate(players[lane]) if not player.stuck)


def compare_views(players: list, observers: list, results: list[dict], decision: int) -> list[str]:
    """The observations of both players against poke-env's"""
    problems = [f"more moves known than fit in battles {np.flatnonzero(observer.view.problem.numpy())[:5]}" for observer in observers
                if observer.view.problem.numpy().any()]
    mine = [{name: value.numpy() for name, value in observer.encode().items()} for observer in observers]
    for lane, result, side, player in followed(players, results, decision):
        for group, expected in player.observation().items():
            got = mine[side][group][lane]
            if not np.array_equal(got, expected):
                names = player.encoder._feature_names.get(group) or [f"action {k}" for k in range(len(expected))]
                where = [f"{names[k]}: warp {got[k]} poke-env {expected[k]}" for k in np.flatnonzero(got != expected)[:4]]
                problems.append(f"battle {lane} side {side} decision {decision} {where} after {told(result['told'][decision])} {player.errors[-1:]}")
    return problems


def compare_orders(players: list, observers: list, results: list[dict], decision: int, rules) -> list[str]:
    """What each action means, and what the opponents choose that do not draw, against poke-env's players"""
    problems, orders = [], []
    for observer in observers:
        actions = observer.view.actions
        out = wp.zeros((actions + 2, len(results)), dtype=int, device=observer.engine.device)
        wp.launch(play._orders, dim=len(results), inputs=[observer._views, observer.engine._batch, rules, out], device=out.device)
        orders.append((out.numpy(), observer.view.order.numpy()))
    for lane, result, side, player in followed(players, results, decision):
        battle, (out, order) = player.battle, orders[side]
        if result["states"][decision]["ended"]:
            continue

        def ref(order):
            if isinstance(order, SingleBattleOrder) and isinstance(order.order, Pokemon):
                return ("switch", next(k for k, mon in enumerate(battle.team.values()) if mon is order.order))
            return ("move", order.order.id, next((k for k, way in enumerate(WAYS) if k and way in str(order).split()), 0)) if isinstance(order, SingleBattleOrder) and isinstance(order.order, Move) else None

        def meaning(action):
            try:
                return ref(SinglesEnv.action_to_order(np.int64(action), battle, strict=True))
            except (ValueError, IndexError):
                return None
        with mock.patch("random.random", lambda: 0.0):
            policies = [] if battle.wait else [ref(MaxBasePowerPlayer.choose_singles_move(battle))]
            try:
                policies += [] if battle.wait else [ref(SimpleHeuristicsPlayer.choose_singles_move(battle)[0])]
            except KeyError as error:  # it cannot rate the second type "???" that Burn Up leaves: the Showdown backend would hang here
                assert error.args == ("THREE_QUESTION_MARKS",)
        expected = [*map(meaning, range(actions)), *policies]
        got = [None if x < 0 else ("switch", order[side, :, lane].tolist().index(x)) if x < play.MOVE_ORDER
               else ("move", battle.available_moves[(x - play.MOVE_ORDER) % MOVES].id, (x - play.MOVE_ORDER) // MOVES) for x in out[:len(expected), lane]]
        if got != expected:
            problems.append(f"battle {lane} side {side} decision {decision} orders warp {got} poke-env {expected}")
    return problems


class Rewards(HumanVisibleSinglesEnv):
    """The rewards of the Showdown backend, without its connections"""

    def __init__(self):
        self._reward_buffer = {}


def compare_rewards(players: list, observers: list, results: list[dict], decision: int, values: list, rewards: Rewards) -> list[str]:
    problems, device = [], observers[0].engine.device
    paid = []
    for observer, value in zip(observers, values):
        out = [wp.zeros(len(results), dtype=kind, device=device) for kind in (wp.float64, bool, bool)]
        wp.launch(play._pay, dim=len(results), inputs=[observer._views, observer.engine._batch, value, *out], device=device)
        paid.append([x.numpy() for x in out])
    for lane, result, side, player in followed(players, results, decision):
        if result["states"][decision]["ended"] and not player.battle.finished:
            continue  # poke-env dropped the update that ends the battle (e.g. Anger Point's `atk|12`): the Showdown backend would hang here
        got = tuple(x[lane].item() for x in paid[side])
        expected = (rewards.calc_reward(player.battle), *rewards.calc_term_trunc(player.battle))
        if got != expected:
            problems.append(f"battle {lane} side {side} decision {decision} reward warp {got} poke-env {expected}")
    return problems


def refuse(players: list, observers: list, results: list[dict], decision: int) -> bool:
    """Tell both sides about the choices that Showdown refused at this decision. Returns whether there were any."""
    refusals = [result["refused"][decision] if decision < len(result["choices"]) else [] for result in results]
    for n in range(max(map(len, refusals))):
        for side, observer in enumerate(observers):
            now = [refused[n] if n < len(refused) and refused[n]["side"] == f"p{side + 1}" else None for refused in refusals]
            choices = wp.array([action(x and x["choice"]) for x in now], dtype=int, device=observer.engine.device)
            wp.launch(play._refuse, dim=len(now), inputs=[observer._views, observer.engine._batch, choices], device=choices.device)
            for lane, x in enumerate(now):
                if x and players[lane] is not None:
                    players[lane][side].update([], x["request"])
    return any(refusals)


@lru_cache
def encoder_of(gen: int) -> HumanVisibleBattleEncoder:
    return HumanVisibleBattleEncoder.from_showdown(FormatConfig.from_showdown(f"gen{gen}customgame", SHOWDOWN))


@pytest.fixture(scope="session")
def encoder():
    return encoder_of(4)


WAYS = ("", "mega", "zmove", "dynamax", "terastallize")


def action(choice: str | None) -> int:
    if not choice or choice == "pass":
        return NO_ACTION
    kind, number, *way = choice.split()
    return int(number) - 1 + (MOVES if kind == "switch" else TEAM + MOVES * WAYS.index(way[0]) if way else 0)


def choice_of(action: int) -> str:
    """What Showdown calls an action of the engine"""
    if MOVES <= action < MOVES + TEAM:
        return f"switch {action - MOVES + 1}"
    slot, way = (action, 0) if action < MOVES else ((action - TEAM) % MOVES, (action - TEAM) // MOVES)
    return f"move {slot + 1} {WAYS[way]}".strip()


# Moves, abilities, items and species that act on each other, which battles with random ones seldom bring together
PLATES = ("draco dread earth fist flame icicle insect iron meadow mind sky splash spooky stone toxic zap").split()
POOLS = {
    "plain": dict(ability="runaway", item="leftovers", move="tackle surf flamethrower earthquake swordsdance growl recover quickattack"),
    "arceus": dict(species="arceus arceusrock arceusghost arceusfire arceusflying arceussteel smeargle", ability="multitype multitype levitate trace",
                   item=" ".join(["leftovers", "stickybarb", *(f"{name}plate" for name in PLATES)]),
                   move="judgment stealthrock transform conversion uturn trick thief skillswap hiddenpower toxicspikes knockoff"),
    "carried over": {},
    # Only for Gen 1
    "first locks": dict(move="wrap bind clamp firespin bide rage thrash petaldance hyperbeam dig fly skyattack metronome mirrormove haze rest hypnosis thunderwave "
                             "icebeam disable swift counter"),
    "first dolls": dict(move="substitute counter bide superfang seismictoss confuseray supersonic jumpkick highjumpkick explosion selfdestruct rest toxic leechseed "
                             "haze psywave absorb megadrain doublekick twineedle transform mimic dreameater psybeam rage recover"),
    "first stages": dict(move="agility amnesia swordsdance growl screech stringshot smokescreen sandattack doubleteam minimize thunderwave flamethrower lick haze "
                              "thrash rage reflect lightscreen slash focusenergy bodyslam psychic fissure guillotine"),
    "first walls": dict(species="cloyster mewtwo omastar", move="reflect lightscreen amnesia withdraw acidarmor barrier surf psychic tackle", level="100"),
    "first guesses": dict(move="counter tackle bodyslam hypnosis lovelykiss rest psywave dig", level="1 100 100"),
    "first copies": dict(species="ditto gastly gengar pidgey", move="transform splash icebeam nightshade tackle"),
    "carried formes": dict(species="shayminsky arceus arceusrock giratinaorigin castform", ability="multitype serenegrace forecast forewarn"),
    "random battles": {},
    "older trainers": {},  # by the rules of Gen 9, as in random Leagues
    "mega": dict(stones=True, own=True, ability="illusion truant intimidate trace moldbreaker imposter quickdraw stall shadowtag airlock cloudnine",
                 item="leftovers whiteherb quickclaw redcard ejectbutton choicescarf laggingtail lifeorb",
                 move="dragonascent pursuit uturn batonpass tackle quickattack suckerpunch swordsdance transform skillswap trick knockoff earthquake surf fakeout "
                      "protect focuspunch counter mirrorcoat trickroom explosion roar thunderwave gastroacid embargo entrainment skydrop outrage iceball encore"),
    "mega and all": dict(stones=True, own=True),
    "z moves": dict(crystals=True, own=True),
    "z status": dict(crystals=True, own=True, ability="contrary simple prankster illusion magicbounce dancer protean galvanize sheerforce pressure moldbreaker infiltrator",
                     move="memento partingshot curse sleeptalk assist copycat metronome naturepower mefirst mirrormove splash bellydrum geomancy weatherball hiddenpower "
                          "taunt disable encore torment spite grudge imprison healblock gravity throatchop snatch magiccoat protect kingsshield spikyshield banefulbunker "
                          "quickguard wideguard matblock substitute recover sunnyday raindance swordsdance teeterdance quickattack judgment electrify focusenergy destinybond"),
    "dynamax": dict(giants=True, own=True),
    "dynamax status": dict(giants=True, own=True, ability="gorillatactics illusion imposter pixilate normalize galvanize liquidvoice prankster galewings triage dancer wanderingspirit "
                                                    "cursedbody innardsout emergencyexit wimpout stall quickdraw mimicry protean contrary unseenfist gulpmissile powerconstruct",
                           item="choiceband choicescarf choicespecs assaultvest redcard ejectbutton lifeorb leftovers sitrusberry aguavberry focussash rockyhelmet weaknesspolicy "
                                "lightclay gripclaw heavydutyboots custapberry quickclaw mentalherb",
                           move="taunt torment encore disable protect feint maxguard imprison healblock throatchop gravity roar whirlwind dragontail circlethrow grassknot lowkick "
                                "heavyslam heatcrash superfang endeavor naturesmadness painsplit guardianofalola fissure sheercold destinybond grudge spite eeriespell instruct "
                                "copycat mirrormove mimic transform psychup skillswap entrainment substitute minimize electrify iondeluge weatherball terrainpulse hyperspacefury "
                                "behemothbash behemothblade dynamaxcannon wish leechseed curse bellydrum uturn batonpass courtchange defog rapidspin fakeout petaldance "
                                "teeterdance outrage fly focuspunch pursuit counter mirrorcoat metalburst bite tackle hiddenpower"),
    "gigantic": dict(giants=True, own=True, move="tackle surf flamethrower rockslide gigadrain thunderbolt icebeam ironhead crunch dragonclaw fly bugbite sludgebomb psychic "
                                                 "shadowball earthquake closecombat dazzlinggleam recover toxic uturn rapidspin defog courtchange reflect stealthrock feint copycat"),
    "previewed": {},
    "previewed ties": dict(ties=True),
    "random": {},
    "ties": dict(ties=True),  # everyone is equally fast: each order is drawn
    "ties and abilities": dict(ties=True, ability="unaware damp noguard trace speedboost baddreams intimidate snowwarning"),
    "ties and items": dict(ties=True, item="leftovers blacksludge toxicorb flameorb stickybarb lifeorb custapberry quickclaw whiteherb mentalherb"),
    "abilities": dict(ability="unaware simple damp noguard trace multitype",
                      move="transform explosion skillswap swordsdance growl bodyslam roleplay worryseed gastroacid"),
    "formes": dict(species="arceus giratina giratinaorigin ditto castform cherrim", ability="multitype levitate forecast flowergift trace",
                   item="flameplate splashplate griseousorb choicescarf ironball",
                   move="transform judgment sunnyday raindance hail knockoff trick shadowball skillswap"),
    "baton pass": dict(move="batonpass substitute swordsdance agility curse confuseray leechseed ingrain aquaring magnetrise perishsong lockon "
                            "powertrick focusenergy embargo healblock gastroacid meanlook tackle"),
    "switching": dict(move="pursuit uturn batonpass tackle healingwish lunardance memento roar whirlwind spikes stealthrock toxicspikes rapidspin "
                           "destinybond"),
    "trapping": dict(ability="arenatrap shadowtag magnetpull runaway suctioncups", item="shedshell ironball",
                     move="whirlwind roar meanlook block bind wrap firespin ingrain uturn batonpass tackle rapidspin substitute"),
    "stealing": dict(move="snatch magiccoat toxic swordsdance recover willowisp reflect taunt safeguard substitute refresh leechseed thunderwave"),
    "calling": dict(move="metronome assist sleeptalk copycat mefirst mirrormove naturepower spore rest snore mimic sketch encore disable"),
    "imprisoned": dict(move="imprison tackle surf protect recover toxic mimic transform", item="choicescarf leftovers"),
    "mirrored": dict(move="mirrormove substitute doublekick triplekick surf tackle toxic counter mirrorcoat metalburst"),
    "delayed": dict(ability="magicguard levitate sturdy", item="rowapberry jabocaberry lifeorb leftovers",
                    move="futuresight doomdesire bide counter mirrorcoat wish yawn tackle surf uturn protect endure perishsong"),
    "berries": dict(item="custapberry salacberry starfberry lansatberry micleberry sitrusberry enigmaberry figyberry lumberry occaberry jabocaberry "
                         "rowapberry leppaberry",
                    move="tackle substitute bellydrum surf fling pluck bugbite recycle trick naturalgift flamethrower spore"),
    "held items": dict(item="whiteherb focussash focusband laggingtail berryjuice choiceband choicescarf metronome mentalherb destinyknot",
                       ability="klutz unburden stickyhold simple intimidate stall",
                       move="overheat closecombat embargo trick thief knockoff attract taunt encore healblock tackle uturn"),
    "charging": dict(item="powerherb lifeorb shellbell metronome",
                     move="fly dig dive bounce shadowforce earthquake surf gust thunder solarbeam skullbash razorwind gravity lockon swift "
                          "twister whirlpool magnitude"),
    "magnet rise": dict(ability="unburden arenatrap shadowtag magnetpull noguard levitate", item="salacberry oranberry powerherb toxicorb",
                        move="magnetrise dig dive bounce toxic confuseray meanlook lockon leechseed bind taunt attract spore charge"),
    "white herbs": dict(ties=True, item="whiteherb", ability="intimidate klutz simple",
                        move="overheat closecombat growl uturn embargo trick batonpass roar"),
    "confused": dict(ability="unaware simple tangledfeet", item="persimberry",
                     move="swagger flatter confuseray mist reflect haze harden recover spikes sunnyday perishsong swordsdance acupressure"),
    "metronome": dict(item="metronome", move="helpinghand tackle surf splash protect recover sleeptalk spore metronome", ability="pressure static"),
    "mold breaker": dict(ability="moldbreaker suctioncups", move="roar whirlwind sleeptalk spore metronome tackle ingrain"),
    "crash": dict(item="chopleberry chilanberry", species="snorlax tyranitar aggron clefairy", ability="normalize hustle static",
                  move="highjumpkick jumpkick protect doubleteam dig fly sandattack"),
    "in a row": dict(move="outrage petaldance uproar rollout iceball furycutter magnitude present triplekick stockpile swallow spitup charge "
                          "thunderbolt spore minimize stomp"),
    "pp": dict(item="leppaberry", move="sketch lunardance mimic transform trumpcard spite grudge stomp minimize"),
    "field": dict(move="trickroom tailwind gravity healblock watersport mudsport luckychant lightscreen reflect mist safeguard brickbreak defog "
                       "recover tackle haze spikes thunderbolt flamethrower surf"),
    "status": dict(ability="insomnia immunity limber waterveil magmaarmor leafguard owntempo synchronize shedskin naturalcure poisonheal",
                   move="skillswap worryseed rest toxic spore thunderwave willowisp icebeam confuseray sunnyday yawn psychoshift healbell facade"),
    "accuracy": dict(ability="sandveil snowcloak tangledfeet compoundeyes hustle noguard", item="brightpowder widelens zoomlens micleberry",
                     move="sandstorm hail gravity thunder blizzard sheercold foresight miracleeye doubleteam confuseray lockon dig"),
    "absorbing": dict(ability="dryskin waterabsorb voltabsorb flashfire motordrive levitate wonderguard soundproof thickfat moldbreaker rockhead "
                              "magicguard",
                      move="surf thunderbolt flamethrower earthquake hypervoice flareblitz toxic icebeam doubleedge raindance gravity roost"),
    "contact": dict(ability="aftermath colorchange roughskin effectspore cutecharm angerpoint rivalry steadfast technician skilllink serenegrace "
                            "sniper tintedlens filter liquidooze",
                    move="gigadrain explosion drainpunch bulletseed furyattack bite megapunch slash uturn airslash"),
    "stats": dict(move="conversion conversion2 camouflage roost powerswap guardswap heartswap psychup acupressure haze swordsdance irondefense "
                       "powertrick painsplit endeavor memento"),
    "newer calls": dict(ability="stalwart propellertail soundproof static ironbarbs", item="leftovers oranberry",
                        move="copycat metronome petaldance outrage uproar rollout throatchop healbell aromatherapy toxic willowisp fly"),
    "newer foresight": dict(ability="vesselofruin beadsofruin tabletsofruin solidrock waterbubble sheerforce battery powerspot perishbody",
                            item="enigmaberry leftovers lifeorb wiseglasses", move="futuresight doomdesire uturn voltswitch splash calmmind"),
    "newer ties": dict(ties=True, item="lifeorb expertbelt widelens occaberry chilanberry colburberry babiriberry leftovers",
                               ability="tintedlens sniper filter solidrock multiscale compoundeyes analytic technician adaptability hustle",
                               move="futuresight doomdesire uturn voltswitch splash"),
    "newer moves": dict(newer=True),
    "newer rest": dict(ability="teravolt turboblaze ballfetch commander moldbreaker levitate serenegrace skilllink static sheerforce runaway",
                       item="leftovers lifeorb focussash oranberry airballoon ironball rockyhelmet kingsrock",
                       move="flameburst thousandarrows holdback pollenpuff sparklingaria orderup powershift baddybad glitzyglow sappyseed freezyfrost sparklyswirl "
                            "buzzybuzz bouncybubble sizzlyslide zippyzap floatyfall splishysplash pikapapow veeveevolley doubleironbash substitute protect "
                            "willowisp roost fly bounce tackle surf substitute scald reflect lightscreen toxic confuseray leechseed"),
    "newer power": dict(item="lifeorb leftovers ironball oranberry",
                        move="acrobatics boltbeak dragonenergy echoedvoice electroball fishiousrend hardpress heatcrash heavyslam hex lastrespects powertrip "
                             "storedpower ragefist round stompingtantrum temperflare tripleaxel venoshock ficklebeam fusionbolt fusionflare lashout "
                             "retaliate comeuppance finalgambit ruination toxic thunderwave swordsdance shellsmash coil uturn"),
    "newer types": dict(ability="moldbreaker levitate wonderguard noguard static", item="ironball leftovers expertbelt",
                        move="aurawheel ivycudgel ragingbull multiattack technoblast revelationdance photongeyser shellsidearm freezedry flyingpress "
                             "synchronoise hurricane sunsteelstrike moongeistbeam hydrosteam raindance sunnyday spectralthief swordsdance soak "
                             "conversion reflect lightscreen"),
    "newer fields": dict(ability="moldbreaker levitate insomnia runaway cloudnine", item="ironball leftovers terrainextender heavydutyboots lifeorb",
                         move="electricterrain grassyterrain mistyterrain psychicterrain magicroom wonderroom trickroom iondeluge fairylock steelroller "
                              "icespinner terrainpulse expandingforce psyblade mistyexplosion risingvoltage grassyglide secretpower naturepower camouflage "
                              "earthquake energyball thunderbolt outrage psychic bodypress yawn spore confuseray toxic rest quickattack fly dig futuresight "
                              "defog psyshock plasmafists tackle machpunch bide uturn"),
    "newer sides": dict(ability="moldbreaker levitate clearbody runaway snowwarning infiltrator", item="lightclay leftovers heavydutyboots ironball laggingtail",
                        move="stickyweb spikes toxicspikes stealthrock auroraveil reflect lightscreen quickguard wideguard craftyshield matblock courtchange "
                             "tidyup mortalspin rapidspin ceaselessedge stoneaxe defog substitute hail snowscape tailwind mist safeguard feint protect extremespeed "
                             "quickattack earthquake surf growl uturn hyperspacehole copycat metronome allyswitch rockslide brickbreak"),
    "newer shields": dict(ability="moldbreaker noguard static runaway contrary clearbody", item="leftovers powerherb lifeorb laggingtail",
                          move="banefulbunker burningbulwark kingsshield obstruct silktrap spikyshield protect detect endure tackle quickattack closecombat "
                               "thunderwave growl toxic feint shadowforce phantomforce surf uturn hyperspacehole outrage willowisp mightycleave"),
    "newer volatiles": dict(ability="moldbreaker levitate contrary runaway sturdy magicguard", item="leftovers ironball shedshell powerherb mentalherb",
                            move="noretreat octolock jawlock thousandwaves throatchop saltcure syrupbomb smackdown telekinesis glaiverush laserfocus "
                                 "dragoncheer electrify powder tarshot autotomize focusenergy hypervoice perishsong flamethrower earthquake fly gravity ingrain "
                                 "batonpass psychup transform uturn block heavyslam lowkick thunderbolt stoneedge magnetrise"),
    "newer charges": dict(ability="moldbreaker noguard levitate runaway static", item="powerherb leftovers lifeorb ejectbutton",
                          move="freezeshock iceburn geomancy phantomforce meteorbeam electroshot solarblade skydrop fly bounce dig solarbeam raindance sunnyday "
                               "gravity gust twister earthquake thunder protect substitute roar uturn metronome swift sandstorm smackdown telekinesis encore"),
    "newer items and healing": dict(ability="moldbreaker unburden stickyhold klutz liquidooze runaway gluttony", item="oranberry sitrusberry lumberry leftovers bigroot "
                                    "liechiberry salacberry choiceband lifeorb",
                                    move="healpulse floralhealing junglehealing lunarblessing purify shoreup strengthsap bestow corrosivegas incinerate poltergeist "
                                         "stuffcheeks teatime belch takeheart toxic thunderwave willowisp sandstorm grassyterrain healblock substitute closecombat "
                                         "surf bugbite fling recycle trick swordsdance growl"),
    "newer types and abilities": dict(ability="moldbreaker levitate intimidate truant plus minus trace simple static insomnia", item="leftovers ironball lifeorb",
                                      move="soak magicpowder forestscurse trickortreat reflecttype burnup doubleshock guardsplit powersplit speedswap simplebeam "
                                           "entrainment doodle coreenforcer topsyturvy venomdrench toxic swordsdance roost conversion camouflage skillswap thunderbolt "
                                           "flamethrower earthquake shadowball vinewhip rototiller flowershield gearup magneticflux substitute transform uturn synchronoise"),
    "newer turns": dict(ability="moldbreaker runaway static sturdy noguard", item="leftovers quickclaw laggingtail sitrusberry custapberry focussash",
                        move="instruct shedtail partingshot chillyreception beakblast shelltrap revivalblessing explosion memento tackle closecombat earthquake surf "
                             "quickattack counter mirrorcoat pursuit uturn batonpass substitute protect encore spore spikes gigaimpact hail swordsdance relicsong"),
    "newer damage": dict(ability="aerilate analytic aurabreak darkaura defeatist dragonsmaw fairyaura flareboost fluffy furcoat galvanize grasspelt icescales merciless "
                                 "multiscale neuroforce pixilate prismarmor punkrock refrigerate rockypayload sandforce sharpness steelworker steelyspirit strongjaw "
                                 "toughclaws toxicboost transistor waterbubble megalauncher stakeout moldbreaker normalize battery powerspot",
                         item="leftovers toxicorb flameorb lifeorb expertbelt",
                         move="tackle hypervoice bodyslam darkpulse crunch thief moonblast dazzlinggleam drainingkiss outrage dragonpulse stoneedge rockslide earthquake "
                              "ironhead flashcannon thunderbolt thunderfang surf aquatail flamethrower firepunch shadowball nightslash airslash aurasphere toxic "
                              "grassyterrain sandstorm uturn doublehit psyshock foulplay weatherball iondeluge electrify futuresight"),
    "newer move abilities": dict(ability="sheerforce infiltrator longreach unseenfist prankster galewings triage quickdraw myceliummight victorystar wonderskin heavymetal "
                                         "lightmetal liquidvoice sandrush slushrush surgesurfer moldbreaker serenegrace stench magicguard",
                                 item="lifeorb kingsrock razorfang shellbell quickclaw custapberry laggingtail widelens zoomlens leftovers",
                                 move="tackle bodyslam airslash ironhead rapidspin mortalspin ceaselessedge stoneaxe firepunch flamecharge poweruppunch triattack secretpower "
                                      "electroshot scald sparklingaria hypervoice boomburst protect substitute reflect lightscreen auroraveil hail sandstorm "
                                      "electricterrain thunderwave toxic taunt leechseed bravebird aircutter tailwind roost defog recover drainpunch heavyslam lowkick "
                                      "grassknot quickattack fakeout encore soak confuseray uturn skillswap magiccoat snatch metronome dragondarts fling"),
    "newer guards": dict(ability="magicbounce bulletproof eartheater goodasgold overcoat sapsipper wellbakedbody dazzling queenlymajesty armortail telepathy friendguard "
                                 "moldbreaker prankster damp simple contrary soundproof levitate",
                         item="leftovers sitrusberry",
                         move="spikes stealthrock toxicspikes stickyweb toxic thunderwave willowisp leechseed growl taunt encore torment roar whirlwind defog spore stunspore "
                              "sleeppowder powder shadowball energyball aurasphere earthquake energyball vinewhip flamethrower quickattack extremespeed suckerpunch "
                              "perishsong flowershield rototiller fakeout magiccoat fly dig bounce phantomforce rapidspin explosion mindblown skillswap hail sandstorm"),
    "newer hurt abilities": dict(ability="berserk angershell cottondown cursedbody electromorphosis windpower gooey tanglinghair innardsout ironbarbs justified "
                                         "lingeringaroma mummy perishbody rattled stamina steamengine thermalexchange toxicdebris wanderingspirit watercompaction "
                                         "weakarmor emergencyexit wimpout poisontouch toxicchain pickpocket magician moxie chillingneigh grimneigh beastboost "
                                         "soulheart parentalbond sheerforce moldbreaker levitate",
                                 item="leftovers sitrusberry lifeorb shellbell oranberry choicescarf",
                                 move="tackle bodyslam darkpulse crunch surf flamethrower thunderbolt shadowball leechlife uturn doublekick bulletseed closecombat "
                                      "airslash hurricane tailwind explosion toxic spikes toxicspikes futuresight highjumpkick suckerpunch dragondarts aircutter "
                                      "icywind secretpower skillswap substitute recover hyperspacehole naturesmadness curse outrage"),
    "newer stage abilities": dict(ability="contrary mirrorarmor defiant competitive opportunist guarddog rattled intimidate bigpecks fullmetalbody mindseye flowerveil "
                                          "intrepidsword dauntlessshield supersweetsyrup moody windrider ripen simple clearbody moldbreaker emergencyexit "
                                          "regenerator imposter infiltrator",
                                  item="leftovers liechiberry salacberry apicotberry whiteherb mentalherb",
                                  move="swordsdance shellsmash growl screech closecombat overheat stickyweb partingshot octolock swagger flatter curse shiftgear "
                                       "uturn batonpass roar whirlwind tailwind mist substitute superpower icywind psychup topsyturvy courtchange tackle "
                                       "skillswap memento irondefense spectralthief metronome defog"),
    "newer status abilities": dict(species="snorlax venusaur ferrothorn pecharunt miltank tyranitar", ability="comatose purifyingsalt waterbubble thermalexchange "
                                           "pastelveil sweetveil flowerveil aromaveil corrosion poisonpuppeteer synchronize insomnia screencleaner cheekpouch cudchew "
                                           "ripen harvest unnerve asoneglastrier asonespectrier protean libero gorillatactics dancer supremeoverlord swordofruin "
                                           "tabletsofruin beadsofruin vesselofruin moldbreaker poisontouch curiousmedicine",
                                   item="lumberry sitrusberry oranberry chilanberry occaberry leppaberry leftovers choiceband berryjuice liechiberry",
                                   move="toxic willowisp spore yawn thunderwave rest sleeptalk snore dreameater hex wakeupslap nightmare poisonjab attract taunt "
                                        "encore torment disable swordsdance quiverdance petaldance fierydance teeterdance flamethrower surf tackle fling bugbite "
                                        "stuffcheeks reflect lightscreen auroraveil hail sunnyday uturn skillswap gastroacid explosion"),
    "newer weather abilities": dict(species="charizard zapdos venusaur gyarados tyranitar snorlax castform cherrim ditto dragonite pikachu",
                                    ability="desolateland primordialsea deltastream orichalcumpulse hadronengine electricsurge grassysurge mistysurge psychicsurge "
                                            "mimicry protosynthesis quarkdrive drought drizzle sandstream snowwarning cloudnine forecast flowergift dryskin raindish "
                                            "solarpower chlorophyll swiftswim leafguard hydration harvest damp imposter trace wonderguard sandspit",
                                    item="leftovers heatrock terrainextender damprock lifeorb expertbelt",
                                    move="sunnyday raindance sandstorm hail snowscape electricterrain grassyterrain mistyterrain psychicterrain steelroller defog "
                                         "weatherball hydrosteam solarbeam solarblade electroshot thunder hurricane growth moonlight morningsun surf flamethrower "
                                         "icebeam thunderbolt rockslide freezedry stompingtantrum gastroacid skillswap simplebeam worryseed uturn batonpass transform "
                                         "swordsdance agility wonderroom futuresight explosion powder electrodrift stealthrock"),
    "newer gas and illusion": dict(species="weezing zoroark ditto tyranitar gyarados dragonite snorlax charizard",
                             ability="neutralizinggas illusion illusion desolateland intimidate slowstart gluttony trace airlock deltastream drought imposter download "
                                     "levitate regenerator unburden flashfire mummy wanderingspirit lingeringaroma moldbreaker prankster soulheart quarkdrive innardsout",
                             item="abilityshield leftovers sitrusberry choicescarf rockyhelmet lifeorb",
                             move="gastroacid worryseed simplebeam roleplay skillswap entrainment uturn batonpass roar partingshot coreenforcer transform "
                                  "doodle healbell soak conversion thunderwave toxic tackle surf explosion futuresight fakeout wish magicroom embargo dragontail"),
    "newer formes": dict(own=True, species="greninjabond mimikyu mimikyu cramorant cramorant morpeko eiscue eiscue zygarde zygarde10 wishiwashi wishiwashischool "
                                           "minior miniorblue miniormeteor aegislash aegislashblade darmanitan darmanitangalar darmanitanzen palafin terapagos kyogre "
                                           "groudon meloetta arceus silvally zacian zamazenta zaciancrowned ditto zoroark abomasnow castform cherrim",
                         ability="moldbreaker neutralizinggas illusion cloudnine airlock snowwarning drought imposter trace magicguard zenmode",
                         item="blueorb redorb rustedsword rustedshield leftovers sitrusberry lifeorb firememory watermemory flameplate pixieplate expertbelt utilityumbrella",
                         move="surf dive tackle ironhead kingsshield relicsong bodyslam closecombat watershuriken rollout bulletseed doublekick hail snowscape sunnyday "
                              "raindance substitute protect uturn batonpass roar transform skillswap gastroacid thunderwave yawn spore recover explosion toxic "
                              "falseswipe earthquake shadowball stoneedge stealthrock hyperbeam aurawheel swordsdance bellydrum electrodrift collisioncourse confuseray"),
    "newer tera": dict(own=True, species="ogerpon ogerponwellspring ogerponhearthflame ogerponcornerstone ogerpontealtera terapagos terapagos morpeko ditto zoroark mimikyu "
                                   "charizard arceus palafin dragonite gengar",
                 tera="Stellar Stellar Fire Water Grass Rock Flying Normal Ghost Electric", item="leftovers mirrorherb lifeorb wellspringmask hearthflamemask cornerstonemask "
                                                                                             "flameplate whiteherb choicescarf ejectpack",
                 ability="adaptability illusion imposter pixilate normalize neutralizinggas opportunist protean mimicry moldbreaker technician sheerforce colorchange magicbounce",
                 move="terablast terastarstorm ivycudgel tackle ember aquajet bulletseed aurawheel acrobatics lowkick eruption soak roost reflecttype tarshot conversion2 "
                      "forestscurse burnup doubleshock transform sunnyday raindance electricterrain grassyterrain uturn batonpass roar explosion futuresight protect "
                      "recover swordsdance growl skillswap camouflage curse thunderwave toxic pursuit struggle outrage hyperspacefury substitute"),
    "newer items": dict(species="snorlax chansey farfetchd gyarados tyranitar dragonite venusaur scyther dialga palkia giratina zapdos",
                        ability="moldbreaker intimidate simple contrary klutz unburden stickyhold runaway levitate pressure rattled protosynthesis quarkdrive drought "
                                "electricsurge grassysurge mistysurge psychicsurge ironbarbs roughskin sheerforce opportunist defiant",
                        item="airballoon rockyhelmet absorbbulb cellbattery luminousmoss snowball weaknesspolicy ejectbutton redcard keeberry marangaberry eviolite "
                             "assaultvest floatstone ringtarget safetygoggles protectivepads adrenalineorb electricseed grassyseed mistyseed psychicseed blunderpolicy "
                             "ejectpack roomservice throatspray utilityumbrella boosterenergy clearamulet covertcloak fairyfeather loadeddice mirrorherb punchingglove "
                             "adamantcrystal griseouscore lustrousglobe leek normalgem watergem icegem electricgem darkgem",
                        move="tackle surf icebeam thunderbolt closecombat firepunch bulletseed doublekick hypervoice crunch earthquake moonblast knockoff trick fling "
                             "swordsdance shellsmash growl icywind overheat partingshot uturn dragontail roar batonpass substitute sandstorm raindance sunnyday "
                             "trickroom magicroom embargo gravity spore stunspore toxic thunderwave electricterrain grassyterrain mistyterrain psychicterrain "
                             "futuresight explosion heavyslam lowkick recycle seismictoss outrage hurricane zapcannon bite octolock thief skillswap"),
    "newer effects": dict(move="alluringvoice burningjealousy direclaw anchorshot spiritshackle eeriespell clearsmog fellstinger steelbeam mindblown "
                               "firstimpression clangoroussoul filletaway upperhand thunderclap axekick supercellslam bloodmoon gigatonhammer psychicnoise "
                               "recover swordsdance quickattack protect uturn dragondarts populationbomb"),
}


# What came after Gen 4
NEWER = dict(species="", ability="""
    battlebond disguise gulpmissile hungerswitch iceface powerconstruct schooling shieldsdown stancechange terashift terashell zenmode zerotohero multitype
    rkssystem embodyaspectteal embodyaspecthearthflame embodyaspectwellspring embodyaspectcornerstone teraformzero
    aerilate analytic armortail aurabreak battery bulletproof darkaura dazzling defeatist dragonsmaw eartheater fairyaura flareboost fluffy friendguard furcoat
    galewings galvanize goodasgold grasspelt heavymetal icescales infiltrator lightmetal liquidvoice longreach magicbounce megalauncher merciless multiscale
    myceliummight neuroforce overcoat pixilate powerspot prankster prismarmor propellertail punkrock queenlymajesty quickdraw refrigerate rockypayload
    sandforce sandrush sapsipper shadowshield sharpness sheerforce slushrush stakeout stalwart steelworker steelyspirit strongjaw surgesurfer telepathy
    toughclaws toxicboost transistor triage unseenfist victorystar waterbubble wellbakedbody wonderskin
    angershell aromaveil asoneglastrier asonespectrier beadsofruin beastboost berserk bigpecks cheekpouch chillingneigh comatose competitive contrary
    corrosion costar cottondown cudchew curiousmedicine cursedbody dancer dauntlessshield defiant electromorphosis emergencyexit flowerveil fullmetalbody
    gooey gorillatactics grimneigh guarddog harvest healer hospitality imposter innardsout intrepidsword ironbarbs justified libero lingeringaroma magician
    mindseye mirrorarmor moody moxie mummy opportunist parentalbond pastelveil perishbody pickpocket poisonpuppeteer poisontouch powerofalchemy protean
    purifyingsalt rattled receiver regenerator ripen sandspit screencleaner seedsower soulheart stamina steamengine supersweetsyrup supremeoverlord
    sweetveil swordofruin symbiosis tabletsofruin tanglinghair thermalexchange toxicchain toxicdebris unnerve vesselofruin wanderingspirit
    watercompaction weakarmor wimpout windpower windrider
    illusion neutralizinggas
    deltastream desolateland electricsurge grassysurge hadronengine mimicry mistysurge orichalcumpulse primordialsea protosynthesis psychicsurge quarkdrive
""", item="""
    abilityshield terrainextender heavydutyboots buggem darkgem dragongem electricgem fightinggem firegem flyinggem ghostgem grassgem groundgem icegem poisongem
    psychicgem rockgem steelgem watergem normalgem rockyhelmet absorbbulb airballoon bindingband cellbattery ejectbutton eviolite floatstone redcard ringtarget
    keeberry marangaberry roseliberry assaultvest luminousmoss snowball safetygoggles weaknesspolicy pixieplate adrenalineorb electricseed grassyseed mistyseed
    psychicseed protectivepads leek blunderpolicy ejectpack roomservice throatspray utilityumbrella boosterenergy clearamulet covertcloak fairyfeather loadeddice
    mirrorherb punchingglove adamantcrystal griseouscore lustrousglobe cornerstonemask hearthflamemask wellspringmask bignugget prettyfeather prismscale sachet
    whippeddream icestone bottlecap blueorb redorb rustedsword rustedshield burndrive chilldrive dousedrive shockdrive firememory watermemory fairymemory
    ghostmemory flyingmemory
""", move="""
    terablast terastarstorm
    accelerock acidspray acrobatics afteryou alluringvoice anchorshot appleacid aquacutter aquastep armorcannon aromaticmist astralbarrage aurawheel
    axekick babydolleyes barbbarrage behemothbash behemothblade bitterblade bittermalice bleakwindstorm bloodmoon blueflare bodypress boltbeak
    boltstrike boomburst branchpoke breakingswipe brutalswing bulldoze burningjealousy celebrate chillingwater chipaway chloroblast circlethrow
    clangingscales clangoroussoul clearsmog coaching coil collisioncourse comeuppance confide cottonguard darkestlariat dazzlinggleam decorate
    diamondstorm direclaw disarmingvoice doubleironbash dragonascent dragondarts dragonenergy dragonhammer dragontail drainingkiss drillrun
    drumbeating dualchop dualwingbeat dynamaxcannon echoedvoice eerieimpulse eeriespell electroball electrodrift electroweb esperwing eternabeam
    fairywind falsesurrender fellstinger ficklebeam fierydance fierywrath filletaway finalgambit firelash firepledge firstimpression fishiousrend
    flamecharge fleurcannon flipturn flowertrick flyingpress foulplay freezedry freezingglare frostbreath fusionbolt fusionflare geargrind
    gigatonhammer glaciallance glaciate grasspledge
    gravapple happyhour hardpress headcharge headlongrush heartstamp heatcrash heavyslam hex highhorsepower holdhands honeclaws hornleech hurricane
    hydrosteam hyperdrill hyperspacefury hyperspacehole icehammer iciclecrash infernalparade inferno infestation ivycudgel jetpunch kowtowcleave
    landswrath lashout lastrespects leafage leaftornado lifedew lightofruin liquidation lowsweep luminacrash lunge makeitrain malignantchain
    matchagotcha meteorassault mightycleave mindblown moonblast moongeistbeam mountaingale multiattack mysticalfire mysticalpower naturesmadness
    nightdaze nobleroar nuzzle oblivionwing originpulse overdrive paraboliccharge petalblizzard photongeyser playnice playrough
    populationbomb pounce powertrip poweruppunch precipiceblades prismaticlaser psychicfangs psychicnoise psyshieldbash psyshock psystrike pyroball
    quash quiverdance ragefist ragepowder ragingbull ragingfury razorshell retaliate revelationdance round ruination sacredsword sandsearstorm scald
    scaleshot scorchingsands searingshot secretsword shadowbone shellsidearm shellsmash shelter shiftgear skittersmack sludgewave smartstrike
    snaptrap snarl snipeshot snowscape spectralthief spicyextract spinout spiritbreak spiritshackle spotlight springtidestorm steameruption
    steamroller steelbeam stompingtantrum storedpower stormthrow strangesteam strugglebug sunsteelstrike supercellslam surgingstrikes synchronoise
    tachyoncutter tailslap tearfullook technoblast temperflare thundercage thunderclap thunderouskick torchsong toxicthread trailblaze triplearrows
    tripleaxel tripledive tropkick twinbeam upperhand vcreate venoshock victorydance voltswitch waterpledge watershuriken wavecrash wickedblow
    wildboltstorm wildcharge workup zingzap
    allyswitch auroraveil ceaselessedge courtchange craftyshield electricterrain expandingforce fairylock grassyglide grassyterrain icespinner iondeluge
    magicroom matblock mistyexplosion mistyterrain mortalspin plasmafists psyblade psychicterrain quickguard risingvoltage steelroller stickyweb stoneaxe
    terrainpulse tidyup wideguard wonderroom
    autotomize banefulbunker burningbulwark dragoncheer electrify electroshot freezeshock geomancy glaiverush iceburn jawlock kingsshield laserfocus
    meteorbeam noretreat obstruct octolock phantomforce powder saltcure silktrap skydrop smackdown solarblade spikyshield syrupbomb tarshot telekinesis
    thousandwaves throatchop
    beakblast belch bestow burnup chillyreception coreenforcer corrosivegas doodle doubleshock entrainment floralhealing flowershield forestscurse gearup
    guardsplit healpulse incinerate instruct junglehealing lunarblessing magicpowder magneticflux partingshot poltergeist powersplit purify reflecttype
    relicsong revivalblessing rototiller shedtail shelltrap shoreup simplebeam soak speedswap strengthsap stuffcheeks takeheart teatime topsyturvy
    trickortreat venomdrench
""")


def pools_of(tables: Tables, chosen: dict) -> dict:
    """The names to draw from: all, or those of a pool that the generation has"""
    alternate = [name for name in tables.species if name.startswith(("castform", "cherrim")) and name not in ("castform", "cherrim")]
    every = dict(species=[name for name in tables.species if name not in alternate], move=[name for name in tables.move_names if name != "struggle"],
                 ability=[name for name in tables.abilities if name != "noability"],
                 item=[name for name in tables.items if tables.gen != 9 or not name.endswith("iumz")])
    if "newer" in chosen:
        chosen = NEWER
    pools = {kind: chosen[kind].split() if chosen.get(kind) else names for kind, names in every.items()}
    if tables.gen != 4:
        learned = {to_id_str(move) for move in designs_of(tables.gen)["catalog"]["seen"]["moves"]}  # a trainer of an older League may use them all
        pools = {kind: [name for name in names if name in every[kind] and (kind != "move" or name in learned)] for kind, names in pools.items()}
    if chosen.get("stones"):
        pools["stones"] = stones = {}
        for name, item in tables.items.items():
            for base, _ in item.get("megaStone", ()):
                stones.setdefault(tables.species[base]["num"], []).append(name)
        pools["species"] = [name for name in every["species"] if tables.species[name]["num"] in stones] + ["rayquaza", "ditto", "zoroark", "pinsir"] * 6 if stones else []
    if chosen.get("giants"):
        pools["species"] = [name for name in every["species"] if tables.species[name].get("gMax")] * 9 + pools["species"] if tables.gen == 8 else []
    if chosen.get("crystals"):
        crystals = {name: item for name, item in tables.items.items() if "zMove" in item and tables.gen == 7}
        own = {user: (name, item["zMoveFrom"]) for name, item in crystals.items() for user in item["users"] if user in tables.species}
        pools["crystals"] = {item["zMoveType"]: name for name, item in crystals.items() if item["zMoveType"]}, own
        pools["species"] = [name for name in every["species"] if name in own] * 9 + pools["species"] if crystals else []
    return pools | dict(level=[int(level) for level in chosen.get("level", "100 100 50 5").split()], own=chosen.get("own"), tera=(chosen.get("tera") or "").split())


needs_showdown = pytest.mark.skipif(shutil.which("node") is None or not (SHOWDOWN / "dist/sim/battle.js").exists(),
                                    reason="needs Node and a built pokemon-showdown")


@needs_showdown
@pytest.mark.parametrize("gen", GENERATIONS)
def test_random_teams_match_showdown(gen):
    count = 2000
    seeds = np.random.default_rng(int(os.environ.get("WARP_PARITY_SEED", 0))).integers(0, 65536, (count, 4))
    teams = random_battle_teams([",".join(map(str, seed)) for seed in seeds.tolist()], gen)
    engine = Engine(None, seeds, gen)
    expected = engine.team_arrays([[team, team] for team in teams])
    generator = RandomTeams(engine, seeds)
    generator.fill(side=1)
    assert not generator.generator.failed.numpy().any()
    for name in TEAMS:
        assert (getattr(engine.battles, name).numpy()[1] == expected[name][1]).all(), name


@needs_showdown
@pytest.mark.parametrize("gen", [4, 6, 9])
def test_random_opponents_are_the_teams_that_the_validator_lets_through(gen):
    """These are the generations with random opponents. The Showdown backend sends every team through the validator."""
    seeds = np.random.default_rng(int(os.environ.get("WARP_PARITY_SEED", 0)) + 1).integers(0, 65536, (4000, 4))
    teams = random_battle_teams([",".join(map(str, seed)) for seed in seeds.tolist()], gen, VALIDATED)
    engine = Engine(None, seeds, gen)
    expected = engine.team_arrays([[team, team] for team in teams])
    RandomTeams(engine, seeds).fill(side=1)
    for name in TEAMS:
        assert (getattr(engine.battles, name).numpy()[1] == expected[name][1]).all(), name


# How to break a team for Showdown, for Warp, and in which generations that is possible
BROKEN = dict(
    fine=(dict(), dict(), GENERATIONS), species=(dict(species="nosuchthing"), dict(start_species=-1), GENERATIONS),
    item=(dict(item="nosuchthing"), dict(start_item=1), GENERATIONS), ability=(dict(ability="nosuchthing"), dict(start_ability=-1), range(3, 10)),
    move=(dict(moves=["nosuchthing"]), dict(start_moves=1 << 20), GENERATIONS), no_moves=(dict(moves=[]), dict(start_moves=-1), GENERATIONS),
    no_item=(dict(item=""), dict(start_item=0), GENERATIONS), no_ability=(dict(ability="noability"), dict(start_ability=0), GENERATIONS),
    level=(dict(level=10000), dict(level=10000), GENERATIONS), high=(dict(level=9999), dict(level=9999), GENERATIONS),
    gigantamax=(dict(species="ditto", gigantamax=True), dict(start_species=SPECIES.index("ditto"), gigantamax=1), [8]),
    tera=(dict(teraType="Nosuchthing"), dict(tera_type=99), [9]))


@needs_showdown
@pytest.mark.parametrize("gen", GENERATIONS)
def test_teams_are_refused_as_by_showdowns_validator(gen):
    kinds, tables = [name for name, (*_, gens) in BROKEN.items() if gen in gens], Tables(gen)
    seeds = np.random.default_rng(2).integers(0, 65536, (20 * len(kinds), 4))
    teams = random_battle_teams([",".join(map(str, seed)) for seed in seeds.tolist()], gen)
    engine = Engine([[team, team] for team in teams], seeds, gen)
    arrays = {name: getattr(engine.battles, name).numpy() for name in TEAMS}
    for lane, team in enumerate(teams):
        for_showdown, for_warp, _ = BROKEN[kinds[lane % len(kinds)]]
        slot = lane % len(team)
        for mon in team:
            mon["species"] = tables.species[mon["species"]]["name"]  # the packed name, which may not be longer than 18 characters otherwise
        team[slot].update(for_showdown)
        for name, value in for_warp.items():
            arrays[name][1, slot, ..., lane] = value
    for name, value in arrays.items():
        getattr(engine.battles, name).assign(value)
    problems = validate_team_batch(SHOWDOWN, f"gen{gen}customgame", [packed(team, tables) for team in teams])
    refused, every = wp.zeros(len(teams), dtype=bool, device=engine.device), wp.ones(len(teams), dtype=bool, device=engine.device)
    failed = wp.zeros(len(teams), dtype=int, device=engine.device)
    wp.launch(random_teams._refuse, dim=len(teams), inputs=[engine._batch, random_teams.known_by(tables, engine.device), failed, 1, every, refused],
              device=engine.device)
    got, want = refused.numpy(), np.array([bool(x) for x in problems])
    assert (got == want).all(), {(kinds[k % len(kinds)], str(problems[k])) for k in np.flatnonzero(got != want)}
    assert want.any() and not want.all()


def test_refused_teams_are_drawn_again():
    lanes = 500
    engine = Engine(None, np.zeros((lanes, 4)), 4)
    seeds = np.random.default_rng(3).integers(0, 65536, (lanes, 4))
    RandomTeams(engine, seeds).fill(side=1)
    before = engine.battles.start_species.numpy()[1]
    generator, banned = RandomTeams(engine, seeds), np.unique(before)[::20]
    known = generator.known.species.numpy()
    known[banned] = False
    generator.known.species.assign(known)
    generator.fill(side=1)
    after, bad = engine.battles.start_species.numpy()[1], np.isin(before, banned).any(0)
    assert bad.any() and not bad.all() and not np.isin(after, banned).any()
    assert (after[:, ~bad] == before[:, ~bad]).all() and (after[:, bad] != before[:, bad]).any(0).all()
    generator.known.species.zero_()
    with pytest.raises(ValueError, match="valid random team"):
        generator.fill(side=1)


GENS = [1, 2, 3, 4, 5, 6, 7, 8, 9]
SEEN = (1, 2, 3, 4, 5, 6, 7, 8, 9)  # the generations whose observations the engine makes


@needs_showdown
@pytest.mark.parametrize("gen, pool", [(gen, pool) for gen in GENS for pool in POOLS])
def test_battles_match_showdown(gen, pool):
    rng, tables, seen = random.Random(f"{pool} {os.environ.get('WARP_PARITY_SEED', 0)}"), Tables(gen), gen in SEEN
    encoder = encoder_of(gen) if seen else None
    pools = pools_of(tables, POOLS[pool])
    if not all(names for kind, names in pools.items() if kind not in ("own", "tera", "crystals", *["ability"] * (gen < 3))) or (gen < 5 and ("newer" in pool or pool.startswith("previewed"))) or (gen != 9 and pool == "older trainers") or (gen > 1 and pool.startswith("first")):
        pytest.skip(f"Gen {gen} has nothing of this pool")
    seed = lambda: ",".join(str(rng.randrange(65536)) for _ in range(4))  # noqa: E731
    teams = [[random_team(rng, tables, pools) for _ in range(2)] for _ in range(BATTLES)]
    if pool == "random battles":
        made = random_battle_teams([seed() for _ in range(2 * BATTLES)], gen)
        teams = list(map(list, zip(made[::2], made[1::2])))
    if pool == "older trainers":
        trainers = [read_sheet(LeagueTeam(league, trainer).pack(), tables) for league in map(get_pokemon_league, range(1, 10)) for trainer in league.trainers]
        teams = [[pair[0], rng.choice(trainers)] for pair in teams]
    if pool.startswith("carried"):
        teams = [[carry_over(rng, pair[0], tables), pair[1]] for pair in teams]
    if "ties" in POOLS[pool]:
        for mon in (mon for pair in teams for team in pair for mon in team):
            mon.update({key: teams[0][0][0][key] for key in ("species", "level", "ivs", "evs", "nature")})
    preview = pool.startswith("previewed")
    battle_format = f"gen{gen}pokemonleague" if pool.startswith("carried") or gen > 4 and not preview else f"gen{gen}customgame"
    results = play_in_showdown([dict(id=i, format=battle_format, seed=seed(), policySeed=seed(), withRequests=True,
                                     teams=[packed(team, tables) for team in pair])
                                for i, pair in enumerate(teams)])
    # Showdown itself fails on a Pokemon of Gen 1 that falls asleep or freezes after a Transform left it without the slot of the move chosen last: play another
    crashed = [k for k, result in enumerate(results) if gen == 1 and "moveSlot is null" in result.get("error", "")]
    assert len(crashed) < BATTLES / 20
    fine = next(k for k in range(BATTLES) if k not in crashed)
    for k in crashed:
        teams[k], results[k] = teams[fine], results[fine]
    assert not [result["error"] for result in results if "error" in result]
    assert all(result["ended"] for result in results)

    seeds = np.array([[int(x) for x in result["seed"].split(",")] for result in results])
    engine = Engine(teams, seeds, gen, preview=preview)
    if preview:
        engine.battles.start_order.assign(party_orders(results))
        engine.battles.seed.assign(seeds.astype(np.uint32))
        engine.reset()
        assert engine.previews() == [result["preview"]["told"][-len(lines):] for lines, result in zip(engine.previews(), results)]
    # poke-env mixes up Pokemon with the same name on a team and fails on some species that no design space offers
    offered = {to_id_str(name) for name in designs_of(gen)["catalog"]["seen"]["species"] if not name.startswith("Pokestar")}
    clear = [seen and all(mon["species"] in offered for team in pair for mon in team) and all(species_are_trackable(tuple(tables.species[mon["species"]]["name"] for mon in team), gen) for team in pair) for pair in teams]
    players = [[PokeEnv(side, encoder, gen) for side in range(2)] if fine else None for fine in clear]
    for pair, both in zip(players, teams):  # who holds a Z-Crystal in Gen 9 could use it, but nobody does: the engine does not offer it
        if pair and gen == 9 and any(mon["item"].endswith("iumz") for mon in both[1]):
            pair[1].stuck = True
    observers = [Observer(engine, encoder, side) for side in range(2)] if seen else []
    rules, rewards = play.rules_of(tables, encoder, engine.device) if seen else None, Rewards()
    values = [wp.zeros(BATTLES, dtype=wp.float64, device=engine.device) for _ in range(2)]
    for decision in range(max(len(result["states"]) for result in results)):
        if decision:
            chosen = [result["choices"][decision - 1] if decision <= len(result["choices"]) else {} for result in results]
            engine.step(wp.array(np.array([[action(choice.get(side)) for choice in chosen] for side in ("p1", "p2")]), dtype=int,
                                 device=engine.device))
            for observer in observers:
                observer.follow()
        problems = compare(engine, results, decision) + compare_lines(engine, results, decision)
        for lane, result, side, player in followed(players, results, decision):
            if preview and decision == 0:
                player.update(result["preview"]["told"], result["preview"]["requests"][side])
            player.update(result["told"][decision], result["requests"][decision][side])
            if decision == 0 and result["requests"][0][side]:  # else the Endless Battle Clause of Gen 1 ended it at once
                player.carry(result["requests"][0][side], teams[lane][side])
        problems += compare_views(players, observers, results, decision)
        problems = problems or compare_orders(players, observers, results, decision, rules)
        if decision and seen:
            problems += compare_rewards(players, observers, results, decision, values, rewards)
        if seen and refuse(players, observers, results, decision):
            problems += [f"refused: {x}" for x in compare_views(players, observers, results, decision)]
        assert not problems, "\n".join(problems[:20])
    winners = [{"Player 1": 0, "Player 2": 1}.get(result["winner"], -1) for result in results]
    assert engine.battles.winner.numpy().tolist() == winners
    if not seen:
        return
    everyone = [player for pair in players if pair for player in pair]
    print(f"{sum(clear)} of {len(clear)} battles compared with poke-env, {sum(player.stuck for player in everyone)} players stuck, "
          f"{sum(len(player.errors) for player in everyone)} updates cut short")
    if preview:  # not in a League
        return
    # What a hard League would carry into the next battle
    wp.launch(league._carry_over, dim=BATTLES, inputs=[observers[0]._views, engine._batch, league.blank(engine)], device=engine.device)
    carried, expected = [], []
    for lane, result in enumerate(results):
        if players[lane] is None or players[lane][0].stuck or not players[lane][0].battle.finished:
            continue
        if not result["requests"][0][0]:
            continue
        order = [(asked["ident"], tuple(mon["moves"])) for asked, mon in zip(json.loads(result["requests"][0][0])["side"]["pokemon"], teams[lane][0])]
        states = _snapshot_team(players[lane][0].battle, order)
        ranked = sorted(zip(teams[lane][0], states), key=lambda pair: pair[1].hp == 0)
        expected.append([(mon["species"], mon["level"], state.item or "", state.hp, state.status or "", list(state.move_pp))
                         for mon, state in ranked])
        carried.append(lane)
    sheets = {name: getattr(engine.battles, name).numpy()[0]
              for name in ("start_species", "level", "start_item", "start_hp", "start_status", "start_pp")}
    names = (SPECIES, None, {0: "", **{k: name for name, k in ITEM_IDS.items()}}, None, list(STATUS), None)
    for lane, want in zip(carried, expected):
        got = [tuple(value[slot, ..., lane] if table is None else table[value[slot, lane]] for value, table in zip(sheets.values(), names))
               for slot in range(len(want))]
        got = [(*mon[:5], mon[5].tolist()[:len(other[5])]) for mon, other in zip(got, want)]
        assert got == want, f"battle {lane} carries {got}, the League {want}"


def seen_reward(result: dict, gen: int) -> float:
    """The total reward of a battle that Showdown played, as the Showdown backend's player sees it"""
    player, rewards, total = PokeEnv(0, encoder_of(gen), gen), Rewards(), 0.0
    if result.get("preview"):
        player.update(result["preview"]["told"], result["preview"]["requests"][0])
    for decision, (lines, requests) in enumerate(zip(result["told"], result["requests"])):
        player.update(lines, requests[0])
        reward = rewards.calc_reward(player.battle)
        total += reward if decision else 0  # the first one only sets the start
    return total


def play_episodes(match, first, steps: int, rng) -> list[dict]:
    """Play random actions. ``first`` has the seeds of the first battles and their random teams. Returns each finished battle: its lane, the seeds
    and sheets it began with, the choices, the end and the total reward."""
    engine, lanes = match.engine, match.engine.lanes
    b, finished, open_battles = engine.battles, [], [None] * lanes

    def begin(lane, seeds, team_seeds):
        carried = {name: getattr(b, name).numpy()[0, ..., lane] for name in ("start_species", "start_item", "start_hp", "start_status", "start_pp")}
        orders = ["".join(str(x + 1) for x in b.start_order.numpy()[s, :b.size.numpy()[s, lane], lane]) for s in range(2)]
        open_battles[lane] = dict(lane=lane, orders=orders, seed=seeds[lane], team_seed=team_seeds[lane], carried=carried, trainer=int(match.trainer.numpy()[lane]),
                                  choices=[], reward=0.0)
    for lane in range(lanes):
        begin(lane, *first)
    for _ in range(steps):
        mask = match.agent.encode()["action_mask"].numpy()
        actions = [rng.choice(np.flatnonzero(row)) if rng.random() < 0.95 else rng.integers(len(row)) for row in mask]
        requests = b.request.numpy()
        match.play(wp.array(np.array(actions), dtype=int, device=engine.device))
        chosen, reward, ended = match.chosen.numpy(), match.reward.numpy(), b.ended.numpy()
        for lane, battle in enumerate(open_battles):
            battle["reward"] += reward[lane]
            if chosen[0, lane] != play.SKIP:
                battle["choices"].append({f"p{s + 1}": choice_of(x)
                                          for s, x in enumerate(chosen[:, lane].tolist()) if requests[s, lane] != WAIT})
        for lane in np.flatnonzero(ended):
            terminated, hp = bool(match.terminated.numpy()[lane]), b.hp.numpy()[..., lane]
            finished.append(open_battles[lane] | dict(winner=int(b.winner.numpy()[lane]), terminated=terminated, hp=hp))
        seeds, team_seeds = b.seed.numpy(), match.teams.generator.seed.numpy() if match.teams else np.zeros((lanes, 4))
        match.restart()
        done = match.done.numpy()
        for lane in np.flatnonzero(ended):
            next(x for x in reversed(finished) if x["lane"] == lane)["done"] = bool(done[lane])
            begin(lane, seeds, team_seeds)
    assert not b.problem.numpy().any()
    return finished


@needs_showdown
@pytest.mark.parametrize("gen, opponent, hard", [(4, "random", None), (4, "max_base_power", None), (6, "max_base_power", None), *(
    (gen, "simple_heuristics", hard) for gen in SUPPORTED for hard in (None, False, True)), (0, "simple_heuristics", False), (0, "simple_heuristics", True)])
def test_episodes_replay_in_showdown(gen, opponent, hard):
    """Whole episodes of the environment, with restarts and Leagues, are battles that Showdown plays to the same end. Generation 0 stands for random Leagues."""
    old, gen = range(1, 10) if gen == 0 else [gen], gen or 9
    lanes, tables, encoder, preview = 48, Tables(gen), encoder_of(gen), gen > 4 and hard is None
    rng = np.random.default_rng(int(os.environ.get("WARP_PARITY_SEED", 0)))
    seeds = [",".join(map(str, seed)) for seed in rng.integers(0, 65536, (lanes, 4)).tolist()]
    teams, leagues = random_battle_teams(seeds, gen), []
    if hard is not None:
        teams = [[mon | dict(level=100) for mon in team] for team in teams]  # strong enough to win some battles
        leagues = [[read_sheet(LeagueTeam(league, trainer).pack(), tables) for trainer in league.trainers] for league in map(get_pokemon_league, old)]
    engine, lane_seeds = Engine([[team, team] for team in teams], rng.integers(0, 65536, (lanes, 4)), gen, preview=preview), rng.integers(0, 2 ** 31, lanes)
    match = play.Match(engine, encoder, opponent, lane_seeds, leagues, bool(hard))
    trainers, last = sum(leagues, []), [k == len(x) - 1 for x in leagues for k in range(len(x))]
    first = [k == 0 for x in leagues for k in range(len(x))]
    streams = np.array([np.random.SeedSequence(int(seed)).generate_state(13) for seed in lane_seeds]) & 0xFFFF
    battles = play_episodes(match, (streams[:, 5:9], streams[:, 1:5]), 400, rng)
    assert len(battles) >= lanes

    foes = [trainers[x["trainer"]] for x in battles] if trainers else random_battle_teams([",".join(map(str, x["team_seed"])) for x in battles], gen)
    records, statuses = [], list(STATUS)
    for k, (battle, foe) in enumerate(zip(battles, foes)):
        own, sheet, carried = {mon["species"]: mon for mon in teams[battle["lane"]]}, [], battle["carried"]
        for slot in range(len(own)):
            mon = dict(own[SPECIES[carried["start_species"][slot]]])
            if carried["start_hp"][slot] >= 0:
                item = {0: "", **{number: name for name, number in ITEM_IDS.items()}}[carried["start_item"][slot]]
                mon |= dict(hp=int(carried["start_hp"][slot]), status=statuses[carried["start_status"][slot]], item=item,
                            pp=carried["start_pp"][slot][:len(mon["moves"])].tolist())
            sheet.append(mon)
        assert ("hp" in sheet[0]) == bool(hard and not first[battle["trainer"]])
        records.append(dict(id=k, format=f"gen{gen}{'customgame' if preview else 'pokemonleague'}", orders=battle["orders"], seed=",".join(map(str, battle["seed"])), choices=battle["choices"], withRequests=True,
                            teams=[packed(sheet, tables), packed(foe, tables)]))
    results = play_in_showdown(records)
    for battle, result in zip(battles, results):
        assert "error" not in result, result["error"]
        assert result["ended"] and battle["winner"] == {"Player 1": 0, "Player 2": 1}.get(result["winner"], -1)
        value, sides = 0.0, result["states"][-1]["sides"]
        for s, side in enumerate(sides):
            hp = [mon["hp"] for mon in side["mons"]]
            assert battle["hp"][s][:len(hp)].tolist() == hp
            value += (1 - 2 * s) * sum(mon["hp"] / mon["maxhp"] - 2 * (mon["hp"] == 0) for mon in side["mons"])
        value += {0: 10, 1: -10, -1: 0}[battle["winner"]]
        if battle["reward"] != pytest.approx(value, abs=1e-9):  # poke-env does not see all HP, those that Regenerator brings back for one
            assert battle["reward"] == pytest.approx(seen_reward(result, gen), abs=1e-9)
        left = [any(mon["hp"] for mon in side["mons"]) for side in sides]
        assert battle["terminated"] == (left[0] != left[1])
        assert battle["done"] == (not trainers or not battle["terminated"] or battle["winner"] != 0 or last[battle["trainer"]])
    reached = [battle["trainer"] for battle in battles]
    print(f"{opponent}, hard={hard}: {len(battles)} battles, {sum(x['done'] for x in battles)} episodes, trainers {np.bincount(reached)}")


@pytest.mark.parametrize("fainted", [0, 5])
@pytest.mark.parametrize("gen", [1, 2])
def test_a_battle_can_end_as_it_starts(gen, fainted):
    """Poison hurts a Pokemon as it enters in these generations, so the last one of a hard League's team can faint before anybody is asked anything"""
    mon = dict(species="pidgey", level=50, nature="serious", moves=["tackle"], ivs=dict.fromkeys(STATS, 30), evs=dict.fromkeys(STATS, 0), item="", gender="M")
    team = [mon | dict(hp=1, status="psn", pp=[35]), *[mon | dict(hp=0, status="", pp=[35])] * fainted]
    engine = Engine([[team, [mon]]] * 4, np.arange(16).reshape(4, 4), gen)
    match = play.Match(engine, encoder_of(gen), "random", np.arange(4))
    assert engine.battles.ended.numpy().all() and (engine.battles.winner.numpy() == 1).all()
    assert (match.agent.encode()["action_mask"].numpy() == [1] + [0] * 9).all()  # there is nothing to choose, and the next step ends the episode
    match.play(wp.zeros(4, dtype=int, device=engine.device))
    assert match.terminated.numpy().all() and not match.truncated.numpy().any() and (match.reward.numpy() < -10).all()
    match.restart()
    assert match.done.numpy().all()


def test_transform_can_lose_the_slot_of_the_last_move():
    """Showdown fails here ("moveSlot is null"), upstream too: a sleeping Pokemon of Gen 1 looks up the slot that it chose last, which Transform took
    away by copying a Pokemon with fewer moves. The game reads the empty slot as no move, and so does Warp."""
    lanes = 64
    mon = dict(level=100, nature="serious", ivs=dict.fromkeys(STATS, 30), evs=dict.fromkeys(STATS, 0), item="", gender="N")
    teams = [[mon | dict(species="mew", moves=["splash", "recover", "rest", "transform"])] * 2, [mon | dict(species="parasect", moves=["spore", "counter"])] * 2]
    engine = Engine([teams] * lanes, np.random.default_rng(0).integers(0, 65536, (lanes, 4)), 1)
    b, act = engine.battles, lambda mine, foes: engine.step(wp.array(np.array([mine, foes]), dtype=int, device=engine.device))
    act([3] * lanes, [0] * lanes)
    asleep = b.status.numpy()[0, 0] == STATUS["slp"]
    assert asleep.sum() > lanes / 2 and (b.transformed.numpy()[0] == 1).all() and (b.slot_move.numpy()[0, 3] == -1).all()
    act([0] * lanes, [1] * lanes)  # Counter reads the foe's last move
    assert (b.enemy_selected.numpy()[0][asleep] == NO_MOVE).all()
    rng = np.random.default_rng(1)
    for _ in range(1500):
        legal = engine.legal().numpy()
        act(*np.where(legal.any(1), (rng.random(legal.shape) * legal).argmax(1), NO_ACTION))
        if b.ended.numpy().all():
            break
    assert b.ended.numpy().all() and not b.problem.numpy().any()
