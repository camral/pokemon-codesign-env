"""The Warp engine must stay equal to the real Showdown simulator, state and generator, at every decision of random battles."""

import json
import os
import random
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from pokemon_codesign_env.warp_engine.engine import MOVE, MOVES, NO_ACTION, SWITCH, Engine  # noqa: E402
from pokemon_codesign_env.warp_engine.tables import STATUS, Tables  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHOWDOWN = ROOT / "pokemon-showdown"
BATTLES = int(os.environ.get("WARP_PARITY_BATTLES", 300))
STATS = ("hp", "atk", "def", "spa", "spd", "spe")
REQUEST = {"wait": 0, "move": MOVE, "switch": SWITCH}


def random_team(rng: random.Random, tables: Tables, species: list, moves: list) -> list[dict]:
    """Any species with any supported moves. Few levels and spreads, so that speed ties are common, and extra Poison Fang, the only source of toxic."""
    def pick():
        chosen = rng.sample(moves, rng.randint(1, 4))
        return chosen if "poisonfang" in chosen or rng.random() > 0.2 else ["poisonfang", *chosen[1:]]
    return [dict(species=rng.choice(species), level=rng.choice([100, 100, 50, 5]), nature=rng.choice(sorted(tables.natures)), moves=pick(),
                 ivs={stat: rng.choice([0, 31]) for stat in STATS}, evs={stat: rng.choice([0, 0, 85, 252]) for stat in STATS}) for _ in range(rng.randint(1, 6))]


def packed(team: list[dict], tables: Tables) -> str:
    def one(mon):
        spread = [",".join(str(mon[key][stat]) for stat in STATS) for key in ("evs", "ivs")]
        gender = tables.species[mon["species"]].get("gender") or "M"  # an unset gender would take a draw before the battle starts
        return "|".join([mon["species"], "", "", "noability", ",".join(mon["moves"]), mon["nature"], spread[0], gender, spread[1], "", str(mon["level"]), ""])
    return "]".join(map(one, team))


def play_in_showdown(records: list[dict]) -> list[dict]:
    workers = min(8, os.cpu_count() or 1)

    def run(chunk):
        done = subprocess.run(["node", str(ROOT / "tools/parity/reference.js"), str(SHOWDOWN)], input="\n".join(map(json.dumps, chunk)), capture_output=True, text=True, check=True)
        return [json.loads(line) for line in done.stdout.splitlines()]
    with ThreadPoolExecutor(workers) as pool:
        results = [result for part in pool.map(run, [records[k::workers] for k in range(workers)]) for result in part]
    return sorted(results, key=lambda result: result["id"])


def flat(state: dict) -> dict[str, np.ndarray]:
    """A reference snapshot in the engine's arrays, without the lane axis."""
    out = dict(seed=np.array([int(x) for x in state["seed"].split(",")]), turn=np.array(state["turn"]), ended=np.array(int(state["ended"])))
    for name, shape in dict(hp=(2, 6), max_hp=(2, 6), status=(2, 6), status_time=(2, 6), stats=(2, 6, 5), pp=(2, 6, 4), order=(2, 6), boosts=(2, 7), confusion=(2,), request=(2,)).items():
        out[name] = np.zeros(shape, dtype=int)
    for s, side in enumerate(state["sides"]):
        out["boosts"][s], out["confusion"][s], out["request"][s] = side["boosts"], side["confusion"], REQUEST[side["request"]]
        out["order"][s, :len(side["order"])] = side["order"]
        for slot, mon in enumerate(side["mons"]):
            out["hp"][s, slot], out["max_hp"][s, slot], out["stats"][s, slot] = mon["hp"], mon["maxhp"], mon["stats"]
            out["status"][s, slot] = STATUS[mon["status"]]
            out["status_time"][s, slot] = mon["statusTime"] if mon["status"] else 0
            out["pp"][s, slot, :len(mon["pp"])] = mon["pp"]
    return out


def compare(engine: Engine, results: list[dict], decision: int) -> list[str]:
    b, problems = engine.battles, []
    mine = {name: np.moveaxis(getattr(b, name).numpy(), -1, 0) for name in ("turn", "ended", "hp", "max_hp", "status", "status_time", "stats", "pp", "order", "boosts", "confusion", "request")}
    mine["seed"] = b.seed.numpy()
    mine["status_time"] = np.where(np.isin(mine["status"], [STATUS["slp"], STATUS["tox"]]), mine["status_time"], 0)
    for lane, result in enumerate(results):
        if decision >= len(result["states"]):
            continue
        for name, expected in flat(result["states"][decision]).items():
            got = mine[name][lane]
            if name in ("stats", "order", "max_hp"):  # empty places have no meaning
                sizes = [len(side["mons"]) for side in result["states"][decision]["sides"]]
                got, expected = [got[s][:n] for s, n in enumerate(sizes)], [expected[s][:n] for s, n in enumerate(sizes)]
            if name == "request" and result["states"][decision]["ended"]:
                continue
            if not all(np.array_equal(x, y) for x, y in zip(got, expected)) if isinstance(got, list) else not np.array_equal(got, expected):
                problems.append(f"battle {lane} decision {decision} {name}: warp {np.array(got, dtype=object).tolist()} showdown {np.array(expected, dtype=object).tolist()}")
    return problems


def action(choice: str | None) -> int:
    if not choice or choice == "pass":
        return NO_ACTION
    kind, number = choice.split()
    return int(number) - 1 + (MOVES if kind == "switch" else 0)


@pytest.mark.skipif(shutil.which("node") is None or not (SHOWDOWN / "dist/sim/battle.js").exists(), reason="needs Node and a built pokemon-showdown")
def test_random_battles_match_showdown():
    rng, tables = random.Random(int(os.environ.get("WARP_PARITY_SEED", 0))), Tables(4)
    species = [name for name, mon in tables.species.items() if not mon["forme"]]
    moves = [name for name in tables.move_id if name != "struggle"]
    seed = lambda: ",".join(str(rng.randrange(65536)) for _ in range(4))  # noqa: E731
    teams = [[random_team(rng, tables, species, moves) for _ in range(2)] for _ in range(BATTLES)]
    results = play_in_showdown([dict(id=i, format="gen4customgame", seed=seed(), policySeed=seed(), teams=[packed(team, tables) for team in pair]) for i, pair in enumerate(teams)])
    assert not [result["error"] for result in results if "error" in result]
    assert all(result["ended"] for result in results)

    engine = Engine(teams, np.array([[int(x) for x in result["seed"].split(",")] for result in results]))
    for decision in range(max(len(result["states"]) for result in results)):
        if decision:
            chosen = [result["choices"][decision - 1] if decision <= len(result["choices"]) else {} for result in results]
            engine.step(wp.array(np.array([[action(choice.get(side)) for choice in chosen] for side in ("p1", "p2")]), dtype=int, device=engine.device))
        problems = compare(engine, results, decision)
        assert not problems, "\n".join(problems[:20])
    winners = [{"Player 1": 0, "Player 2": 1}.get(result["winner"], -1) for result in results]
    assert engine.battles.winner.numpy().tolist() == winners
