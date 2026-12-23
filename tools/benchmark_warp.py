"""Steps per second of the Warp engine when both sides pick random legal choices and finished battles restart.

One step is one decision in one battle. Observations, rewards and a learned policy are not included.
    python tools/benchmark_warp.py [--device cuda] [--lanes 4096 65536]
"""

import argparse
import random
import time

import numpy as np
import warp as wp

from pokemon_codesign_env.warp_engine import engine as warp_engine
from pokemon_codesign_env.warp_engine.tables import MOVE_COLUMNS, MOVE_IDS, Tables

POWER = MOVE_COLUMNS.index("power")
STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def random_teams(count: int) -> list:
    """Teams of six fully evolved Pokemon with any ability and item"""
    rng, tables = random.Random(0), Tables(4)
    species = [name for name, mon in tables.species.items() if not mon["forme"] and sum(mon["baseStats"].values()) >= 450]
    attacks = [name for name, i in MOVE_IDS.items() if tables.moves[i, POWER] >= 60 and name != "struggle"]
    others = [name for name, i in MOVE_IDS.items() if tables.moves[i, POWER] < 60 and name != "struggle"]
    abilities, items = [name for name in tables.abilities if name != "noability"], list(tables.items)
    mon = lambda: dict(species=rng.choice(species), level=80, nature="serious", moves=rng.sample(attacks, 3) + rng.sample(others, 1),
                       ability=rng.choice(abilities), item=rng.choice(items), ivs=dict.fromkeys(STATS, 31), evs=dict.fromkeys(STATS,
                               85))  # noqa: E731
    return [[[mon() for _ in range(6)] for _ in range(2)] for _ in range(count)]


def measure(lanes: int, device, teams: list, seconds: float) -> str:
    seeds = np.random.default_rng(0).integers(0, 65536, size=(lanes, 4))
    engine = warp_engine.Engine([teams[i % len(teams)] for i in range(lanes)], seeds, device=device)
    actions, finished = wp.zeros((2, lanes), dtype=int, device=device), wp.zeros(1, dtype=int, device=device)

    def run(first: int, steps: int) -> float:
        wp.synchronize_device(device)
        start = time.perf_counter()
        for step in range(first, first + steps):
            wp.launch(warp_engine._random_actions, dim=(2, lanes), inputs=[engine._batch, step, actions], device=device)
            engine.step(actions)
            wp.launch(warp_engine._restart_ended, dim=lanes, inputs=[engine._batch, finished], device=device)
        wp.synchronize_device(device)
        return time.perf_counter() - start

    warm = run(0, 100)  # past the opening, where all battles are in step
    steps = max(50, int(100 * seconds / warm))
    finished.zero_()
    spent = run(100, steps)
    done = finished.numpy()[0]
    return f"{lanes:>9,} battles: {lanes * steps / spent / 1e6:8.2f} M steps/s, {lanes * steps / max(done, 1):5.1f} steps per battle"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=None)
    parser.add_argument("--lanes", type=int, nargs="+", default=[1024, 4096, 16384, 65536, 262144, 1048576])
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()
    device = wp.get_device(args.device)
    start = time.perf_counter()
    wp.load_module(warp_engine, device=device)
    print(f"{device.name}: kernels ready in {time.perf_counter() - start:.1f} s", flush=True)
    teams = random_teams(1024)
    for lanes in args.lanes:
        print(measure(lanes, device, teams, args.seconds), flush=True)
