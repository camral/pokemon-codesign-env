"""The Warp generator must return exactly the numbers Showdown's Gen5RNG does."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from pokemon_codesign_env.warp_engine.rng import Seed, below, draw, next_seed  # noqa: E402

SHOWDOWN = Path(__file__).resolve().parents[1] / "pokemon-showdown"
PRNG = SHOWDOWN / "dist" / "sim" / "prng.js"
DRAWS = 200
SCRIPT = """
const { PRNG } = require(process.argv[1]);
const [seeds, draws, bounds] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
console.log(JSON.stringify(seeds.map(seed => {
    const raw = new PRNG(seed.join(',')), bounded = new PRNG(seed.join(','));
    return Array.from({ length: draws }, (_, i) => [raw.rng.next(), bounded.random(bounds[i % bounds.length])]);
})));
"""


@wp.kernel
def _sequence(seeds: wp.array(dtype=Seed), bounds: wp.array(dtype=int), raw: wp.array2d(dtype=wp.uint32), bounded: wp.array2d(dtype=int)):
    lane = wp.tid()
    seed = seeds[lane]
    for i in range(raw.shape[1]):
        seed = next_seed(seed)
        value = draw(seed)
        raw[lane, i] = value
        bounded[lane, i] = below(value, bounds[i % bounds.shape[0]])


@pytest.mark.skipif(shutil.which("node") is None or not PRNG.exists(), reason="needs Node and a built pokemon-showdown")
def test_matches_showdown():
    seeds = np.random.default_rng(0).integers(0, 65536, size=(500, 4)).tolist() + [[0, 0, 0, 0], [65535] * 4, [1, 2, 3, 4]]
    bounds = [2, 3, 16, 24, 100, 256, 65536]
    run = subprocess.run(["node", "-e", SCRIPT, str(PRNG)], input=json.dumps([seeds, DRAWS, bounds]), capture_output=True, text=True, check=True)
    expected = np.array(json.loads(run.stdout), dtype=np.int64)

    raw = wp.zeros((len(seeds), DRAWS), dtype=wp.uint32)
    bounded = wp.zeros((len(seeds), DRAWS), dtype=int)
    wp.launch(_sequence, dim=len(seeds), inputs=[wp.array(np.array(seeds, dtype=np.uint32), dtype=Seed), wp.array(bounds, dtype=int)], outputs=[raw, bounded])
    np.testing.assert_array_equal(raw.numpy().astype(np.int64), expected[..., 0])
    np.testing.assert_array_equal(bounded.numpy(), expected[..., 1])
