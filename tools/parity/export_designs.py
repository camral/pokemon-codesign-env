"""Write what the design space of a generation needs from Showdown, so that the Warp engine runs without Node:
``python tools/parity/export_designs.py 4 > src/pokemon_codesign_env/warp_engine/data/gen4_designs.json``"""

import json
import sys
from pathlib import Path

from pokemon_codesign_env.showdown import get_format_rules, get_parameter_catalog

SHOWDOWN = Path(__file__).resolve().parents[2] / "pokemon-showdown"

gen = int(sys.argv[1])
formats = {name: get_format_rules(name, SHOWDOWN) for name in (f"gen{gen}customgame", f"gen{gen}pokemonleague")}
catalog, league = (get_parameter_catalog(name, SHOWDOWN)[1] for name in formats)
assert catalog == league  # one list serves both formats
since = {name: k for k in range(1, gen + 1) for name in get_parameter_catalog(f"gen{gen}customgame", SHOWDOWN, (k,))[1]["species"]}
assert set(since) == set(catalog["species"])
print(json.dumps(dict(formats=formats, catalog=catalog, since=since), separators=(",", ":")))
