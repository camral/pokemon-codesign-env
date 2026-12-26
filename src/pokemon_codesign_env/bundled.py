"""What Showdown says about the formats that the Warp engine plays, from files, so that neither designs nor battles need Node.

``tools/parity/export_designs.py`` writes the files from Showdown, which stays the reference and is asked itself wherever it is built."""

import json
from functools import lru_cache
from pathlib import Path

from poke_env.data import to_id_str

DATA = Path(__file__).parent / "warp_engine" / "data"
GENERATIONS = range(1, 10)
FORMATS = {f"gen{gen}{kind}": gen for gen in GENERATIONS for kind in ("customgame", "pokemonleague")}


@lru_cache(maxsize=None)
def designs_of(gen: int) -> dict:
    """The formats of a generation, the values that a team of it may take, and the generation in which each species appeared"""
    return json.loads((DATA / f"gen{gen}_designs.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _types_of(gen: int) -> dict[str, set]:
    species = json.loads((DATA / f"gen{gen}.json").read_text(encoding="utf-8"))["species"]
    return {name: {kind.lower() for kind in entry["types"]} for name, entry in species.items()}


def format_rules(format_id: str) -> dict:
    """``showdown.get_format_rules`` of a format in ``FORMATS``"""
    return dict(designs_of(FORMATS[format_id])["formats"][format_id])


def parameter_catalog(format_id: str, generations: tuple[int, ...] = (), types: tuple[str, ...] = ()) -> dict:
    """``showdown.get_parameter_catalog`` of a format in ``FORMATS``, with the species of some generations or (lower case) types only"""
    gen = FORMATS[format_id]
    data = designs_of(gen)
    catalog = data["catalog"]
    if not generations and not types:
        return catalog
    kept = [name for name in catalog["species"] if (not generations or data["since"][name] in generations)
            and (not types or _types_of(gen)[to_id_str(name)] & set(types))]
    allowed = set(kept)
    return dict(catalog, species=kept, aliases={alias: name for alias, name in catalog["aliases"].items() if name in allowed},
                **{key: {name: values for name, values in catalog[key].items() if name in allowed} for key in ("moves", "ability", "gender", "tera_type")})
