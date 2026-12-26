"""Showdown's packed teams as the dicts that ``Engine`` takes."""

from poke_env.data import to_id_str

from .tables import ABILITY_IDS, ITEM_IDS, MOVE_IDS, Tables

ORDER = ("hp", "atk", "def", "spa", "spd", "spe")


def read_sheet(packed: str, tables: Tables) -> list[dict]:
    """The team that a battle gets after Showdown's validator, which gives a Pokemon without any EVs 252 in every stat where EVs have no limit"""
    team = []
    for mon in packed.split("]"):
        name, species, item, ability, moves, nature, evs, gender, ivs, shiny, level, rest = mon.split("|")
        evs = [int(x or 0) for x in evs.split(",")] if evs else [0] * 6
        ivs = [int(x) if x else 31 for x in ivs.split(",")] if ivs else [31] * 6
        moves = [to_id_str(move) for move in moves.split(",")]
        rest = rest.split(",") + [""] * 5  # happiness, Hidden Power type, ball, Gigantamax, Dynamax level, Tera type
        form = to_id_str(species or name)  # Showdown's validator takes this forme for the Gigantamax factor
        team.append(dict(species=form.removesuffix("gmax"), item=to_id_str(item), ability=to_id_str(ability), nature=nature.lower() if nature and tables.gen > 2 else "serious",
                         moves=["hiddenpower" if move.startswith("hiddenpower") else move for move in moves], gender=gender, shiny=shiny == "S",
                         evs=dict(zip(ORDER, evs if any(evs) else [252] * 6)), ivs=dict(zip(ORDER, ivs)), level=int(level or 100),
                         happiness=int(rest[0] or 255), gigantamax=rest[3] == "G" or form.endswith("gmax"), teraType=rest[5]))
        if not ability and tables.gen > 2 and team[-1]["species"] in tables.species:  # as Showdown reads a team, a League's of Gen 1 or 2 for one
            team[-1]["ability"] = tables.species[team[-1]["species"]]["abilities"][0]
        unknown = [move for move in team[-1]["moves"] if move not in MOVE_IDS]
        unknown += [team[-1][key] for key, known in (("species", tables.species), ("item", ITEM_IDS), ("ability", ABILITY_IDS))
                    if team[-1][key] and team[-1][key] not in known]
        if unknown:
            raise ValueError(f"not in generation {tables.gen}: {', '.join(unknown)}")
    return team
