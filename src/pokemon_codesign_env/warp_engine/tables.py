"""One generation's species, moves and types as arrays, from the JSON that tools/parity/export_tables.js writes."""

import json
from pathlib import Path

import numpy as np

STATS = ("atk", "def", "spa", "spd", "spe")
BOOSTS = (*STATS, "accuracy", "evasion")
STATUS = {"": 0, "brn": 1, "psn": 2, "tox": 3, "par": 4, "slp": 5, "frz": 6}
VOLATILES = {"": 0, "flinch": 1, "confusion": 2}
CATEGORIES = {"Physical": 0, "Special": 1, "Status": 2}
MAX_SECONDARIES = 2

# One integer column per move property. Effects (a move's own and each secondary's) share the EFFECT layout.
_EFFECT = ["status", "volatile", *(f"boost_{stat}" for stat in BOOSTS), *(f"self_{stat}" for stat in BOOSTS)]
MOVE_COLUMNS = ["power", "accuracy", "priority", "type", "category", "pp", "crit_ratio", "targets_self", "ignores_immunity", "defrosts", "min_hits", "max_hits",
                "drain_num", "drain_den", "recoil_num", "recoil_den", "heal_num", "heal_den", "self_destructs", "ohko", "fixed_damage", "struggle",
                "has_self_boosts", "secondaries", "chance_0", "chance_1", *(f"{part}_{name}" for part in ("main", "sec0", "sec1") for name in _EFFECT)]
COLUMN = {name: i for i, name in enumerate(MOVE_COLUMNS)}
EFFECT_SIZE = len(_EFFECT)

_PLAIN = {"name", "handlers", "basePower", "accuracy", "priority", "type", "category", "pp", "noPPBoosts", "critRatio", "target", "flags", "ignoreImmunity", "multihit",
          "drain", "recoil", "heal", "selfdestruct", "ohko", "damage", "struggleRecoil", "self", "status", "volatileStatus", "boosts", "secondary", "secondaries"}
_TARGETS = {"normal", "any", "self", "allAdjacent", "allAdjacentFoes", "adjacentFoe", "randomNormal"}


def _effect_problem(effect: dict) -> str | None:
    if extra := set(effect) - {"chance", "status", "volatileStatus", "boosts", "self"}:
        return f"effect {sorted(extra)}"
    if effect.get("volatileStatus", "") not in VOLATILES:
        return f"volatile {effect['volatileStatus']}"
    if extra := set(effect.get("self", {})) - {"boosts"}:
        return f"self effect {sorted(extra)}"
    return None


def unsupported(move_id: str, move: dict) -> str | None:
    """Why the engine cannot run this move yet, or None if it can."""
    hooks = [] if move_id == "struggle" else move["handlers"]
    if hooks:
        return f"code hooks {hooks}"
    if extra := set(move) - _PLAIN:
        return f"properties {sorted(extra)}"
    if move["target"] not in _TARGETS:
        return f"target {move['target']}"
    if set(move["flags"]) & {"charge", "recharge", "futuremove", "cantusetwice"}:
        return "multi-turn move"
    if move.get("selfdestruct", "always") != "always" or isinstance(move.get("ignoreImmunity"), dict):
        return "special case"
    if isinstance(move.get("multihit"), list) and move["multihit"] != [2, 5]:
        return "hit count"
    secondaries = move.get("secondaries") or []
    if len(secondaries) > MAX_SECONDARIES:
        return "too many secondary effects"
    main = {key: move[key] for key in ("status", "volatileStatus", "boosts", "self") if key in move}
    return next((problem for effect in (main, *secondaries) if (problem := _effect_problem(effect))), None)


class Tables:
    """Arrays indexed by the integer ids in ``species_id``, ``move_id`` and ``type_id``."""

    def __init__(self, gen: int):
        data = json.loads((Path(__file__).parent / "data" / f"gen{gen}.json").read_text())
        self.gen, self.species, self.natures = gen, data["species"], data["natures"]
        self.type_id = {name: i for i, name in enumerate(data["types"])}
        self.unsupported = {name: why for name, move in data["moves"].items() if (why := unsupported(name, move))}
        self.move_id = {name: i for i, name in enumerate(name for name in data["moves"] if name not in self.unsupported)}
        self.struggle = self.move_id["struggle"]
        self.moves = np.array([self._move_row(data["moves"][name]) for name in self.move_id], dtype=np.int32)

        count = len(self.type_id)
        taken = data["types"].values()  # Showdown's damageTaken: 0 neutral, 1 weak, 2 resists, 3 immune
        # effect[attacker][defender] is +1, 0 or -1 doublings; immune is separate. The extra last row and column mean "no type".
        self.effect, self.immune = np.zeros((count + 1, count + 1), np.int32), np.zeros((count + 1, count + 1), np.int32)
        self.status_immune = np.zeros((len(STATUS), count + 1), np.int32)
        for defender, table in enumerate(taken):
            for attacker in self.type_id:
                self.effect[self.type_id[attacker], defender] = {1: 1, 2: -1}.get(table[attacker], 0)
                self.immune[self.type_id[attacker], defender] = table[attacker] == 3
            for status, index in STATUS.items():
                self.status_immune[index, defender] = table.get({"tox": "psn"}.get(status, status), 0) == 3

    def _move_row(self, move: dict) -> list[int]:
        row = dict.fromkeys(MOVE_COLUMNS, 0)
        struggle = move.get("struggleRecoil", False)
        hits = move.get("multihit", 1)
        row |= dict(power=move.get("basePower", 0), accuracy=0 if move["accuracy"] is True else move["accuracy"], priority=move.get("priority", 0),
                    type=len(self.type_id) if struggle else self.type_id[move["type"]], category=CATEGORIES[move["category"]], crit_ratio=move.get("critRatio", 0),
                    pp=move["pp"] if move.get("noPPBoosts") else move["pp"] * 8 // 5, targets_self=move["target"] == "self",
                    ignores_immunity=move.get("ignoreImmunity", move["category"] == "Status"), defrosts="defrost" in move["flags"],
                    min_hits=hits[0] if isinstance(hits, list) else hits, max_hits=hits[1] if isinstance(hits, list) else hits,
                    self_destructs="selfdestruct" in move, ohko="ohko" in move, fixed_damage=-1 if move.get("damage") == "level" else move.get("damage", 0),
                    struggle=struggle, has_self_boosts="boosts" in move.get("self", {}))
        for name in ("drain", "recoil", "heal"):
            row[f"{name}_num"], row[f"{name}_den"] = move.get(name, (0, 1))
        self._effect_row(row, "main", move)
        secondaries = move.get("secondaries") or []
        row["secondaries"] = len(secondaries)
        for i, effect in enumerate(secondaries):
            row[f"chance_{i}"] = effect.get("chance", 100)
            self._effect_row(row, f"sec{i}", effect)
        return [int(row[name]) for name in MOVE_COLUMNS]

    @staticmethod
    def _effect_row(row: dict, part: str, effect: dict):
        row[f"{part}_status"], row[f"{part}_volatile"] = STATUS[effect.get("status", "")], VOLATILES[effect.get("volatileStatus", "")]
        for stat in BOOSTS:
            row[f"{part}_boost_{stat}"] = effect.get("boosts", {}).get(stat, 0)
            row[f"{part}_self_{stat}"] = effect.get("self", {}).get("boosts", {}).get(stat, 0)

    def stats(self, mon: dict) -> tuple[int, list[int]]:
        """Maximum HP and the five other stats of a team member (Showdown's statModify)."""
        species, level = self.species[mon["species"]], mon["level"]
        plus, minus = self.natures[mon["nature"]]
        core = {stat: 2 * base + mon["ivs"][stat] + mon["evs"][stat] // 4 for stat, base in species["baseStats"].items()}
        scale = {plus: 110, minus: 90} if plus != minus else {}
        values = [(core[stat] * level // 100 + 5) * scale.get(stat, 100) // 100 for stat in STATS]
        return species.get("maxHP") or (core["hp"] + 100) * level // 100 + 10, values
