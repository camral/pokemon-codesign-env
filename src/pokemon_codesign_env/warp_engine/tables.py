"""One generation's rules as arrays, from the JSON that tools/parity/export_tables.js writes, and the integer ids the kernels use.

The ids are the same in every generation: a name that a generation does not have keeps its place, with a row of zeros in the arrays.

Every effect has one id in a single range: abilities, items, conditions (statuses, volatiles, side, slot and field conditions, weather), then moves.
``A``, ``I``, ``V`` and ``M`` hold them by Showdown id (``A.guts``, ``I.leftovers``, ``V.confusion``,
                                                        ``M.surf``; ``M`` gives the move's row, ``S`` a species' row).
``EV`` holds the events. ``hook[event * PREFIXES + prefix,
                                effect]`` is the row in ``spec`` with that callback's order, priority and subOrder, 0 if there is none.
"""

import functools
import json
from pathlib import Path

import numpy as np
from poke_env.data import to_id_str

DATA = Path(__file__).parent / "data"
STATS = ("atk", "def", "spa", "spd", "spe")
BOOSTS = (*STATS, "accuracy", "evasion")
STATUS = {"": 0, "brn": 1, "psn": 2, "tox": 3, "par": 4, "slp": 5, "frz": 6}
CATEGORIES = {"Physical": 0, "Special": 1, "Status": 2}
GENDERS = {"N": 0, "M": 1, "F": 2}  # an unset one is drawn when a battle starts
MAX_SECONDARIES = 3  # King's Rock and Fling can add one to a move's own two

# Conditions in kernel order. The statuses come first, in the order of STATUS.
VOLATILES = ("allyswitch", "aquaring", "followme", "attract", "autotomize", "banefulbunker", "beakblast", "beatup", "bide", "bounce",
    "burningbulwark",
             "cantusetwice", "chillyreception", "dragoncheer", "dynamax", "gmaxchistrike", "maxguard", "electrify", "electroshot", "freezeshock",
             "geomancy", "glaiverush", "iceburn",
             "kingsshield", "laserfocus", "meteorbeam", "noretreat", "obstruct", "octolock", "phantomforce", "protosynthesis", "quarkdrive",
             "saltcure", "shelltrap", "silktrap",
             "skydrop", "smackdown", "solarblade", "sparklingaria", "spikyshield", "syrupbomb", "tarshot", "telekinesis", "throatchop", "toxic",
             "charge", "choicelock", "confusion", "counter", "curse", "defensecurl",
             "destinybond", "dig", "disable", "dive", "embargo",
             "encore", "endure", "flashfire", "flinch", "fling", "fly", "focusenergy", "focuspunch", "focussash", "foresight", "furycutter",
             "gastroacid", "gem", "grudge", "healblock", "iceball",
             "imprison", "ingrain", "leechseed", "lifeorb", "lockedmove", "lockon", "magiccoat", "magnetrise", "mefirst", "metronome", "micleberry",
             "minimize", "miracleeye", "mirrorcoat",
             "mudsport", "mustrecharge", "nightmare", "partiallytrapped", "perishsong", "powder", "powertrick", "protect", "pursuit", "rage",
             "razorwind", "residualdmg",
             "rollout", "rolloutstorage", "roost",
             "shadowforce", "skullbash", "skyattack", "snatch", "solarbeam", "stall", "stockpile", "substitute", "substitutebroken", "taunt",
             "torment", "trapped", "trapper", "truant",
             "twoturnmove", "unburden", "uproar", "watersport", "whitemist", "yawn", "zenmode", "fakepartiallytrapped", "invulnerability",
             "partialtrappinglock")  # whitemist: Mist as Gen 2 has it, a volatile
SIDE_CONDITIONS = ("auroraveil", "craftyshield", "gmaxcannonade", "gmaxsteelsurge", "gmaxvinelash", "gmaxvolcalith", "gmaxwildfire", "lightscreen",
    "luckychant",
                   "matblock", "mist", "quickguard", "reflect", "safeguard", "spikes", "stealthrock", "stickyweb", "tailwind", "toxicspikes",
                   "wideguard")
SLOT_CONDITIONS = ("futuremove", "healingwish", "healreplacement", "lunardance", "revivalblessing", "wish")
FIELD_CONDITIONS = ("echoedvoice", "fairylock", "gravity", "iondeluge", "magicroom", "mudsportfield", "trickroom", "watersportfield",
                    "wonderroom")
SPORTS = ("mudsport", "watersport")  # volatiles that became conditions of the field in Gen 6, named so here
TERRAINS = ("electricterrain", "grassyterrain", "mistyterrain", "psychicterrain")
WEATHERS = ("raindance", "sunnyday", "sandstorm", "hail", "snowscape", "primordialsea", "desolateland", "deltastream")
LISTED = {*VOLATILES, *SIDE_CONDITIONS, *FIELD_CONDITIONS}
OWN_NAMES = dict(whitemist="Mist", dynamax="Dynamax", raindance="RainDance", sunnyday="SunnyDay", confusion="confusion", desolateland="DesolateLand",
    primordialsea="PrimordialSea",
                 deltastream="DeltaStream")  # the others are named as their moves
CONDITIONS = (*[name for name in STATUS if name], *VOLATILES, *SIDE_CONDITIONS, *SLOT_CONDITIONS, *FIELD_CONDITIONS, *TERRAINS, *WEATHERS)

PREFIX_NAMES = ("", "Ally", "Any", "Foe", "Source", "Side", "Field")
PREFIXES = len(PREFIX_NAMES)
EVENTS = ("Accuracy", "AfterBoost", "AfterMega", "AfterMove", "AfterMoveSecondary", "AfterMoveSecondarySelf", "AfterMoveSelf", "AfterSetStatus", "AfterSwitchInSelf",
    "AfterTerastallization", "BasePower", "BeforeMove", "BeforeSwitchOut",
          "BeforeTurn", "CriticalHit", "Damage",
          "DamagingHit", "DisableMove", "DragOut", "EntryHazard", "Hit", "Immunity", "Invulnerability", "LockMove", "MaybeTrapPokemon",
          "ModifyAccuracy", "ModifyAtk", "ModifyBoost",
          "ModifyCritRatio", "ModifyDamage", "ModifyDamagePhase1", "ModifyDamagePhase2", "ModifyDef", "ModifyMove", "ModifySTAB", "ModifySpA",
          "ModifySpD", "ModifySpe", "MoveAborted", "PrepareHit",
          "Residual", "PseudoWeatherChange", "SetStatus", "SetWeather", "SwitchIn", "TrapPokemon", "TryAddVolatile", "TryBoost", "TryHeal", "TryHit",
          "TryMove", "TryPrimaryHit", "Update", "Weather", "WeatherChange",
          "WeatherModifyDamage")
FALSE_SWIPE_ROW = 1  # its place among the orders of handlers
LAST = 1 << 30  # Showdown runs handlers without an order after those with one
KIND = dict(ability=1, item=2, volatile=4, side=8, field=16, status=32)

FLAGS = ("bite", "bullet", "bypasssub", "cantusetwice", "charge", "contact", "dance", "defrost", "failcopycat", "failencore", "failinstruct",
    "failmefirst", "failmimic", "futuremove", "gravity", "heal",
         "kingsrock", "metronome", "minimize", "mustpressure", "noassist", "nomirror", "noparentalbond",
         "nosketch", "nosleeptalk", "powder", "protect", "pulse", "punch", "recharge", "reflectable", "slicing", "snatch", "sound", "wind")
TARGETS = ("normal", "self", "all", "allySide", "foeSide", "allyTeam")
_TARGET = {"any": "normal", "allAdjacent": "normal", "allAdjacentFoes": "normal", "adjacentFoe": "normal", "randomNormal": "normal",
           "scripted": "normal", "adjacentAllyOrSelf": "self",
           "allies": "self", "adjacentAlly": "ally", **{name: name for name in TARGETS}}
_EFFECT = ["status", "volatile", *(f"boost_{stat}" for stat in BOOSTS), *(f"self_{stat}" for stat in BOOSTS), "self_volatile", "onhit"]
EFFECT_SIZE = len(_EFFECT)
# One integer column per move property. Effects (a move's own and each secondary's) share the _EFFECT layout.
MOVE_COLUMNS = ["row", "power", "accuracy", "priority", "type", "category", "base_pp", "pp", "crit_ratio", "target", "ignores_immunity", "min_hits",
                "max_hits", "multiaccuracy", "drain_num", "drain_den",
                "recoil_num", "recoil_den", "heal_num", "heal_den", "selfdestruct", "ohko", "fixed_damage", "struggle", "crash", "breaks_protect",
                "powered", "will_crit", "ignore_defense", "ignore_evasion", "steady", "attack_stat", "defense_stat", "foe_attacks", "power_hook",
                "thaws_target",
                "ignores_ability", "newer", "callback", "own_recoil", "steals_boosts", "calls", "on_hit", *(f"after_{stat}" for stat in BOOSTS), "self_chance",
                "terrain",
                "weather", "field", "side", "slot", "wide", "personal", "sheer_boost",
                "force_switch", "self_switch", "sleep_usable", "number", *FLAGS, "secondaries", *(f"chance_{k}" for k in range(MAX_SECONDARIES)),
                *(f"{part}_{name}" for part in ("main", *(f"sec{k}" for k in range(MAX_SECONDARIES))) for name in _EFFECT)]
# What a move gathers while it is used
ACTIVE_COLUMNS = ["hit", "total_damage", "crit", "type_mod", "ignore_ability", "bounced", "caller", "infiltrates", "self_dropped", "allies", "item",
                  "cents", "skips_hit", "crashing", "whole", "typed_by", "sheer", "aura", "aura_break", "boosted", "bond", "stellar", "pierced",
                  "max_of", "status_roll"]
COLUMN = {name: k for k, name in enumerate([*MOVE_COLUMNS, *ACTIVE_COLUMNS])}

Z_MOVES = dict(Poison="aciddownpour", Fighting="alloutpummeling", Dark="blackholeeclipse", Grass="bloomdoom", Normal="breakneckblitz",
    Rock="continentalcrush",
               Steel="corkscrewcrash", Dragon="devastatingdrake", Electric="gigavolthavoc", Water="hydrovortex", Fire="infernooverdrive",
               Ghost="neverendingnightmare", Bug="savagespinout", Psychic="shatteredpsyche", Ice="subzeroslammer", Flying="supersonicskystrike",
               Ground="tectonicrage", Fairy="twinkletackle")
MAX_MOVES = dict(Flying="maxairstream", Dark="maxdarkness", Fire="maxflare", Bug="maxflutterby", Water="maxgeyser", Ice="maxhailstorm",
    Fighting="maxknuckle",
                 Electric="maxlightning", Psychic="maxmindstorm", Poison="maxooze", Grass="maxovergrowth", Ghost="maxphantasm", Ground="maxquake",
                 Rock="maxrockfall", Fairy="maxstarfall", Steel="maxsteelspike", Normal="maxstrike", Dragon="maxwyrmwind")
Z_EFFECTS = (None, "heal", "healreplacement", "clearnegativeboost", "redirect", "crit2", "curse")  # what else a status move does as a Z-Move
Z_USERS = 7  # the most species that a Z-Crystal is made for

# Moves with a secondary effect that is code
SECONDARY_CODE = ("triattack", "genesissupernova", "alluringvoice", "anchorshot", "burningjealousy", "direclaw", "eeriespell", "spiritshackle",
    "throatchop", "thief")

# Abilities after Gen 4 that answer a hit (``newer_answer`` in hits.py)
ANSWERS = ("cottondown", "cursedbody", "electromorphosis", "gooey", "illusion", "innardsout", "ironbarbs", "justified", "lingeringaroma", "mummy",
    "perishbody",
           "poisontouch", "rattled", "sandspit", "seedsower", "stamina", "steamengine", "tanglinghair", "thermalexchange", "toxicchain",
           "toxicdebris",
           "wanderingspirit", "watercompaction", "weakarmor", "windpower")

_KNOWN = {"num", "name", "handlers", "hooks", "basePower", "accuracy", "priority", "type", "category", "pp", "noPPBoosts", "critRatio", "target",
          "flags", "ignoreImmunity", "multihit", "drain", "recoil",
          "heal", "selfdestruct", "ohko", "damage", "struggleRecoil", "self", "status", "volatileStatus", "boosts", "secondary", "secondaries",
          "condition", "callsMove", "stallingMove", "breaksProtect",
          "pseudoWeather", "sideCondition", "slotCondition", "weather", "forceSwitch", "selfSwitch", "sleepUsable", "hasCrashDamage",
          "multiaccuracy", "noDamageVariance", "placeholderFor", "onDamagePriority", "willCrit", "ignoreEvasion", "ignoreDefensive", "overrideDefensiveStat",
          "overrideOffensiveStat", "overrideOffensivePokemon", "terrain", "thawsTarget", "ignoreAbility", "mindBlownRecoil", "chloroblastRecoil",
          "selfBoost", "stealsBoosts", "isZ", "zMove", "isMax", "maxMove", "smartTarget", "tracksTarget",
          "tags"}  # the last three change nothing in single battles


def _load(gen: int) -> dict:
    return json.loads((DATA / f"gen{gen}.json").read_text())


@functools.cache
def _load_moves(gen: int) -> dict:
    return _load(gen)["moves"]


GENERATIONS = (4, 5, 6, 7, 8, 9, 3, 2, 1)
_NAMES = {kind: list(dict.fromkeys(name for data in map(_load, GENERATIONS) for name in data[kind]))
          for kind in ("species", "moves", "abilities", "items")}
ABILITY_IDS = {name: k + 1 for k, name in enumerate(_NAMES["abilities"])}
ITEM_IDS = {name: k + 1 + len(ABILITY_IDS) for k, name in enumerate(_NAMES["items"])}
ITEM_BASE = 1 + len(ABILITY_IDS)
CONDITION_BASE = 1 + len(ABILITY_IDS) + len(ITEM_IDS)
CONDITION_IDS = {name: k + CONDITION_BASE for k, name in enumerate(CONDITIONS)}
# Effects that are not data entries, then moves: the effect id of move row r is MOVE_EFFECT + r
CONFUSED, RECOIL, DRAIN, Z_POWER = (CONDITION_BASE + len(CONDITIONS) + k for k in range(4))
MOVE_EFFECT = Z_POWER + 1
MOVE_IDS = {name: k for k, name in enumerate(_NAMES["moves"])}
SPECIES_IDS = {name: k for k, name in enumerate(_NAMES["species"])}
SPECIES = tuple(SPECIES_IDS)
A, I, V, M, S = (type(name, (), ids) for name, ids in dict(A=ABILITY_IDS, I=ITEM_IDS, V=CONDITION_IDS, M=MOVE_IDS, S=SPECIES_IDS).items())
M.return_ = MOVE_IDS["return"]  # "return" cannot be an attribute in code
EV = type("EV", (), {name: k for k, name in enumerate(EVENTS)})


def _stat(name: str | None) -> int:
    return STATS.index(name) + 1 if name else 0


def _callback(name: str) -> int | None:
    """``onSourceModifyDamage`` -> its place among the callbacks, or None if the kernels call it directly."""
    name = name[2:]
    for prefix in range(PREFIXES - 1, -1, -1):
        event = name.removeprefix(PREFIX_NAMES[prefix])
        if name.startswith(PREFIX_NAMES[prefix]) and event in EVENTS:
            return EVENTS.index(event) * PREFIXES + prefix
    return None


def rows(ids: dict[str, int], values: dict[str, list]) -> np.ndarray:
    """``values`` as the rows of an array in the order of ``ids``, zeros where there are none"""
    out = np.zeros((len(ids), len(next(iter(values.values())))), np.int32)
    for name, value in values.items():
        out[ids[name]] = value
    return out


class Tables:
    """Arrays indexed by the ids above, by ``species_id`` and by ``type_id``."""

    def __init__(self, gen: int):
        data = _load(gen)
        if gen < 3:
            data["conditions"]["whitemist"] = data["conditions"].pop("mist")
            data["species"] = {name: mon | dict(abilities=[]) for name, mon in data["species"].items()}
        if gen > 5:
            data = data | dict(conditions={name + "field" * (name in SPORTS): entry for name, entry in data["conditions"].items()})
        self.gen, self.species, self.natures, self.abilities, self.items = gen, data["species"], data["natures"], data["abilities"], data["items"]
        self.conditions, self.random = {*data["conditions"]}, data["random"]  # what the generator of random teams needs
        self.type_id = {name: k for k, name in enumerate(data["types"])}
        self.move_names = {name: move["name"] for name, move in data["moves"].items()}
        self.no_type = len(self.type_id)
        self.species_id = {name: SPECIES_IDS[name] for name in self.species}
        if unknown := {name: sorted(extra) for name, move in data["moves"].items() if (extra := set(move) - _KNOWN)}:
            raise ValueError(f"moves with properties the engine does not know: {unknown}")
        self.moves = rows(MOVE_IDS, {name: self._move_row(name, move) for name, move in data["moves"].items()})
        self._types(data["types"])
        self._hooks(data)
        self._abilities_and_items()
        # Per species: number, types, weight, base Atk and Def, whether it still evolves, whether it is a Paradox Pokemon, base HP,
        # its HP if they are fixed, first ability, whether it is a Meteor Forme, whether it is Mega, Primal or Ultra, whether it cannot Dynamax, 1 + its G-Max Move
        self.species_table = rows(SPECIES_IDS, {
            name: [mon["num"], *(self.type_id[kind] for kind in mon["types"]), *[self.no_type] * (2 - len(mon["types"])), int(mon["weight"]),
                   mon["baseStats"]["atk"], mon["baseStats"]["def"], mon.get("nfe", 0), mon.get("paradox", 0), mon["baseStats"]["hp"],
                   mon.get("maxHP") or 0,
                   ABILITY_IDS[mon["abilities"][0]] if mon["abilities"] else 0, mon["forme"] == "Meteor", mon["forme"].startswith("Mega")
                   or mon["forme"] in ("Primal", "Ultra"),
                   mon.get("cannotDynamax", 0), 1 + MOVE_IDS.get(mon.get("gMax"), -1)] for name, mon in self.species.items()})
        self.plate_forme = np.array([*(self.species_id.get(f"arceus{name.lower()}", self.species_id.get("arceus", 0)) for name in self.type_id),
                                     self.species_id.get("arceus", 0)], np.int32)
        self.metronome_pool = np.array(sorted((int(k) for k in np.flatnonzero(self.moves[:, COLUMN["metronome"]])),
                                              key=lambda k: self.moves[k][COLUMN["number"]]), np.int32)
        # What a move is as a Z-Move (in Gen 8 a Max Move, which has only a power), and which one it is if it attacks. An item's species are those whose own Z-Crystal it is, -1 fills up the row.
        moves = data["moves"]
        self.z_moves = rows(MOVE_IDS, {name: [z.get("basePower", 0) or move.get("maxMove", {}).get("basePower", 0), Z_EFFECTS.index(z.get("effect")),
            *(z.get("boost", {}).get(stat, 0) for stat in BOOSTS)]
                                       for name, move in moves.items() for z in [move.get("zMove", {})]})
        self.z_by_type = np.array([*(MOVE_IDS.get((MAX_MOVES if gen == 8 else Z_MOVES).get(name), 0) for name in self.type_id), 0, 0], np.int32)
        self.z_users = np.full((CONDITION_BASE, Z_USERS), -1, np.int32)
        for name, item in self.items.items():
            users = [self.species_id[user] for user in item.get("users", ()) if user in self.species_id]
            self.z_users[ITEM_IDS[name], :len(users)] = users
        self.base_species = np.array([self.species_id.get(to_id_str(self.species[name]["baseSpecies"]), 0) if name in self.species else 0
                                      for name in SPECIES], np.int32)
        self.species_stats = rows(SPECIES_IDS, {name: [mon["baseStats"][stat] for stat in STATS] for name, mon in self.species.items()})

    def effect_name(self, effect: int) -> tuple[str, str]:
        """How messages name an effect: alone, and with its kind"""
        if effect >= MOVE_EFFECT:
            name = _NAMES["moves"][effect - MOVE_EFFECT]
            name = self.move_names.get(name, name)
            return name, f"move: {name}"
        if effect >= CONDITION_BASE:
            name = CONDITIONS[effect - CONDITION_BASE]
            name = OWN_NAMES.get(name) or self.move_names.get(name, name)
            return name, name
        names, first, kind = (self.items, ITEM_BASE, "item") if effect >= ITEM_BASE else (self.abilities, 1, "ability")
        name = _NAMES["items" if effect >= ITEM_BASE else "abilities"][effect - first]
        name = names[name]["name"] if name in names else name
        return name, f"{kind}: {name}"

    def _types(self, types: dict):
        taken = types.values()  # Showdown's damageTaken: 0 neutral, 1 weak, 2 resists, 3 immune
        count = self.no_type
        # effect[attacker][defender] is +1, 0 or -1 doublings; immune is separate. The last two rows and columns mean "no type" and "???",
        # which is what Burn Up leaves of a type.
        self.effect, self.immune = np.zeros((count + 2, count + 2), np.int32), np.zeros((count + 2, count + 2), np.int32)
        self.condition_immune = np.zeros((len(CONDITIONS), count + 2), np.int32)
        for defender, table in enumerate(taken):
            for attacker in self.type_id:
                self.effect[self.type_id[attacker], defender] = {1: 1, 2: -1}.get(table[attacker], 0)
                self.immune[self.type_id[attacker], defender] = table[attacker] == 3
            for k, name in enumerate(CONDITIONS):
                self.condition_immune[k, defender] = table.get({"tox": "psn"}.get(name, name), 0) == 3

    def _hooks(self, data: dict):
        self.hook = np.zeros((len(EVENTS) * PREFIXES, MOVE_EFFECT), np.int32)
        self.kinds, spec = np.zeros(len(EVENTS) * PREFIXES, np.int32), [(LAST, 0, 0),
                (LAST, -20, 0)]  # first the rows of handlers that moves have themselves
        lists = [[] for _ in range(len(EVENTS) * PREFIXES)]
        groups = [("ability", ABILITY_IDS, data["abilities"], 7), ("item", ITEM_IDS, data["items"], 8),
                  ("condition", CONDITION_IDS, data["conditions"], 2)]
        places = ((STATUS, ("status", 0)), (VOLATILES, ("volatile", 2)), (SIDE_CONDITIONS, ("side", 4)), (SLOT_CONDITIONS, ("slot", 3)),
                  (FIELD_CONDITIONS, ("field", 2)), (TERRAINS, ("field", 0)), (WEATHERS, ("field", 5)))
        for kind, ids, entries, default in groups:
            for name, effect in ids.items():
                for hook, (order, priority, sub) in entries.get(name, {"hooks": {}})["hooks"].items():
                    callback = _callback(hook)
                    if callback is None:
                        continue
                    group = kind
                    if kind == "condition":
                        group, default = next(value for names, value in places if name in names)
                    self.hook[callback, effect] = len(spec)
                    spec.append((order or LAST, priority, sub or (9 if name == "stall" and kind == "ability" else default)))
                    if name in FIELD_CONDITIONS and kind == "condition":
                        # Showdown takes these for conditions of a Pokemon until one of their handlers has run, and only then for the field's
                        spec[-1:] = [(order or LAST, priority, sub or 2), (order or LAST, priority, sub or 5)]
                    self.kinds[callback] |= KIND.get(group, 0)
                    if kind == "condition" and name in LISTED:
                        lists[callback].append(effect)
        self.spec = np.array(spec, np.int32)
        # Per effect at the end of a turn: order, priority, subOrder and whether it does something
        self.residual = np.zeros((MOVE_EFFECT, 4), np.int32)
        self.residual[:, 0] = LAST
        for kind, ids, entries, default in groups:
            for name, effect in ids.items():
                order, priority, sub, acts = entries.get(name, {}).get("residual", (0, 0, 0, 0))
                default = {"ability": 7, "item": 8}.get(kind) or (
                    2 * (name in VOLATILES) + 4 * (name in SIDE_CONDITIONS) + 3 * (name in SLOT_CONDITIONS) + 5 * (name in WEATHERS))
                if name in FIELD_CONDITIONS and kind == "condition":
                    default = -1  # 2 or 5, see _hooks
                self.residual[effect] = order or LAST, priority, sub or default, acts
        # The volatiles, side and field conditions with each callback, so that an event looks only at those
        self.listed = np.zeros((len(lists), max(map(len, lists)) + 1), np.int32)
        for callback, effects in enumerate(lists):
            self.listed[callback, :len(effects)] = effects
        self.duration = np.array([0 if name not in data["conditions"] else data["conditions"][name]["duration"] for name in CONDITIONS], np.int32)
        self.no_copy = np.array([name in data["conditions"] and data["conditions"][name]["noCopy"] for name in CONDITIONS], np.int32)

    def _abilities_and_items(self):
        flags = ("breakable", "notrace", "failroleplay", "failskillswap", "cantsuppress", "noentrain", "notransform")
        self.ability = np.zeros((CONDITION_BASE, len(flags) + 2), np.int32)
        for name, k in ABILITY_IDS.items():
            if name in self.abilities:
                self.ability[k] = [*(flag in self.abilities[name]["flags"] for flag in flags), self.abilities[name]["suppressWeather"],
                    name in ANSWERS]
        # Per item: berry, choice, plate type, ignores Klutz, Natural Gift power and type, Fling power and status or volatile, boosted type and
        # power, held item cannot be taken, resisted type
        self.item = np.zeros((CONDITION_BASE, len(ITEM_COLUMNS)), np.int32)
        none = self.no_type
        self.item[:, [ITEM_COLUMNS.index(column) for column in ("plate", "gift_type", "boosts_type",
                                                                "resists", "memory", "drive")]] = none  # also for no item and for abilities
        for name, k in ITEM_IDS.items():
            if name not in self.items:
                continue
            item = self.items[name]
            gift, fling = item.get("naturalGift") or {}, item.get("fling") or {}
            row = dict(berry=item["isBerry"], choice=item["isChoice"], plate=self.type_id.get(item["plate"], none),
                       ignores_klutz=item["ignoreKlutz"], gift_power=gift.get("basePower", 0),
                       gift_type=self.type_id.get(gift.get("type"), none), fling_power=(fling["basePower"] or -1) if fling else 0,
                       fling_status=STATUS[fling.get("status", "")],
                       fling_volatile=CONDITION_IDS.get(fling.get("volatileStatus"), 0), boosts_type=self.type_id.get(BOOSTS_TYPE.get(name)
                               or item["plate"], none),
                       resists=self.type_id.get(RESISTS.get(name), none), heals=self._heals(name),
                       dislikes=STATS.index(DISLIKES[name]) + 1 if name in DISLIKES else 0,
                       pinch=STATS.index(PINCH[name]) + 1 if name in PINCH else 0, cures=CURES.get(name,
                               0), memory=self.type_id.get(item["name"].removesuffix(" Memory"), none) if name.endswith("memory") else none,
                       drive=self.type_id.get(DRIVES.get(name), none), eaten="onEat" in item["hooks"], halves_speed=name in HALVES_SPEED,
                       keeper=item["keeper"], owner=item["owner"], crystal="zMove" in item, z_move=1 + MOVE_IDS.get(item.get("zMove"), -1),
                       z_from=1 + MOVE_IDS.get(item.get("zMoveFrom"), -1),
                       z_type=1 + self.type_id.get(item.get("zMoveType"), -1), mega=self._mega(item)[0], mega_of=self._mega(item)[1],
                       gem=1 + self.type_id[name.removesuffix("gem").capitalize()] if name.endswith("gem") else 0,
                       **{f"raises_{stat}": item.get("boosts", {}).get(stat, 0) for stat in STATS})
            self.item[k] = [int(row[column]) for column in ITEM_COLUMNS]

    def _mega(self, item: dict) -> tuple[int, int]:
        """The species that a Mega Stone evolves into, and the number of the one that it is for"""
        return next(((self.species_id[mega], self.species[base]["num"]) for base, mega in item.get("megaStone", ()) if mega in self.species), (0, 0))

    def _heals(self, name: str) -> int:
        """What a Berry heals: a fraction of the maximum HP, or a fixed amount if negative"""
        return {7: 2, 8: 3, 9: 3}.get(self.gen, 8) if name in DISLIKES else dict(sitrusberry=4 if self.gen > 3 else -30, goldberry=-30, oranberry=-10, berry=-10).get(name, 0)

    def _move_row(self, name: str, move: dict) -> list[int]:
        row = dict.fromkeys(MOVE_COLUMNS, 0)
        hits, flags = move.get("multihit", 1), move["flags"]
        row |= dict(row=MOVE_IDS[name], powered=int(move.get("isZ", False)) + 4 * int(move.get("isMax", False)), power=move["basePower"],
            accuracy=0 if move["accuracy"] is True else move["accuracy"],
                    priority=move["priority"], type=self.type_id.get(move["type"], self.no_type),
                    category=CATEGORIES[move["category"]], crit_ratio=move["critRatio"], base_pp=move["pp"],
                    pp=move["pp"] if move.get("noPPBoosts") or name == "trumpcard" else move["pp"] * 8 // 5 - 3 * (self.gen < 3 and move["pp"] == 40),
                    target=TARGETS.index(_TARGET[move["target"]]) if _TARGET[move["target"]] in TARGETS else -1,
                    ignores_immunity=bool(move.get("ignoreImmunity", move["category"] == "Status")),
                    min_hits=hits[0] if isinstance(hits, list) else hits, max_hits=hits[1] if isinstance(hits,
                            list) else hits, multiaccuracy=move.get("multiaccuracy", False),
                    selfdestruct={"always": 1, "ifHit": 2}.get(move.get("selfdestruct"), 0), ohko={None: 0, True: 1, "Ice": 2}[move.get("ohko")],
                    fixed_damage=-1 if move.get("damage") == "level" else move.get("damage", 0),
                    struggle=move.get("struggleRecoil", False), crash=move.get("hasCrashDamage", False), breaks_protect=move.get("breaksProtect",
                            False),
                    sheer_boost=name in ("electroshot", "orderup"), personal=move["target"] == "self",
                    wide=move["target"] in ("allAdjacent", "allAdjacentFoes"), weather=CONDITION_IDS.get(move.get("weather", "").lower(), 0),
                    field=CONDITION_IDS.get(move.get("pseudoWeather", "") + "field" * (name in SPORTS and self.gen > 5), 0),
                    side=CONDITION_IDS.get(move.get("sideCondition"), 0),
                    slot=CONDITION_IDS.get(move.get("slotCondition", "").lower().replace(" ", ""), 0), force_switch=move.get("forceSwitch",
                            False), self_switch="selfSwitch" in move,
                    sleep_usable=move.get("sleepUsable", False), number=move["num"], **{flag: flag in flags for flag in FLAGS})
        row |= dict(will_crit={None: 0, True: 1, False: -1}[move.get("willCrit")], ignore_defense=move.get("ignoreDefensive", False),
                    ignore_evasion=move.get("ignoreEvasion", False), steady=move.get("noDamageVariance", False), foe_attacks=move.get("overrideOffensivePokemon") == "target",
                    # The stat a move uses in place of its category's, plus 1
                    attack_stat=_stat(move.get("overrideOffensiveStat")), defense_stat=_stat(move.get("overrideDefensiveStat")),
                    power_hook="onBasePower" in move["hooks"], thaws_target=move.get("thawsTarget", False),
                    ignores_ability=move.get("ignoreAbility", False), callback="basePowerCallback" in move["handlers"],
                    newer="basePowerCallback" in move["handlers"] and name not in _load_moves(4), steals_boosts=move.get("stealsBoosts", False),
                    calls=move.get("callsMove", False), on_hit="onHit" in move["handlers"],
                    own_recoil="mindBlownRecoil" in move or 2 * ("chloroblastRecoil" in move), terrain=CONDITION_IDS.get(move.get("terrain"), 0),
                    self_chance=(move.get("self") or {}).get("chance", 100),
                    **{f"after_{stat}": move.get("selfBoost", {}).get("boosts", {}).get(stat, 0) for stat in BOOSTS})
        if self.gen > 4:  # Gen 4 keeps lists of moves instead
            flinches = any(effect.get("volatileStatus") == "flinch" for effect in move.get("secondaries") or [])
            row |= dict(nomirror="mirror" not in flags, kingsrock=move["category"] != "Status" and not flinches)
        for part in ("drain", "recoil", "heal"):
            row[f"{part}_num"], row[f"{part}_den"] = move.get(part, (0, 1))
        self._effect_row(row, "main", move, name)
        secondaries = move.get("secondaries") or []
        row["secondaries"] = len(secondaries)
        for k, effect in enumerate(secondaries):
            row[f"chance_{k}"] = effect.get("chance", 100)
            self._effect_row(row, f"sec{k}", effect, name)
        return [int(row[column]) for column in MOVE_COLUMNS]

    @staticmethod
    def _effect_row(row: dict, part: str, effect: dict, name: str):
        own, volatile = effect.get("self") or {}, effect.get("volatileStatus", "")
        volatile = "whitemist" if volatile == "mist" else volatile
        row[f"{part}_status"], row[f"{part}_volatile"] = STATUS[effect.get("status", "")], CONDITION_IDS.get(volatile, 0)
        for stat in BOOSTS:
            row[f"{part}_boost_{stat}"], row[f"{part}_self_{stat}"] = effect.get("boosts", {}).get(stat, 0), own.get("boosts", {}).get(stat, 0)
        row[f"{part}_self_volatile"] = CONDITION_IDS.get(own.get("volatileStatus"), 0)
        row[f"{part}_onhit"] = part != "main" and name in SECONDARY_CODE

    def hidden_power(self, ivs: dict) -> tuple[str, int]:
        """Hidden Power's type and power"""
        if self.gen < 3:
            attack, defense, speed, special = (ivs[stat] // 2 for stat in ("atk", "def", "spe", "spa"))
            power = 5 * (special // 8 + 2 * (speed // 8) + 4 * (defense // 8) + 8 * (attack // 8)) + special % 4
            return HIDDEN_TYPES[4 * (attack % 4) + defense % 4], power // 2 + 31
        order = ("hp", "atk", "def", "spe", "spa", "spd")
        kind, power = (sum((ivs[stat] >> bit & 1) << k for k, stat in enumerate(order)) for bit in (0, 1))
        return HIDDEN_TYPES[kind * 15 // 63], power * 40 // 63 + 30

    def stats(self, mon: dict) -> tuple[int, list[int]]:
        """Maximum HP and the five other stats of a team member (Showdown's statModify)."""
        species, level = self.species[mon["species"]], mon["level"]
        plus, minus = self.natures[mon["nature"]]
        core = {stat: 2 * base + (mon["ivs"][stat] & (30 if self.gen < 3 else 31)) + mon["evs"][stat] // 4 for stat, base in species["baseStats"].items()}
        scale = {plus: 110, minus: 90} if plus != minus else {}
        values = [(core[stat] * level // 100 + 5) * scale.get(stat, 100) // 100 for stat in STATS]
        return species.get("maxHP") or (core["hp"] + 100) * level // 100 + 10, values


HIDDEN_TYPES = ("Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost", "Steel", "Fire", "Water", "Grass", "Electric", "Psychic", "Ice",
                "Dragon", "Dark")
ITEM_COLUMNS = ("berry", "choice", "plate", "ignores_klutz", "gift_power", "gift_type", "fling_power", "fling_status", "fling_volatile",
                "boosts_type", "resists", "heals", "dislikes", "pinch",
                "cures", "eaten", "halves_speed", "keeper", "owner", "memory", "drive", "gem", "crystal", "z_move", "z_from", "z_type", "mega",
                "mega_of", *(f"raises_{stat}" for stat in STATS))
# Items whose Showdown callbacks differ only in a type, a stat or an amount. Plates name their type themselves.
BOOSTS_TYPE = dict(oddincense="Psychic", rockincense="Rock", roseincense="Grass", seaincense="Water", waveincense="Water", blackbelt="Fighting",
                   blackglasses="Dark", charcoal="Fire", dragonfang="Dragon",
                   hardstone="Rock", magnet="Electric", metalcoat="Steel", miracleseed="Grass", mysticwater="Water", nevermeltice="Ice",
                   poisonbarb="Poison", sharpbeak="Flying", silkscarf="Normal",
                   silverpowder="Bug", softsand="Ground", spelltag="Ghost", twistedspoon="Psychic", fairyfeather="Fairy",
                   dragonscale="Dragon", pinkbow="Normal", polkadotbow="Normal")
RESISTS = dict(babiriberry="Steel", chartiberry="Rock", chilanberry="Normal", chopleberry="Fighting", cobaberry="Flying", colburberry="Dark",
               habanberry="Dragon", kasibberry="Ghost", kebiaberry="Poison",
               occaberry="Fire", passhoberry="Water", payapaberry="Psychic", rindoberry="Grass", shucaberry="Ground", tangaberry="Bug",
               wacanberry="Electric", yacheberry="Ice", roseliberry="Fairy")
DRIVES = dict(burndrive="Fire", chilldrive="Ice", dousedrive="Water", shockdrive="Electric")
DISLIKES = dict(aguavberry="spd", figyberry="atk", iapapaberry="def", magoberry="spe", wikiberry="spa")
PINCH = dict(liechiberry="atk", ganlonberry="def", petayaberry="spa", apicotberry="spd", salacberry="spe")
CURES = dict(aspearberry=1 << 6, cheriberry=1 << 4, chestoberry=1 << 5, pechaberry=1 << 2 | 1 << 3, rawstberry=1 << 1,
             burntberry=1 << 6, przcureberry=1 << 4, mintberry=1 << 5, psncureberry=1 << 2 | 1 << 3, iceberry=1 << 1)  # bits by STATUS
HALVES_SPEED = {"ironball", "machobrace", "poweranklet", "powerband", "powerbelt", "powerbracer", "powerlens", "powerweight"}
