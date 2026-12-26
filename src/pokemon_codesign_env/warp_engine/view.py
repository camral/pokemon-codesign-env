"""What one player knows of a battle, and the observation and action mask made from it.

The Showdown backend gets both from poke-env, which follows the battle's messages and requests. This module reads the same messages as the kernels
recorded them (see ``messages``) and keeps what poke-env's ``Battle`` and ``Pokemon`` would keep, their mistakes included, so that both backends
give the same observations: for example an opponent's PP is counted from the moves seen, and a line that poke-env fails on makes it lose the rest
of that update. Names in quotes are poke-env's.

Sides and Pokemon are numbered as in the engine; ``me`` is the player's side. A known move is a ``code``: its row, or ``typed`` + a type for a
Hidden Power whose type is known. A ``ref`` points to a known move: 32 * its list + its place, where lists 6 and 7 are those of a transformed Pokemon
(each Transform takes the other one, as the last request may still offer moves of the one before),
MIMIC + Pokemon (+ 8 if it is transformed) a move from Mimic (+ 16: one that it
has replaced since the last request), and OTHER + code a move that is in no list.
"""

import logging

import numpy as np
import warp as wp
from poke_env.battle import Effect, Field, Move, PokemonGender, PokemonType, SideCondition, Status, Weather
from poke_env.battle.move import DynamaxMove
from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.battle.effect import _ENDS_ON_TURN_EFFECTS
from poke_env.battle.side_condition import STACKABLE_CONDITIONS
from poke_env.battle.z_crystal import Z_CRYSTAL
from poke_env.data import GenData, to_id_str
from poke_env.environment import SinglesEnv

from .messages import BY_CATEGORY, BY_TYPE, BY_Z, ENDS, ENDS_1, FULL_POWER, HAZED, MISSED, NO_TARGET, STARTS, STARTS_1, STILL, TEXT, T
from .state import CB, MOVES, SLP, TEAM, TOX, Batch, active, bench_left, has, is_terrain, locked_move, only_move, spread_stat
from .tables import (ABILITY_IDS, BOOSTS, CONDITIONS, FIELD_CONDITIONS, ITEM_BASE, ITEM_IDS, MOVE_EFFECT, MOVE_IDS, SIDE_CONDITIONS, SPECIES_IDS,
    STATUS, TERRAINS, WEATHERS,
                     A, I, M, Tables, V, rows)
from .turn import MOVE, SWITCH, WAIT, Z_WAY, must_fight, way_on_offer

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

KNOWN = 32  # the most moves kept per Pokemon (16 but in Gen 3); more than four are seen when it calls others
MIMIC, OTHER = 32 * (TEAM + 2), 512
UNKNOWN, EMPTY = -1, -2  # items: not known, and the empty string of a request (0 is None)
FAINTED = 7  # after the engine's statuses
SPORTS = ("mudsport", "watersport")
FIELDS = ("electricterrain", "grassyterrain", "gravity", "magicroom", "mistyterrain", "mudsport", "neutralizinggas", "psychicterrain", "trickroom",
          "watersport", "wonderroom")  # in poke-env's order
MUD, WATER, GAS = map(FIELDS.index, ("mudsport", "watersport", "neutralizinggas"))
AS_ONE = ITEM_BASE  # "As One" without its rider, which is how a message names either ability
ELECTRIC, GRASSY, MISTY, PSYCHIC = map(FIELDS.index, TERRAINS)

# What the start or end of a condition does to the view
NOTHING, EFFECT, SIDE, FIELD, SPORT, ABILITY_OFF, RECHARGE, BY_MOVE, BY_VALUE = range(9)

# Features of the battle and of each Pokemon, by group, and their names in the encoder
BATTLE = dict(turn="battle.turn", force_switch="battle.force_switch", trapped="battle.trapped", wait="battle.wait", way="battle.can_mega_evolve",
              weather="battle.weather_id",
              field="battle.field_id.0", own_side="battle.own_side.condition_id.0", own_value="battle.own_side.condition_value.0",
              foe_side="battle.opponent_side.condition_id.0", foe_value="battle.opponent_side.condition_value.0",
              move="available_move.0.move_id", power="available_move.0.base_power", accuracy="available_move.0.accuracy",
              pp="available_move.0.pp_fraction", priority="available_move.0.priority", category="available_move.0.category_id",
              type="available_move.0.type_id")
MON = dict(present="present", revealed="revealed", level="level", shiny="shiny", species="species_id", type_0="type_id.0", type_1="type_id.1",
           gender="gender_id", active="active", fainted="fainted", hp="hp_fraction", status="status_id", status_counter="status_counter",
           item="item_id", ability="ability_id", last_move="last_move_id", move="move_id.0", pp="move_pp.0", first_turn="first_turn",
           must_recharge="must_recharge", preparing="preparing", boost="boost.accuracy", stat="stats.hp", effect="effect_id.0")
B = type("B", (), {name: k for k, name in enumerate(BATTLE)})
P = type("P", (), {name: k for k, name in enumerate(MON)})

WORDS = 8
Bits = wp.types.vector(length=WORDS, dtype=int)
MonPlaces, Seven = wp.types.vector(length=len(MON), dtype=int), wp.types.vector(length=7, dtype=int)
N_FIELDS, N_SIDES, N_MON = len(FIELDS), len(SIDE_CONDITIONS), len(MON)
_RULES = dict(  # number of dimensions
    begin=2, finish=2, named=1, layers=1, perish=1, effect_id=1, ends_with_turn=1, moves=2, move_values=2, item_id=1, keeps_item=1, ability_id=1,
    species_id=1, species_types=2, one_ability=1, base_species=1, type_id=1, gender_id=1, status_id=1, weather_id=1, field_id=1, side_id=1, most=1,
    battle_at=1, mon_at=2, step=1, ignored=1, forme_ability=1, named_as=1, hazed=1, calyrex=1, primal=1, mega=1, z_crystal=2, fallen=1, boosted=2, variants=2)
_NUMBERS = ("me", "typed", "recharge", "fight", "minimize", "charge", "yawn", "nightmare", "disable", "uproar", "typechange", "slowstart", "bide", "leechseed",
            "attract", "protect", "substitute", "magnitude", "beatup", "skillswap", "typeadd", "glaiverush", "protosynthesis", "quarkdrive", "quickguard",
            "pulse", "poltergeist", "dynamax", "instruct", "skydrop", "octolock", "mimicry", "normal", "unnamed", "adapter", "gen", "move_slots",
            "max_effects", "max_fields", "max_sides",
            "team_size",
            "pp_step", "move_step", "category_step", "actions")
_STATE = dict(
    turn=(), weather=(), field=(len(FIELDS),), sport=(2, 2), side=(2, len(SIDE_CONDITIONS)), active=(2,), seen=(2,), order=(2, TEAM), called=(2, 4),
    lost=(), problem=(),
    # The request, and what a refused choice told since: that the Pokemon is trapped, and bits of moves that Imprison disables
    wait=(), force_switch=(), trapped=(), way=(), max_moves=(), available=(MOVES,), switches=(), told_trapped=(), told_disabled=(),
    # Pokemon
    asked=(TEAM, MOVES),  # the moves in the last request, -1 for none
    asked_status=(TEAM,),
    level=(2, TEAM), full_hp=(2, TEAM), own_hp=(TEAM,), forme_ability=(2, TEAM), only_ability=(2, TEAM), added_type=(2, TEAM), tera_type=(2, TEAM),
    detail_tera=(2, TEAM), terastallized=(2, TEAM), dancing=(2, TEAM),
    known=(2, TEAM), detail=(2, TEAM), look=(2, TEAM), shape=(2, TEAM), hp=(2, TEAM), status=(2, TEAM), counter=(2, TEAM), item=(2, TEAM),
    ability=(2, TEAM), extra_ability=(2, TEAM), extra_type=(2, TEAM, 3), stats_of=(2, TEAM),
    active_turns=(2, TEAM), recharging=(2, TEAM), preparing=(2, TEAM),
    boosts=(2, TEAM, 7), stat=(TEAM, 5), transformed=(2, TEAM), mimic=(2, TEAM, 3), mimic_pp=(2, TEAM, 3), mimic_used=(2, TEAM, 2),
    # Moves
    key=(2, TEAM + 2, KNOWN), code=(2, TEAM + 2, KNOWN), pp=(2, TEAM + 2, KNOWN), used=(2, TEAM + 2, KNOWN), moves_known=(2, TEAM + 2), copied=(2,))
_ARRAYS = {1: wp.array(dtype=int), 2: wp.array2d(dtype=int), 3: wp.array3d(dtype=int), 4: wp.array4d(dtype=int)}
View = wp.struct(type("View", (), {"__module__": __name__, "__annotations__": {
    **{f"r_{name}": _ARRAYS[dims] for name, dims in _RULES.items()}, "r_move_values": wp.array2d(dtype=wp.float32), **dict.fromkeys(_NUMBERS, int),
    **{name: _ARRAYS[len(shape) + 1] for name, shape in _STATE.items()}, "effects": wp.array3d(dtype=Bits)}}))
Views = wp.array(dtype=View)  # one element, as ``Batch``


# Known moves


@wp.func
def as_max(v: Views, i: int, n: int) -> bool:
    """Whether poke-env offers the move as a Max Move"""
    return v[0].max_moves[i] != 0 and v[0].available[n, i] < OTHER


@wp.func
def typed_code(v: Views, row: int, kind: int) -> int:
    return wp.where(row == M.hiddenpower, v[0].typed + kind, row)


@wp.func
def key_of(v: Views, code: int) -> int:
    """``retrieve_id``"""
    return wp.where(code >= v[0].typed and code < v[0].recharge, M.hiddenpower, code)


@wp.func
def move_list(v: Views, i: int, s: int, k: int) -> int:
    return wp.where(v[0].transformed[s, k, i] != 0, TEAM - 1 + v[0].transformed[s, k, i], k)


@wp.func
def level_of(v: Views, i: int, s: int, k: int) -> int:
    return wp.where(v[0].transformed[s, k, i] != 0, 1, 0)


@wp.func
def mimic_ref(v: Views, i: int, s: int, k: int) -> int:
    return MIMIC + 8 * level_of(v, i, s, k) + k


@wp.func
def mimicked(v: Views, i: int, s: int, k: int) -> int:
    """The code of the move that replaces Mimic now, or -1"""
    return wp.max(v[0].mimic[s, k, level_of(v, i, s, k), i], 0) - 1


@wp.func(inline=False)
def find(v: Views, i: int, s: int, k: int, key: int) -> int:
    """``moves.get(key)``: the ref, or -1"""
    at = move_list(v, i, s, k)
    copy = mimicked(v, i, s, k)
    found = int(-1)
    for n in range(v[0].moves_known[s, at, i]):
        if copy >= 0 and v[0].key[s, at, n, i] == M.mimic:
            if key_of(v, copy) == key:
                found = mimic_ref(v, i, s, k)
        elif v[0].key[s, at, n, i] == key:
            found = 32 * at + n
    return found


@wp.func(inline=False)
def shown(v: Views, i: int, s: int, k: int, place: int) -> int:
    """The ref of the Pokemon's ``place``-th move in ``moves``, or -1"""
    at = move_list(v, i, s, k)
    copy = mimicked(v, i, s, k)
    count = v[0].moves_known[s, at, i]
    if copy < 0:
        return wp.where(place < count, 32 * at + place, -1)
    first = int(-1)  # the places of Mimic and of the same move learned otherwise, which share one entry
    second = int(-1)
    for n in range(count):
        if v[0].key[s, at, n, i] == M.mimic or v[0].key[s, at, n, i] == key_of(v, copy):
            if first < 0:
                first = n
            else:
                second = n
    n = place
    if second >= 0 and place >= second:
        n = place + 1
    if n >= count:
        return -1
    if second >= 0 and n == first:
        n = second
    return wp.where(v[0].key[s, at, n, i] == M.mimic, mimic_ref(v, i, s, k), 32 * at + n)


@wp.func
def code_of(v: Views, i: int, s: int, ref: int) -> int:
    if ref >= OTHER:
        return ref - OTHER
    if ref >= MIMIC:
        return wp.abs(v[0].mimic[s, ref % 8, (ref - MIMIC) // 8, i]) - 1
    return v[0].code[s, ref // 32, ref % 32, i]


@wp.func
def most_pp(v: Views, code: int) -> int:
    return v[0].r_moves[code, 1]


@wp.func
def full_pp(v: Views, i: int, s: int, ref: int) -> int:
    """``max_pp`` of a known move, which from Gen 5 on is 5 at most for one that came with a Transform"""
    most = most_pp(v, code_of(v, i, s, ref))
    return wp.where(v[0].gen > 4 and ref >= 32 * TEAM and ref < MIMIC, wp.min(most, 5), most)


@wp.func
def pp_of(v: Views, i: int, s: int, ref: int) -> int:
    if ref >= OTHER:
        return most_pp(v, ref - OTHER)
    if ref >= MIMIC:
        return v[0].mimic_pp[s, ref % 8, (ref - MIMIC) // 8, i]
    return v[0].pp[s, ref // 32, ref % 32, i]


@wp.func
def set_pp_of(v: Views, i: int, s: int, ref: int, value: int):
    if ref >= MIMIC:
        v[0].mimic_pp[s, ref % 8, (ref - MIMIC) // 8, i] = value
    else:
        v[0].pp[s, ref // 32, ref % 32, i] = value


@wp.func
def set_used(v: Views, i: int, s: int, ref: int, value: int):
    if ref >= MIMIC:
        v[0].mimic_used[s, ref % 8, (ref - MIMIC) // 8, i] = value
    else:
        v[0].used[s, ref // 32, ref % 32, i] = value


@wp.func
def use_pp(v: Views, i: int, s: int, ref: int, amount: int):
    set_pp_of(v, i, s, ref, wp.max(pp_of(v, i, s, ref) - amount, 0))


@wp.func(inline=False)
def append_move(v: Views, i: int, s: int, at: int, key: int, code: int, pp: int) -> int:
    n = v[0].moves_known[s, at, i] + 0
    if n >= v[0].key.shape[2]:
        v[0].problem[i] = 1
        return -1
    v[0].key[s, at, n, i] = key
    v[0].code[s, at, n, i] = code
    v[0].pp[s, at, n, i] = pp
    v[0].used[s, at, n, i] = 0
    v[0].moves_known[s, at, i] = n + 1
    return 32 * at + n


@wp.func
def fits_crystal(v: Views, i: int, code: int) -> bool:
    """Whether a move of the active Pokemon is among poke-env's ``available_z_moves``"""
    item = wp.max(v[0].item[v[0].me, v[0].active[v[0].me, i], i], 0)
    if v[0].r_z_crystal[item, 1] != 0:
        return key_of(v, code) + 1 == v[0].r_z_crystal[item, 1]
    return v[0].r_z_crystal[item, 0] != 0 and v[0].r_moves[code, 7] == v[0].r_z_crystal[item, 0]


@wp.func(inline=False)
def add_move(v: Views, i: int, s: int, k: int, code: int) -> int:
    """``_add_move``: the ref, or -1 for a move that is not stored"""
    key = key_of(v, code)
    ref = find(v, i, s, k, key)
    if ref >= 0:
        return ref
    if v[0].r_moves[code, 2] == 0:
        return -1
    at = move_list(v, i, s, k)
    for n in range(v[0].moves_known[s, at, i]):  # Mimic itself, hidden behind the move it copied
        if v[0].key[s, at, n, i] == key:
            return 32 * at + n
    return append_move(v, i, s, at, key, code, wp.where(at >= TEAM, wp.min(most_pp(v, code), 5), most_pp(v, code)))


@wp.func(inline=False)
def learn(v: Views, i: int, s: int, k: int, code: int):
    """A move that the request lists"""
    if v[0].transformed[s, k, i] != 0 or v[0].mimic[s, k, 0, i] > 0:
        add_move(v, i, s, k, code)
        return
    if v[0].r_moves[code, 2] == 0:
        return
    for n in range(v[0].moves_known[s, k, i]):
        if v[0].key[s, k, n, i] == key_of(v, code):
            return
    append_move(v, i, s, k, key_of(v, code), code, most_pp(v, code))


# Pokemon


@wp.func
def has_effect(v: Views, i: int, s: int, k: int, bit: int) -> bool:
    return bit >= 0 and ((v[0].effects[s, k, i][bit >> 5] >> (bit & 31)) & 1) != 0


@wp.func
def start_effect(v: Views, i: int, s: int, k: int, bit: int):
    bits = v[0].effects[s, k, i]
    bits[bit >> 5] = bits[bit >> 5] | (1 << (bit & 31))
    v[0].effects[s, k, i] = bits


@wp.func
def end_effect(v: Views, i: int, s: int, k: int, bit: int):
    bits = v[0].effects[s, k, i]
    bits[bit >> 5] = bits[bit >> 5] & ~(1 << (bit & 31))
    if bit == v[0].protosynthesis or bit == v[0].quarkdrive:  # with the effect that names the stat
        for word in range(WORDS):
            bits[word] = bits[word] & ~v[0].r_variants[int(bit == v[0].quarkdrive), word]
    v[0].effects[s, k, i] = bits
    if bit == v[0].typechange:
        clear_types(v, i, s, k)
    elif bit == v[0].typeadd:
        v[0].added_type[s, k, i] = 0
    elif bit == v[0].skillswap:
        v[0].extra_ability[s, k, i] = 0


@wp.func
def clear_types(v: Views, i: int, s: int, k: int):
    for n in range(3):
        v[0].extra_type[s, k, n, i] = 0
    v[0].added_type[s, k, i] = 0


@wp.func
def clear_effects(v: Views, i: int, s: int, k: int):
    if has_effect(v, i, s, k, v[0].typechange):
        clear_types(v, i, s, k)
    if has_effect(v, i, s, k, v[0].typeadd):
        v[0].added_type[s, k, i] = 0
    if has_effect(v, i, s, k, v[0].skillswap):
        v[0].extra_ability[s, k, i] = 0
    v[0].effects[s, k, i] = Bits()


@wp.func
def base_ability_of(v: Views, i: int, s: int, k: int) -> int:
    """That of the forme it changed to, the one seen, or the only one its species has"""
    if v[0].forme_ability[s, k, i] != 0:
        return v[0].forme_ability[s, k, i]
    if v[0].ability[s, k, i] != 0:
        return v[0].ability[s, k, i]
    return v[0].only_ability[s, k, i]


@wp.func
def ability_of(v: Views, i: int, s: int, k: int) -> int:
    extra = v[0].extra_ability[s, k, i]
    return wp.where(extra != 0, extra, base_ability_of(v, i, s, k))


@wp.func(inline=False)
def set_ability_of(v: Views, i: int, s: int, k: int, ability: int):
    """The setter of ``ability``"""
    if v[0].extra_ability[s, k, i] != 0:
        v[0].extra_ability[s, k, i] = ability
    elif v[0].ability[s, k, i] == 0 and v[0].forme_ability[s, k, i] == 0:
        v[0].ability[s, k, i] = ability
    elif ability != base_ability_of(v, i, s, k):
        v[0].extra_ability[s, k, i] = ability


@wp.func
def base_type_of(v: Views, i: int, s: int, k: int, n: int) -> int:
    """``base_types``: without Terastallization"""
    if v[0].extra_type[s, k, 0, i] != 0:
        return v[0].extra_type[s, k, n, i]
    return v[0].r_species_types[v[0].shape[s, k, i], n]


@wp.func
def type_id_of(v: Views, i: int, s: int, k: int, n: int) -> int:
    """``types``, 0 for none"""
    if v[0].terastallized[s, k, i] != 0:
        return wp.where(n == 0, v[0].tera_type[s, k, i], 0)
    if n == 0:
        return base_type_of(v, i, s, k, 0)
    second = base_type_of(v, i, s, k, 1)
    if n == 1 and second != 0:
        return second
    return wp.where((n == 1) == (second == 0), v[0].added_type[s, k, i], 0)


@wp.func(inline=False)
def change_types(v: Views, i: int, s: int, k: int, first: int, second: int, third: int):
    """The effect ``typechange`` begins. The types are the engine's; those that are none are left out."""
    start_effect(v, i, s, k, v[0].typechange)
    clear_types(v, i, s, k)
    kinds = wp.vec3i(v[0].r_type_id[first], v[0].r_type_id[second], v[0].r_type_id[third])
    count = int(0)
    for n in range(3):
        if kinds[n] != 0:
            v[0].extra_type[s, k, count, i] = kinds[n]
            count += 1


@wp.func
def meet(v: Views, i: int, s: int, k: int):
    """``get_pokemon``: a Pokemon not seen before joins its team, known by its name alone"""
    if v[0].known[s, k, i] != 0:
        return
    n = v[0].seen[s, i] + 0
    v[0].order[s, n, i] = k
    v[0].seen[s, i] = n + 1
    v[0].known[s, k, i] = 1


@wp.func(inline=False)
def take_shape(v: Views, i: int, s: int, k: int, species: int):
    """``_update_from_pokedex``"""
    v[0].shape[s, k, i] = species
    if v[0].r_forme_ability[species] != 0:
        v[0].forme_ability[s, k, i] = v[0].r_forme_ability[species]
    elif v[0].forme_ability[s, k, i] != 0:
        v[0].forme_ability[s, k, i] = 0
    else:
        v[0].only_ability[s, k, i] = v[0].r_one_ability[species]


@wp.func(inline=False)
def read_details(v: Views, i: int, s: int, k: int, forme: int, level: int, gender: int, tera: int):
    """``_update_from_details``. ``tera`` is 0 or 1 + a type."""
    species = v[0].r_named_as[forme]
    if v[0].detail[s, k, i] == species + 1 and v[0].level[s, k, i] == level and v[0].detail_tera[s, k, i] == tera:
        return
    v[0].detail[s, k, i] = species + 1
    v[0].level[s, k, i] = level
    v[0].detail_tera[s, k, i] = tera
    if tera != 0:
        v[0].tera_type[s, k, i] = v[0].r_type_id[tera - 1]
    if species != v[0].look[s, k, i] or level != 100 or gender != 0:  # else it compares an id with an id
        v[0].look[s, k, i] = species
        take_shape(v, i, s, k, species)


@wp.func
def read_hp(v: Views, i: int, s: int, k: int, hp: int, most: int, ill: int):
    """``set_hp_status``"""
    v[0].hp[s, k, i] = hp
    if hp == 0:
        v[0].status[s, k, i] = FAINTED
        return
    v[0].full_hp[s, k, i] = most
    v[0].status[s, k, i] = ill
    if ill == SLP:
        end_effect(v, i, s, k, v[0].yawn)


@wp.func
def cure(v: Views, i: int, s: int, k: int, ill: int):
    """``cure_status`` of a given status"""
    if v[0].status[s, k, i] == ill:
        v[0].status[s, k, i] = 0
        v[0].counter[s, k, i] = 0


@wp.func
def clear_boosts(v: Views, i: int, s: int, k: int):
    for stat in range(7):
        v[0].boosts[s, k, stat, i] = 0


@wp.func
def undo_transform(v: Views, i: int, s: int, k: int):
    v[0].stats_of[s, k, i] = 0
    v[0].transformed[s, k, i] = 0
    v[0].mimic[s, k, 0, i] = -wp.abs(v[0].mimic[s, k, 0, i])  # kept, as the last request may still offer the move


@wp.func(inline=False)
def switch_out(v: Views, i: int, s: int, k: int):
    if ability_of(v, i, s, k) == A.regenerator and (v[0].item[s, k, i] == I.abilityshield or v[0].field[GAS, i] == 0) and v[0].status[s, k,
            i] != FAINTED:
        v[0].hp[s, k, i] = wp.min(v[0].hp[s, k, i] + v[0].full_hp[s, k, i] // 3, v[0].full_hp[s, k, i])
    clear_boosts(v, i, s, k)
    clear_effects(v, i, s, k)
    v[0].active_turns[s, k, i] = 0
    v[0].recharging[s, k, i] = 0
    v[0].preparing[s, k, i] = 0
    v[0].extra_ability[s, k, i] = 0
    undo_transform(v, i, s, k)
    clear_types(v, i, s, k)
    if v[0].status[s, k, i] == TOX:
        v[0].counter[s, k, i] = 0
    for n in range(v[0].moves_known[s, k, i]):
        v[0].used[s, k, n, i] = 0


@wp.func(inline=False)
def faint(v: Views, i: int, s: int, k: int):
    v[0].hp[s, k, i] = 0
    v[0].status[s, k, i] = FAINTED
    v[0].extra_ability[s, k, i] = 0
    undo_transform(v, i, s, k)
    clear_effects(v, i, s, k)


@wp.func(inline=False)
def transform(v: Views, i: int, s: int, k: int, other: int, n: int):
    """Pokemon ``k`` becomes the opponent's ``n``, as far as that one is known"""
    ability = ability_of(v, i, other, n)
    if ability != 0:
        v[0].extra_ability[s, k, i] = ability
    kinds = wp.vec3i(base_type_of(v, i, other, n, 0), base_type_of(v, i, other, n, 1), base_type_of(v, i, other, n, 2))
    for place in range(3):
        v[0].extra_type[s, k, place, i] = kinds[place]
    v[0].added_type[s, k, i] = v[0].added_type[other, n, i]
    into = TEAM + v[0].copied[s, i]
    v[0].copied[s, i] = 1 - v[0].copied[s, i]
    v[0].moves_known[s, into, i] = 0
    for place in range(KNOWN):
        ref = shown(v, i, other, n, place)
        if ref < 0:
            break
        code = code_of(v, i, other, ref)
        append_move(v, i, s, into, code, code, wp.min(most_pp(v, code), 5))
    v[0].transformed[s, k, i] = into - TEAM + 1
    v[0].stats_of[s, k, i] = v[0].look[other, n, i] + 1
    v[0].mimic[s, k, 1, i] = -wp.abs(v[0].mimic[s, k, 1, i])
    for stat in range(7):
        v[0].boosts[s, k, stat, i] = v[0].boosts[other, n, stat, i]


@wp.func(inline=False)
def moved(v: Views, i: int, s: int, k: int, code: int, use: bool, reveal: bool, pressure: int):
    v[0].recharging[s, k, i] = 0
    v[0].preparing[s, k, i] = 0
    ref = int(-1)
    if reveal:
        ref = add_move(v, i, s, k, code)
    if use:
        if ref >= 0:
            use_pp(v, i, s, ref, 1 + pressure)
        for place in range(KNOWN):  # a move hidden by its copy from Mimic keeps its mark
            seen = shown(v, i, s, k, place)
            if seen < 0:
                break
            set_used(v, i, s, seen, int(seen == ref))
    if v[0].status[s, k, i] == SLP:
        v[0].counter[s, k, i] = v[0].counter[s, k, i] + 1
    if has_effect(v, i, s, k, v[0].glaiverush):
        end_effect(v, i, s, k, v[0].glaiverush)
    elif use and ref >= 0:
        if v[0].r_moves[code_of(v, i, s, ref), 4] != 0:  # an electric attack
            end_effect(v, i, s, k, v[0].charge)


@wp.func(inline=False)
def last_move(v: Views, i: int, s: int, k: int) -> int:
    """The code of ``last_move``, or -1"""
    for place in range(KNOWN):
        ref = shown(v, i, s, k, place)
        if ref < 0:
            break
        used = int(0)
        if ref >= MIMIC:
            used = v[0].mimic_used[s, ref % 8, (ref - MIMIC) // 8, i]
        else:
            used = v[0].used[s, ref // 32, ref % 32, i]
        if used != 0:
            return code_of(v, i, s, ref)
    return -1


@wp.func(inline=False)
def named(v: Views, i: int, who: int) -> int:
    """``get_pokemon``: 16 * side + slot of the Pokemon that a message's ``ref`` makes poke-env think of. A foe's Illusion deceives it; of the
    own team it knows since the last request who is really there."""
    if who < 0:
        return who
    s = (who >> 4) & 1
    k = wp.where(who >= 32, (who >> 5) - 1, who & 7)
    now = v[0].active[s, i] + 0
    if (who & 8) != 0 and s == v[0].me and now >= 0 and now != k and v[0].known[s, k, i] != 0:
        if base_ability_of(v, i, s, k) != A.illusion and base_ability_of(v, i, s, now) == A.illusion:
            k = now
    return 16 * s + k


# Messages. Each function returns False where poke-env raises an error, which makes it skip the rest of the update.


@wp.func
def end_field(v: Views, i: int, field: int) -> bool:
    there = v[0].field[field, i] != 0
    v[0].field[field, i] = 0
    return there


@wp.func
def stop_sports(v: Views, i: int, s: int, reading: bool) -> bool:
    """A Pokemon that leaves ends its Mud Sport and Water Sport (``Gen4ProtocolAdapter``)"""
    fine = bool(True)
    for sport in range(2):
        if v[0].sport[sport, s, i] != 0:
            v[0].sport[sport, s, i] = 0
            if v[0].sport[sport, 1 - s, i] == 0 and reading and fine:
                fine = end_field(v, i, wp.where(sport == 0, MUD, WATER))
    return fine


@wp.func(inline=False)
def condition_starts(v: Views, i: int, s: int, k: int, condition: int, value: int) -> bool:
    does = v[0].r_begin[condition - CB, 0]
    arg = v[0].r_begin[condition - CB, 1]
    if does == SIDE:
        v[0].side[s, arg, i] = v[0].side[s, arg, i] + 1
        return True
    if does == FIELD:
        if is_terrain(condition):
            v[0].field[ELECTRIC, i] = 0
            v[0].field[GRASSY, i] = 0
            v[0].field[MISTY, i] = 0
            v[0].field[PSYCHIC, i] = 0
        v[0].field[arg, i] = 1
        return True
    meet(v, i, s, k)
    if does == EFFECT:
        start_effect(v, i, s, k, arg)
    elif does == BY_VALUE:
        start_effect(v, i, s, k, v[0].r_layers[value])
    elif does == BY_MOVE:
        start_effect(v, i, s, k, v[0].r_named[MOVE_EFFECT + value])
    elif does == RECHARGE:
        v[0].recharging[s, k, i] = 1
    elif does == ABILITY_OFF:
        v[0].extra_ability[s, k, i] = 0
    return True


@wp.func(inline=False)
def side_ends(v: Views, i: int, s: int, side: int) -> bool:
    there = v[0].side[s, side, i] != 0
    v[0].side[s, side, i] = 0
    return there


@wp.func(inline=False)
def condition_ends(v: Views, i: int, s: int, k: int, condition: int, value: int) -> bool:
    does = v[0].r_finish[condition - CB, 0]
    arg = v[0].r_finish[condition - CB, 1]
    if does == SIDE:
        return side_ends(v, i, s, arg)
    if does == FIELD:
        return end_field(v, i, arg)
    meet(v, i, s, k)
    if does == EFFECT:
        end_effect(v, i, s, k, arg)
    elif does == BY_MOVE:
        end_effect(v, i, s, k, v[0].r_named[MOVE_EFFECT + value])
    return True


@wp.func
def calls_unowned(row: int) -> bool:
    return row == M.copycat or row == M.metronome or row == M.naturepower


@wp.func
def calls_pledge(row: int) -> bool:
    return row == M.firepledge or row == M.grasspledge or row == M.waterpledge


@wp.func(inline=False)
def called_again(v: Views, i: int, s: int, row: int, caller: int) -> bool:
    """Whether a move called this move after being called itself, which the adapter shows as an animation"""
    again = bool(False)
    free = int(-1)
    for n in range(4):
        if v[0].called[s, n, i] == caller + 1:
            again = True
        if v[0].called[s, n, i] == 0 and free < 0:
            free = n
    if (again or calls_unowned(caller) or caller == M.sleeptalk) and free >= 0:
        v[0].called[s, free, i] = row + 1
    return again


@wp.func(inline=False)
def pressed(v: Views, i: int, s: int, row: int, other: int) -> int:
    """``_pressure_on``: whether the target's Pressure takes another PP, for all poke-env knows"""
    t = 1 - s
    n = v[0].active[t, i] + 0
    if other >= 0 and v[0].r_moves[row, 5] == 0:
        t = other >> 4
        n = other & 7
        meet(v, i, t, n)
    if n < 0:
        return 0
    return int(ability_of(v, i, t, n) == A.pressure and v[0].status[t, n, i] != FAINTED and v[0].r_moves[row, 3] != 0)


@wp.func(inline=False)
def read_move(v: Views, i: int, s: int, k: int, row: int, other: int, notes: int, cause: int) -> bool:
    """A ``move`` line. ``notes`` are the marks after it, the last one first."""
    MOVE_EFFECT  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    meet(v, i, s, k)
    left = int(notes)
    failed = bool(False)
    still = bool(False)
    while left != 0:
        still = still or left % 8 == STILL
        left //= 8
    left = notes
    if left % 8 == MISSED:
        left //= 8
        failed = True
    if left % 8 == STILL:
        left //= 8
        failed = True
    if left % 8 == NO_TARGET:
        left //= 8
        failed = True
    if left % 8 == NO_TARGET:
        left //= 8
    while left % 8 == STILL:
        left //= 8
    if left % 8 == BY_Z:
        left //= 8
    use = v[0].dancing[s, k, i] == 0
    reveal = use
    v[0].dancing[s, k, i] = 0
    caller = int(-1)
    drawn = left % 8 == FULL_POWER or left % 8 == BY_TYPE or left % 8 == BY_CATEGORY
    if drawn:
        left //= 8
    if left == 0:  # else the last part of the line is still a mark, and the cause goes unnoticed
        if (cause == V.lockedmove and not drawn) or cause == V.magiccoat:
            use = False
            reveal = False
        elif cause == A.magicbounce or cause == A.dancer:
            set_ability_of(v, i, s, k, cause)
            if cause == A.dancer:
                return True
            use = False
            reveal = False
        elif cause >= MOVE_EFFECT and cause != MOVE_EFFECT + M.pursuit:
            caller = cause - MOVE_EFFECT
            if v[0].gen < 4 and caller != M.sleeptalk:  # named without "move:", which poke-env knows of four moves only
                use = caller != M.mirrormove and caller != M.magiccoat and caller != M.skyattack
                reveal = use
                caller = -1
            reveal = reveal and not calls_unowned(caller) and caller != M.round
            if calls_pledge(caller):
                caller = -1
    if row == M.minimize:
        start_effect(v, i, s, k, v[0].minimize)
    target = other + 0
    if still:
        target = -1
    pressure = pressed(v, i, s, row, target)
    if caller >= 0:
        moved(v, i, s, k, row, False, reveal, 0)
        ref = find(v, i, s, k, caller)
        if ref < 0:
            return False
        use_pp(v, i, s, ref, pressure)
        return True
    if not failed and (calls_unowned(row) or row == M.sleeptalk):
        pressure = 0
    moved(v, i, s, k, row, use, reveal, pressure)
    return True


@wp.func(inline=False)
def read_switch(v: Views, b: Batch, i: int, who: int, species: int, tera: int, hp: int, most: int, ill: int):
    s = (who >> 4) & 1
    k = wp.where(who >= 32, (who >> 5) - 1, who & 7)
    old = v[0].active[s, i] + 0
    if old >= 0:
        switch_out(v, i, s, old)
    meet(v, i, s, k)
    v[0].active[s, i] = k
    read_details(v, i, s, k, species, b[0].level[s, who & 7, i], b[0].gender[s, k, i], tera)
    read_hp(v, i, s, k, hp, most, ill)


@wp.func
def tell_kit(v: Views, i: int, k: int, item: int, ability: int):
    me = v[0].me
    v[0].item[me, k, i] = wp.where(item == 0, EMPTY, item)
    if v[0].forme_ability[me, k, i] != 0:
        v[0].forme_ability[me, k, i] = ability
    else:
        v[0].ability[me, k, i] = ability


@wp.func
def read_kit(v: Views, b: Batch, i: int, k: int):
    """The item and ability of an own Pokemon, as a request tells them"""
    tell_kit(v, i, k, b[0].item[v[0].me, k, i] + 0, b[0].base_ability[v[0].me, k, i] + 0)


@wp.func(inline=False)
def was_illusioned(v: Views, b: Batch, i: int, k: int):
    """The own Pokemon ``k`` was not there after all: poke-env reads its last request again and learns its moves, even those of a Transform."""
    me = v[0].me
    if v[0].asked[k, 0, i] < 0:  # before the first request there is nothing to read
        v[0].status[me, k, i] = 0
        switch_out(v, i, me, k)
        return
    read_hp(v, i, me, k, b[0].hp[me, k, i], b[0].max_hp[me, k, i], b[0].status[me, k, i])
    read_details(v, i, me, k, b[0].species[me, k, i], b[0].level[me, k, i], b[0].gender[me, k, i], 0)
    read_kit(v, b, i, k)
    if v[0].asked_status[k, i] == TOX:  # Natural Cure may have worked since
        v[0].counter[me, k, i] = 0
    for slot in range(MOVES):
        if v[0].asked[k, slot, i] >= 0:
            learn(v, i, me, k, v[0].asked[k, slot, i] + 0)
    switch_out(v, i, me, k)


@wp.func(inline=False)
def end_illusion(v: Views, b: Batch, i: int, who: int, species: int) -> bool:
    """``end_illusion``: the Pokemon that seemed to be there was not"""
    ref = named(v, i, who)
    s = ref >> 4
    k = ref & 7
    old = v[0].active[s, i] + 0
    if old < 0:
        return False
    meet(v, i, s, k)
    if k == old:
        return True
    read_details(v, i, s, k, species, b[0].level[s, k, i], b[0].gender[s, k, i], 0)
    v[0].hp[s, k, i] = v[0].hp[s, old, i] + 0
    v[0].full_hp[s, k, i] = v[0].full_hp[s, old, i] + 0
    v[0].status[s, k, i] = 0
    v[0].hp[s, old, i] = 0
    v[0].full_hp[s, old, i] = 0
    v[0].status[s, old, i] = 0
    if s == v[0].me:
        was_illusioned(v, b, i, old)
    else:
        switch_out(v, i, s, old)
    v[0].active[s, i] = k
    return True


@wp.func(inline=False)
def read_ability(v: Views, i: int, s: int, k: int, ability: int, cause: int):
    """An ``-ability`` line"""
    MOVE_EFFECT  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if v[0].r_calyrex[v[0].look[s, k, i]] != 0:
        if ability == AS_ONE or ability == A.unnerve or ability == A.chillingneigh or ability == A.grimneigh:
            return
    if cause == A.trace:
        if ability_of(v, i, s, k) != A.trace:
            if v[0].extra_ability[s, k, i] != 0:
                v[0].extra_ability[s, k, i] = 0
            else:
                v[0].ability[s, k, i] = 0
            set_ability_of(v, i, s, k, A.trace)
        set_ability_of(v, i, s, k, ability)
    elif ability == A.neutralizinggas:
        set_ability_of(v, i, s, k, ability)
        v[0].field[GAS, i] = 1
    elif cause >= MOVE_EFFECT:
        v[0].extra_ability[s, k, i] = ability
    else:
        set_ability_of(v, i, s, k, ability)


@wp.func(inline=False)
def read_item(v: Views, i: int, s: int, k: int, item: int, other: int, cause: int) -> bool:
    """An ``-item`` line"""
    MOVE_EFFECT  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if other >= 0:
        if cause != MOVE_EFFECT + M.thief and cause != MOVE_EFFECT + M.covet and cause != MOVE_EFFECT + M.bestow and cause != A.pickpocket \
                and cause != A.magician:
            return False
        meet(v, i, other >> 4, other & 7)
        v[0].item[s, k, i] = item
        if cause < ITEM_BASE:
            set_ability_of(v, i, s, k, cause)
        v[0].item[other >> 4, other & 7, i] = 0
    elif cause == MOVE_EFFECT + M.trick or cause == MOVE_EFFECT + M.switcheroo or cause == A.magician:
        if v[0].item[s, k, i] == UNKNOWN:
            v[0].item[s, k, i] = item
    else:
        v[0].item[s, k, i] = item
    return True


@wp.func(inline=False)
def read_active(v: Views, i: int, s: int, k: int, what: int, other: int) -> bool:
    """An ``-activate`` line"""
    if what == A.mummy or what == A.wanderingspirit:  # Protective Pads: poke-env looks for whom it touched
        return False
    if what == MOVE_EFFECT + M.trick:
        t = other >> 4
        n = other & 7
        meet(v, i, t, n)
        own = v[0].item[s, k, i] + 0
        v[0].item[s, k, i] = v[0].item[t, n, i] + 0
        v[0].item[t, n, i] = own
    elif what == A.dancer:
        v[0].dancing[s, k, i] = 1
    else:
        start_effect(v, i, s, k, v[0].r_named[what])
    return True


@wp.func(inline=False)
def swapped(v: Views, i: int, s: int, k: int, now: int, before: int):
    """A Skill Swap that names both abilities"""
    start_effect(v, i, s, k, v[0].skillswap)
    if ability_of(v, i, s, k) == 0:
        v[0].ability[s, k, i] = before
    v[0].extra_ability[s, k, i] = now


@wp.func(inline=False)
def copy_types(v: Views, i: int, s: int, k: int, t: int, n: int):
    """Reflect Type"""
    kinds = wp.vec3i(base_type_of(v, i, t, n, 0), base_type_of(v, i, t, n, 1), base_type_of(v, i, t, n, 2))
    if v[0].terastallized[t, n, i] != 0:
        kinds = wp.vec3i(v[0].tera_type[t, n, i], 0, 0)
    added = v[0].added_type[t, n, i] + 0
    start_effect(v, i, s, k, v[0].typechange)
    clear_types(v, i, s, k)
    count = int(0)
    for place in range(3):
        if kinds[place] != 0 and kinds[place] != v[0].unnamed:
            v[0].extra_type[s, k, count, i] = kinds[place]
            count += 1
    if count == 0:
        v[0].extra_type[s, k, 0, i] = v[0].normal
    v[0].added_type[s, k, i] = added


@wp.func(inline=False)
def swap_stages(v: Views, i: int, s: int, k: int, t: int, n: int, cause: int):
    for stat in range(7):
        if (cause == MOVE_EFFECT + M.guardswap and stat != 1 and stat != 3) or (cause == MOVE_EFFECT + M.powerswap and stat != 0 and stat != 2):
            continue
        own = v[0].boosts[s, k, stat, i] + 0
        v[0].boosts[s, k, stat, i] = v[0].boosts[t, n, stat, i] + 0
        v[0].boosts[t, n, stat, i] = own


@wp.func(inline=False)
def end_turn(v: Views, i: int, turn: int):
    v[0].turn[i] = turn
    for call in range(4):
        v[0].called[0, call, i] = 0
        v[0].called[1, call, i] = 0
    for s in range(2):
        k = v[0].active[s, i] + 0
        if k < 0:
            continue
        v[0].active_turns[s, k, i] = v[0].active_turns[s, k, i] + 1
        if v[0].status[s, k, i] == TOX:
            v[0].counter[s, k, i] = v[0].counter[s, k, i] + 1
        bits = v[0].effects[s, k, i]
        for word in range(WORDS):
            bits[word] = bits[word] & ~v[0].r_ends_with_turn[word]
        v[0].effects[s, k, i] = bits


@wp.func(inline=False)
def read_other(v: Views, b: Batch, i: int, kind: int, s: int, k: int, what: int, other: int, value: int, hp: int, most: int, ill: int,
               cause: int) -> bool:
    """Every line about one Pokemon but its moves and switches"""
    ITEM_BASE; MOVE_EFFECT; CB  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    meet(v, i, s, k)
    t = wp.max(other, 0) >> 4
    n = wp.max(other, 0) & 7
    if kind == T.damage or kind == T.heal:
        read_hp(v, i, s, k, hp, most, ill)
        if what > 0 and what < ITEM_BASE:
            if other >= 0 and what != A.disguise:
                if kind == T.damage:
                    meet(v, i, t, n)
                    set_ability_of(v, i, t, n, what)
                else:
                    set_ability_of(v, i, s, k, what)
        elif what >= ITEM_BASE and what < CB:
            if kind == T.damage and other >= 0:
                meet(v, i, t, n)
                v[0].item[t, n, i] = what
            elif kind == T.damage:
                v[0].item[s, k, i] = what
            elif other < 0 and v[0].item[s, k, i] != 0 and v[0].r_keeps_item[what] != 0:
                v[0].item[s, k, i] = what
    elif kind == T.struggled or kind == T.wished or kind == T.replaced or kind == T.wish or kind == T.split_silent or kind == T.split or kind == T.revived:
        read_hp(v, i, s, k, hp, most, ill)
    elif kind == T.boost or kind == T.boost_silent:
        v[0].boosts[s, k, what, i] = wp.min(v[0].boosts[s, k, what, i] + value, 6)
    elif kind == T.unboost:
        v[0].boosts[s, k, what, i] = wp.max(v[0].boosts[s, k, what, i] - value, -6)
    elif kind == T.setboost:
        if value > 6:
            return False
        v[0].boosts[s, k, 0, i] = value
    elif kind == T.as_one:
        read_ability(v, i, s, k, AS_ONE, 0)
    elif kind == T.ability_boost or kind == T.ability or kind == T.weather_kept:
        read_ability(v, i, s, k, what, 0)
    elif kind == T.pressure:
        if s == v[0].me:  # nobody else is told
            read_ability(v, i, s, k, A.pressure, 0)
    elif kind == T.new_ability:
        read_ability(v, i, s, k, what, cause)
    elif kind == T.restored or kind == T.restored_z:
        for stat in range(7):
            v[0].boosts[s, k, stat, i] = wp.max(v[0].boosts[s, k, stat, i], 0)
    elif kind == T.taken:
        for stat in range(7):
            v[0].boosts[s, k, stat, i] = wp.min(v[0].boosts[s, k, stat, i], 0)
    elif kind == T.clear:
        clear_boosts(v, i, s, k)
    elif kind == T.invert:
        for stat in range(7):
            v[0].boosts[s, k, stat, i] = -v[0].boosts[s, k, stat, i]
    elif kind == T.copyboost:  # poke-env copies them the other way round
        meet(v, i, t, n)
        for stat in range(7):
            v[0].boosts[t, n, stat, i] = v[0].boosts[s, k, stat, i]
    elif kind == T.swapboost:
        meet(v, i, t, n)
        swap_stages(v, i, s, k, t, n, cause)
    elif kind == T.status or kind == T.status_silent:
        v[0].status[s, k, i] = ill
    elif kind == T.cured or kind == T.cured_silent or kind == T.cured_natural or kind == T.cured_move:
        cure(v, i, s, k, ill)
    elif kind == T.nightmare_end:
        end_effect(v, i, s, k, v[0].nightmare)
    elif kind == T.start_disable or kind == T.start_cursed:
        start_effect(v, i, s, k, v[0].disable)
    elif kind == T.perish:
        start_effect(v, i, s, k, v[0].r_perish[value])
    elif kind == T.perish_silent:
        start_effect(v, i, s, k, v[0].r_perish[3])
    elif kind == T.uproar_goes_on:
        start_effect(v, i, s, k, v[0].uproar)
    elif kind == T.typechange:
        change_types(v, i, s, k, value, b[0].no_type, b[0].no_type)
    elif kind == T.types_shown or kind == T.types_burned or kind == T.mimicry or kind == T.types_taken:
        third = b[0].no_type + 0
        if cause >= 32:
            third = cause // 32 - 1
        change_types(v, i, s, k, value, cause % 32, third)
    elif kind == T.types_copied:
        meet(v, i, t, n)
        copy_types(v, i, s, k, t, n)
    elif kind == T.hazed:
        end_effect(v, i, s, k, v[0].r_hazed[what - CB])
    elif kind == T.bides:
        start_effect(v, i, s, k, v[0].bide)
    elif kind == T.mimicry_end:
        end_effect(v, i, s, k, v[0].typechange)
    elif kind == T.type_added or kind == T.type_added_shown:
        start_effect(v, i, s, k, v[0].typeadd)
        v[0].added_type[s, k, i] = v[0].r_type_id[value]
    elif kind == T.tera:
        v[0].tera_type[s, k, i] = v[0].r_type_id[value]
        v[0].terastallized[s, k, i] = 1
        v[0].added_type[s, k, i] = 0
    elif kind == T.charged:
        start_effect(v, i, s, k, v[0].charge)
    elif kind == T.fallen:
        start_effect(v, i, s, k, v[0].r_fallen[value])
    elif kind == T.fallen_end:
        end_effect(v, i, s, k, v[0].r_fallen[value])
    elif kind == T.paradox:
        start_effect(v, i, s, k, v[0].r_boosted[int(what == A.quarkdrive), value])
    elif kind == T.paradox_end or kind == T.paradox_silent:
        end_effect(v, i, s, k, wp.where(what == A.quarkdrive, v[0].quarkdrive, v[0].protosynthesis))
    elif kind == T.quick_guarded:
        start_effect(v, i, s, k, v[0].quickguard)
    elif kind == T.pulse:
        start_effect(v, i, s, k, v[0].pulse)
    elif kind == T.haunted:
        start_effect(v, i, s, k, v[0].poltergeist)
    elif kind == T.instructed:
        start_effect(v, i, s, k, v[0].instruct)
    elif kind == T.sky_drop_end or kind == T.sky_drop_ends:
        end_effect(v, i, s, k, v[0].skydrop)
    elif kind == T.octolock_end:
        end_effect(v, i, s, k, v[0].octolock)
    elif kind == T.mummified:
        if what == A.mummy:
            meet(v, i, t, n)
            v[0].extra_ability[t, n, i] = what
        else:
            start_effect(v, i, s, k, v[0].r_named[what])
    elif kind == T.future or kind == T.active_move or kind == T.consumed or kind == T.broken or kind == T.boosted or kind == T.warned \
            or kind == T.mimic:
        if what == MOVE_EFFECT + M.mimic or kind == T.mimic:
            deep = level_of(v, i, s, k)
            if s == v[0].me:  # the last request may still offer the move that goes: a Mimic that copied another one, at the end of a battle
                for n in range(MOVES):
                    if v[0].available[n, i] == MIMIC + 8 * deep + k:
                        v[0].mimic[s, k, 2, i] = v[0].mimic[s, k, deep, i]
                        v[0].mimic_pp[s, k, 2, i] = v[0].mimic_pp[s, k, deep, i]
                        v[0].available[n, i] = MIMIC + 16 + k
            v[0].mimic[s, k, deep, i] = value + 1
            v[0].mimic_pp[s, k, deep, i] = most_pp(v, value)
            v[0].mimic_used[s, k, deep, i] = 0
            if kind == T.mimic:
                start_effect(v, i, s, k, v[0].mimicry)
        else:
            start_effect(v, i, s, k, v[0].r_named[what])
    elif kind == T.active:
        return read_active(v, i, s, k, what, other)
    elif kind == T.future_end:
        end_effect(v, i, s, k, v[0].r_named[what])
    elif kind == T.trap_end:
        end_effect(v, i, s, k, v[0].r_named[MOVE_EFFECT + value])
    elif kind == T.attract_end:
        end_effect(v, i, s, k, v[0].attract)
    elif kind == T.slow_start:
        start_effect(v, i, s, k, v[0].slowstart)
    elif kind == T.slow_end or kind == T.slow_silent:
        end_effect(v, i, s, k, v[0].slowstart)
    elif kind == T.bide_end:
        end_effect(v, i, s, k, v[0].bide)
    elif kind == T.seed_end:
        end_effect(v, i, s, k, v[0].leechseed)
    elif kind == T.immune:
        if cause > 0 and cause < ITEM_BASE:
            set_ability_of(v, i, s, k, cause)
    elif kind == T.cant or kind == T.cant_call or kind == T.damp:
        v[0].dancing[s, k, i] = 0
        if v[0].status[s, k, i] == SLP:
            v[0].counter[s, k, i] = v[0].counter[s, k, i] + 1
    elif kind == T.prepare or kind == T.prepare_early or kind == T.prepare_at:
        if kind == T.prepare_at:
            meet(v, i, t, n)
            start_effect(v, i, t, n, v[0].skydrop)
        v[0].preparing[s, k, i] = 1
    elif kind == T.leppa and v[0].gen < 3:  # a Mystery Berry
        start_effect(v, i, s, k, v[0].r_named[I.mysteryberry])
    elif kind == T.leppa:
        ref = find(v, i, s, k, wp.where(other >= 0, v[0].typed + other, value))
        if ref < 0:
            return False
        set_pp_of(v, i, s, ref, wp.min(pp_of(v, i, s, ref) + 10, full_pp(v, i, s, ref)))
    elif kind == T.spite:
        start_effect(v, i, s, k, v[0].r_named[what])
    elif kind == T.protected:
        start_effect(v, i, s, k, v[0].protect)
    elif kind == T.sub_hit or kind == T.sub_block:
        start_effect(v, i, s, k, v[0].substitute)
    elif kind == T.beat_up:
        start_effect(v, i, s, k, v[0].beatup)
    elif kind == T.magnitude:
        start_effect(v, i, s, k, v[0].magnitude)
    elif kind == T.skill_swap:
        meet(v, i, t, n)
        own = ability_of(v, i, s, k)
        theirs = ability_of(v, i, t, n)
        if b[0].gen > 4:
            swapped(v, i, s, k, what, value)
            swapped(v, i, t, n, value, what)
        elif own != 0 and theirs != 0:
            v[0].extra_ability[s, k, i] = theirs
            v[0].extra_ability[t, n, i] = own
    elif kind == T.used or kind == T.eaten or kind == T.weakened or kind == T.lost or kind == T.lost_silent or kind == T.stolen \
            or kind == T.gem or kind == T.carded:
        v[0].item[s, k, i] = 0
    elif kind == T.got:
        return read_item(v, i, s, k, what, other, cause)
    elif kind == T.frisk:
        t = 1 - s
        n = v[0].active[t, i] + 0
        if v[0].active[s, i] == k and n >= 0:
            v[0].item[t, n, i] = what
        set_ability_of(v, i, s, k, A.frisk)
    elif kind == T.frisked:
        meet(v, i, t, n)
        if v[0].active[t, i] == n and v[0].active[1 - t, i] >= 0:
            v[0].item[1 - t, v[0].active[1 - t, i], i] = what
        set_ability_of(v, i, t, n, A.frisk)
    elif kind == T.transform:
        if cause == A.imposter:
            add_move(v, i, s, k, M.transform)
            set_ability_of(v, i, s, k, A.imposter)
        meet(v, i, t, n)
        transform(v, i, s, k, t, n)
    elif kind == T.primal:
        take_shape(v, i, s, k, v[0].r_primal[v[0].look[s, k, i]])
    elif kind == T.mega:
        v[0].extra_ability[s, k, i] = 0
        into = v[0].r_mega[v[0].look[s, k, i]]
        if into >= 0:
            take_shape(v, i, s, k, into)
    elif kind == T.forme or kind == T.forme_ability or kind == T.forme_msg or kind == T.forme_by or kind == T.forme_silent:
        take_shape(v, i, s, k, value)
    elif kind == T.details or kind == T.details_silent:
        take_shape(v, i, s, k, v[0].r_named_as[value])
    return True


@wp.func(inline=False)
def read(v: Views, b: Batch, i: int):
    """Follow the messages of the last step"""
    reading = bool(True)
    for m in range(b[0].log_length[i]):
        kind = b[0].log[0, m, i]
        if v[0].r_ignored[kind] != 0:
            continue
        ref = b[0].log[1, m, i]
        who = named(v, i, ref)
        what = b[0].log[2, m, i]
        other = b[0].log[3, m, i] + 0
        if kind != T.spite and kind != T.leppa and kind != T.start_disable:  # which have a number there
            other = named(v, i, other)
        value = b[0].log[4, m, i]
        hp = b[0].log[5, m, i]
        ill = b[0].log[6, m, i]
        cause = b[0].log[7, m, i]
        most = b[0].log[8, m, i]
        s = wp.max(who, 0) >> 4
        k = wp.max(who, 0) & 7
        fine = bool(True)
        # What the adapter does comes first, for the whole update
        if kind == T.upkeep or kind == T.turn:
            for call in range(4):
                v[0].called[0, call, i] = 0
                v[0].called[1, call, i] = 0
            if kind == T.upkeep:
                continue
        elif kind == T.switch or kind == T.drag or kind == T.faint:
            fine = stop_sports(v, i, s, reading)
        elif kind == T.start and v[0].r_begin[what - CB, 0] == SPORT:
            sport = v[0].r_begin[what - CB, 1]
            if v[0].sport[sport, 0, i] + v[0].sport[sport, 1, i] == 0 and reading:
                v[0].field[wp.where(sport == 0, MUD, WATER), i] = 1
            v[0].sport[sport, s, i] = 1
            continue
        elif kind == T.move and cause >= MOVE_EFFECT and v[0].adapter != 0:
            if called_again(v, i, s, what - MOVE_EFFECT, cause - MOVE_EFFECT):
                continue
        if not reading or not fine:
            reading = False
            continue
        if kind == T.z_move:  # under a name that poke-env does not know
            fine = read_move(v, i, s, k, M.breakneckblitz, other, hp, cause)
        elif kind == T.move:
            fine = read_move(v, i, s, k, what - MOVE_EFFECT, other, hp, cause)
        elif kind == T.switch or kind == T.drag:
            read_switch(v, b, i, ref, value, what, hp, most, ill)
        elif kind == T.replace:
            fine = end_illusion(v, b, i, ref, value)
        elif kind == T.gas_end:
            v[0].field[GAS, i] = 0
        elif kind == T.faint:
            meet(v, i, s, k)
            faint(v, i, s, k)
        elif kind == T.turn:
            end_turn(v, i, value)
        elif kind == T.weather or kind == T.weather_goes_on:
            v[0].weather[i] = v[0].r_weather_id[what - CB]
        elif kind == T.weather_end:
            v[0].weather[i] = 0
        elif kind == T.clear_all or kind == T.clear_all_silent:
            for side in range(2):
                if v[0].active[side, i] >= 0:
                    clear_boosts(v, i, side, v[0].active[side, i])
        elif kind == T.cureteam:
            for n in range(TEAM):
                if v[0].status[s, n, i] != FAINTED:
                    v[0].status[s, n, i] = 0
        elif kind == T.start:
            fine = condition_starts(v, i, s, k, what, value)
        elif kind == T.end or kind == T.torment_silent:
            fine = condition_ends(v, i, s, k, what, value)
        elif kind == T.swap_sides:
            for side in range(N_SIDES):
                first = v[0].side[0, side, i] + 0
                v[0].side[0, side, i] = v[0].side[1, side, i] + 0
                v[0].side[1, side, i] = first
        elif kind == T.side_cleared or kind == T.side_tidied or kind == T.side_blown:
            fine = side_ends(v, i, s, v[0].r_begin[what - CB, 1])
        elif kind == T.spikes_absorbed:
            fine = side_ends(v, i, s, v[0].r_begin[V.toxicspikes - CB, 1])
        else:
            fine = read_other(v, b, i, kind, s, k, what, other, value, hp, most, ill, cause)
        if not fine:
            reading = False
            v[0].lost[i] = v[0].lost[i] + 1


# The request


@wp.func(inline=False)
def offer(v: Views, i: int, k: int, row: int) -> int:
    """The ref of a move that the request offers"""
    me = v[0].me
    ref = find(v, i, me, k, row)
    if ref >= 0:
        return ref
    if row == M.hiddenpower:  # known with its type, from a Transform
        for place in range(KNOWN):
            ref = shown(v, i, me, k, place)
            if ref < 0:
                break
            if key_of(v, code_of(v, i, me, ref)) == M.hiddenpower:
                return ref
    return OTHER + row


@wp.func(inline=False)
def request(v: Views, b: Batch, i: int):
    """``parse_request``: the player's own team, exactly, and what it may do"""
    OTHER; FAINTED  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    me = v[0].me
    now = active(b, i, me)
    if v[0].active[me, i] != now:  # an Illusion, or a switch that was lost with the rest of its update
        old = v[0].active[me, i] + 0
        if old >= 0:
            was_illusioned(v, b, i, old)
        v[0].active[me, i] = now
    for k in range(b[0].size[me, i]):
        meet(v, i, me, k)
        read_hp(v, i, me, k, b[0].hp[me, k, i], b[0].max_hp[me, k, i], b[0].status[me, k, i])
        v[0].asked_status[k, i] = b[0].status[me, k, i]
        if b[0].hp[me, k, i] != 0:
            v[0].own_hp[k, i] = b[0].max_hp[me, k, i]
        read_details(v, i, me, k, b[0].species[me, k, i], b[0].level[me, k, i], b[0].gender[me, k, i], 0)
        read_kit(v, b, i, k)
        ability = b[0].base_ability[me, k, i] + 0
        if b[0].gen > 6:
            v[0].extra_ability[me, k, i] = 0
            if k == now and b[0].in_play[me, i] != 0 and b[0].ability[me, i] != ability:
                v[0].extra_ability[me, k, i] = b[0].ability[me, i]
        species = b[0].species[me, k, i]
        if k == now:
            species = b[0].own_forme[me, i]
        for stat in range(5):
            v[0].stat[k, stat, i] = spread_stat(b, i, me, k, species, stat)
        for slot in range(MOVES):
            v[0].asked[k, slot, i] = -1
            row = b[0].moves[me, k, slot, i]
            kind = b[0].hidden_type[me, k, i]
            if k == now:
                row = b[0].slot_move[me, slot, i]
                kind = b[0].hidden_type_now[me, i]
            if row < 0:
                continue
            v[0].asked[k, slot, i] = typed_code(v, row, kind)
            learn(v, i, me, k, v[0].asked[k, slot, i] + 0)
    asked = b[0].request[me, i]
    v[0].wait[i] = int(asked == WAIT)
    v[0].force_switch[i] = int(asked == SWITCH)
    v[0].trapped[i] = 0
    v[0].way[i] = 0
    v[0].max_moves[i] = int(has_effect(v, i, me, now, v[0].dynamax))
    for slot in range(MOVES):
        v[0].available[slot, i] = -1
    if asked == MOVE:
        locked = only_move(b, i, me)
        if b[0].gen == 1:  # the player does not always know of a trapping move or Bide, and is asked to "Fight" with a Pokemon that cannot move
            if locked_move(b, i, me) == -1 and b[0].maybe_locked[me, i] != 0:
                locked = -1
            if locked == -1 and must_fight(b, i, me):
                locked = -3
        count = int(0)
        if locked == -3:
            v[0].available[0, i] = OTHER + v[0].fight
        elif locked == -2:
            v[0].available[0, i] = OTHER + v[0].recharge
        elif locked >= 0:
            v[0].available[0, i] = offer(v, i, now, locked)
        else:
            for slot in range(MOVES):
                row = b[0].slot_move[me, slot, i]
                # A move that only the foe's Imprison disables looks usable
                if row >= 0 and b[0].slot_pp[me, slot, i] > 0 and b[0].slot_disabled[me, slot, i] != 1 \
                        and ((v[0].told_disabled[i] >> slot) & 1) == 0:
                    v[0].available[count, i] = offer(v, i, now, row)
                    count += 1
            if count == 0:
                v[0].available[0, i] = OTHER + M.struggle
            if count > 0 or v[0].told_disabled[i] != 0:
                v[0].way[i] = way_on_offer(b, i, me)
        if locked_move(b, i, me) != -1 or ((b[0].trapped[me, i] == 1 or v[0].told_trapped[i] != 0) and bench_left(b, i, me) > 0):
            v[0].trapped[i] = 1
    bench = int(0)
    reviving = asked == SWITCH and has(b, i, me, V.revivalblessing)
    if v[0].trapped[i] == 0:
        for k in range(b[0].size[me, i]):
            if (v[0].status[me, k, i] == FAINTED) == reviving and (reviving or k != now):
                bench += 1 << k
    v[0].switches[i] = bench


@wp.func(inline=False)
def preview(v: Views, b: Batch, i: int):
    """The request of Team Preview: the player's own team as its sheet says, with the first Pokemon active until the lead enters"""
    me = v[0].me
    for k in range(b[0].size[me, i]):
        meet(v, i, me, k)
        read_hp(v, i, me, k, b[0].max_hp[me, k, i], b[0].max_hp[me, k, i], 0)
        read_details(v, i, me, k, b[0].start_species[me, k, i], b[0].level[me, k, i], b[0].gender[me, k, i], 0)
        tell_kit(v, i, k, b[0].start_item[me, k, i], b[0].start_ability[me, k, i])
        for slot in range(MOVES):
            row = b[0].start_moves[me, k, slot, i]
            if row >= 0:
                learn(v, i, me, k, typed_code(v, row, b[0].hidden_type[me, k, i]))
    v[0].active[me, i] = 0


@wp.func(inline=False)
def begin(v: Views, b: Batch, i: int):
    """A new battle"""
    v[0].turn[i] = 0
    v[0].weather[i] = 0
    v[0].lost[i] = 0
    v[0].problem[i] = 0
    v[0].wait[i] = 0  # nothing is asked yet, and never will be if the battle ends as it starts
    v[0].force_switch[i] = 0
    v[0].trapped[i] = 0
    v[0].way[i] = 0
    v[0].max_moves[i] = 0
    v[0].switches[i] = 0
    for slot in range(MOVES):
        v[0].available[slot, i] = -1
    for k in range(N_FIELDS):
        v[0].field[k, i] = 0
    for s in range(2):
        v[0].active[s, i] = -1
        v[0].seen[s, i] = 0
        for k in range(2):
            v[0].sport[k, s, i] = 0
        for k in range(4):
            v[0].called[s, k, i] = 0
        for k in range(N_SIDES):
            v[0].side[s, k, i] = 0
        v[0].copied[s, i] = 0
        for k in range(TEAM):
            v[0].own_hp[k, i] = 0
            for slot in range(MOVES):
                v[0].asked[k, slot, i] = -1
        for k in range(TEAM + 2):
            v[0].moves_known[s, k, i] = 0
        for k in range(TEAM):
            plain = v[0].r_base_species[wp.max(b[0].start_species[s, k, i], 0)]
            v[0].order[s, k, i] = -1
            v[0].known[s, k, i] = 0
            v[0].detail[s, k, i] = 0
            v[0].detail_tera[s, k, i] = 0
            v[0].level[s, k, i] = 100
            v[0].look[s, k, i] = plain
            v[0].tera_type[s, k, i] = 0
            v[0].terastallized[s, k, i] = 0
            v[0].dancing[s, k, i] = 0
            v[0].forme_ability[s, k, i] = 0
            take_shape(v, i, s, k, plain)
            v[0].hp[s, k, i] = 0
            v[0].full_hp[s, k, i] = 0
            v[0].status[s, k, i] = 0
            v[0].counter[s, k, i] = 0
            v[0].item[s, k, i] = UNKNOWN
            v[0].ability[s, k, i] = 0
            switch_out(v, i, s, k)


@wp.func(inline=False)
def carried_pp(v: Views, b: Batch, i: int):
    """The PP that the player's own team starts with, which no message tells: a hard League hands them to poke-env"""
    me = v[0].me
    for k in range(b[0].size[me, i]):
        for slot in range(MOVES):
            pp = b[0].start_pp[me, k, slot, i]
            if pp >= 0:
                there = bool(False)
                for n in range(v[0].moves_known[me, k, i]):
                    if v[0].key[me, k, n, i] == b[0].start_moves[me, k, slot, i]:
                        v[0].pp[me, k, n, i] = pp
                        there = True
                if not there:  # Imposter copied the foe before the first request
                    row = b[0].start_moves[me, k, slot, i]
                    append_move(v, i, me, k, row, typed_code(v, row, b[0].hidden_type[me, k, i]), pp)


@wp.kernel
def _follow(v: Views, b: Batch, fresh: wp.array(dtype=bool), started: bool):
    """Take in what the last step, or a new battle's start, told the player"""
    i = wp.tid()
    if started and not fresh[i]:
        return
    if fresh[i]:
        begin(v, b, i)
        if b[0].preview != 0:
            preview(v, b, i)
    if b[0].log_length[i] > 0:
        v[0].told_trapped[i] = 0
        v[0].told_disabled[i] = 0
        read(v, b, i)
        if b[0].ended[i] == 0:
            request(v, b, i)
    if fresh[i] and b[0].ended[i] == 0:
        carried_pp(v, b, i)


# The observation


@wp.func
def share(value: int, whole: int) -> wp.float32:
    """``_normalized``"""
    return wp.float32(wp.clamp(wp.float64(value) / wp.float64(whole), wp.float64(-1.0), wp.float64(1.0)))


@wp.func
def put(out: wp.array2d(dtype=wp.float32), i: int, at: int, value: wp.float32):
    if at >= 0:
        out[i, at] = value


@wp.func
def put(out: wp.array2d(dtype=wp.int64), i: int, at: int, value: int):  # noqa: F811
    if at >= 0:
        out[i, at] = wp.int64(value)


@wp.func
def put(out: wp.array2d(dtype=wp.int8), i: int, at: int, value: int):  # noqa: F811
    if at >= 0:
        out[i, at] = wp.int8(value)


@wp.func
def after(at: int, steps: int) -> int:
    """A place further on, unless the feature is left out"""
    return wp.where(at >= 0, at + steps, -1)


@wp.func(inline=False)
def encode_mon(v: Views, b: Batch, i: int, s: int, k: int, place: int, categorical: wp.array2d(dtype=wp.int64),
               continuous: wp.array2d(dtype=wp.float32), binary: wp.array2d(dtype=wp.int8)):
    own = s == v[0].me
    side = wp.where(own, 0, 1)
    at = MonPlaces()
    for f in range(N_MON):
        at[f] = after(v[0].r_mon_at[side, f], place * v[0].r_step[f])
    met = v[0].detail[s, k, i] != 0
    put(binary, i, at[P.present], 1)
    put(binary, i, at[P.revealed], int(own or met))
    put(continuous, i, at[P.level], share(v[0].level[s, k, i], 100))
    put(binary, i, at[P.shiny], int(met and b[0].shiny[s, k, i] != 0))
    put(categorical, i, at[P.species], v[0].r_species_id[v[0].look[s, k, i]])
    put(categorical, i, at[P.type_0], type_id_of(v, i, s, k, 0))
    put(categorical, i, at[P.type_1], type_id_of(v, i, s, k, 1))
    put(categorical, i, at[P.gender], wp.where(met, v[0].r_gender_id[b[0].gender[s, k, i]], 0))
    if own:
        put(continuous, i, at[P.stat], share(v[0].own_hp[k, i], 1000))
        for stat in range(5):
            put(continuous, i, after(at[P.stat], 1 + stat), share(v[0].stat[k, stat, i], 1000))
    elif not met:
        return
    put(binary, i, at[P.active], int(v[0].active[s, i] == k))
    put(binary, i, at[P.fainted], int(v[0].status[s, k, i] == FAINTED))
    put(continuous, i, at[P.hp], share(v[0].hp[s, k, i], wp.max(v[0].full_hp[s, k, i], 1)))
    put(categorical, i, at[P.status], v[0].r_status_id[v[0].status[s, k, i]])
    put(continuous, i, at[P.status_counter], share(v[0].counter[s, k, i], 16))
    put(categorical, i, at[P.item], v[0].r_item_id[wp.max(v[0].item[s, k, i], 0)])
    put(categorical, i, at[P.ability], v[0].r_ability_id[ability_of(v, i, s, k)])
    last = last_move(v, i, s, k)
    if last >= 0:
        put(categorical, i, at[P.last_move], v[0].r_moves[last, 0])
    for n in range(v[0].move_slots):
        ref = shown(v, i, s, k, n)
        if ref < 0:
            break
        code = code_of(v, i, s, ref)
        put(categorical, i, after(at[P.move], n), v[0].r_moves[code, 0])
        put(continuous, i, after(at[P.pp], n), share(pp_of(v, i, s, ref), wp.max(full_pp(v, i, s, ref), 1)))
    put(binary, i, at[P.first_turn], int(v[0].active_turns[s, k, i] == 1))
    put(binary, i, at[P.must_recharge], v[0].recharging[s, k, i])
    put(binary, i, at[P.preparing], v[0].preparing[s, k, i])
    places = Seven(1, 2, 4, 5, 6, 0, 3)  # poke-env's order is alphabetical
    for stat in range(7):
        put(continuous, i, after(at[P.boost], places[stat]), share(v[0].boosts[s, k, stat, i], 6))
    bits = v[0].effects[s, k, i]
    count = int(0)
    for word in range(WORDS):
        left = int(bits[word])
        for bit in range(32):
            if ((left >> bit) & 1) != 0 and count < v[0].max_effects:
                put(categorical, i, after(at[P.effect], count), v[0].r_effect_id[32 * word + bit])
                count += 1


@wp.kernel
def _encode(v: Views, b: Batch, categorical: wp.array2d(dtype=wp.int64), continuous: wp.array2d(dtype=wp.float32), binary: wp.array2d(dtype=wp.int8),
            mask: wp.array2d(dtype=wp.int8)):
    i = wp.tid()
    me = v[0].me
    for f in range(categorical.shape[1]):
        categorical[i, f] = wp.int64(0)
    for f in range(continuous.shape[1]):
        continuous[i, f] = 0.0
    for f in range(binary.shape[1]):
        binary[i, f] = wp.int8(0)
    put(continuous, i, v[0].r_battle_at[B.turn], share(v[0].turn[i], 100))
    put(binary, i, v[0].r_battle_at[B.force_switch], v[0].force_switch[i])
    put(binary, i, v[0].r_battle_at[B.trapped], v[0].trapped[i])
    put(binary, i, v[0].r_battle_at[B.wait], v[0].wait[i])
    if v[0].way[i] != 0:  # Mega Evolution, Z-Move, Dynamax and Terastallization
        put(binary, i, after(v[0].r_battle_at[B.way], v[0].way[i] - 1), 1)
    put(categorical, i, v[0].r_battle_at[B.weather], v[0].weather[i])
    count = int(0)
    for k in range(N_FIELDS):
        if v[0].field[k, i] != 0 and count < v[0].max_fields:
            put(categorical, i, after(v[0].r_battle_at[B.field], count), v[0].r_field_id[k])
            count += 1
    for s in range(2):
        foe = wp.where(s == me, 0, 2)
        count = int(0)
        for k in range(N_SIDES):
            if v[0].side[s, k, i] != 0 and count < v[0].max_sides:
                put(categorical, i, after(v[0].r_battle_at[B.own_side + foe], count), v[0].r_side_id[k])
                put(continuous, i, after(v[0].r_battle_at[B.own_value + foe], count),
                    share(wp.where(v[0].r_most[k] == 0, 1, v[0].side[s, k, i]), wp.max(v[0].r_most[k], 1)))
                count += 1
        for place in range(wp.min(v[0].seen[s, i], v[0].team_size)):
            encode_mon(v, b, i, s, v[0].order[s, place, i], place, categorical, continuous, binary)
    for f in range(v[0].actions):
        mask[i, f] = wp.int8(0)
    offered = wp.vec4i(-1, -1, -1, -1)
    choices = int(0)
    for n in range(MOVES):
        ref = v[0].available[n, i]
        if ref < 0:
            break
        code = code_of(v, i, me, ref)
        offered[n] = code
        big = 3 * int(as_max(v, i, n))
        choices += 1
        if n < v[0].move_slots:
            put(categorical, i, after(v[0].r_battle_at[B.move], n * v[0].category_step), v[0].r_moves[code, 0])
            put(categorical, i, after(v[0].r_battle_at[B.category], n * v[0].category_step), v[0].r_moves[code, 6])
            put(categorical, i, after(v[0].r_battle_at[B.type], n * v[0].category_step), v[0].r_moves[code, 7])
            put(continuous, i, after(v[0].r_battle_at[B.power], n * v[0].move_step), v[0].r_move_values[code, big])
            put(continuous, i, after(v[0].r_battle_at[B.accuracy], n * v[0].move_step), v[0].r_move_values[code, big + 1])
            put(continuous, i, after(v[0].r_battle_at[B.priority], n * v[0].move_step), v[0].r_move_values[code, 2])
            put(continuous, i, after(v[0].r_battle_at[B.pp], n * v[0].move_step), share(pp_of(v, i, me, ref), wp.max(full_pp(v, i, me, ref), 1)))
    # ``get_action_mask``
    if v[0].wait[i] != 0:
        mask[i, 0] = wp.int8(1)
        return
    any = int(0)
    if v[0].trapped[i] == 0:
        for place in range(TEAM):
            k = v[0].order[me, place, i]
            if k >= 0 and ((v[0].switches[i] >> k) & 1) != 0:
                mask[i, place] = wp.int8(1)
                any = 1
    usable = int(0)
    for n in range(MOVES):
        ref = shown(v, i, me, v[0].active[me, i] + 0, n)
        if ref < 0:
            break
        code = code_of(v, i, me, ref)
        for j in range(choices):
            if offered[j] == code:
                mask[i, TEAM + n] = wp.int8(1)
                usable = 1
    special = choices == 1 and v[0].available[0, i] >= OTHER and (offered[0] == M.struggle or offered[0] == v[0].recharge or offered[0] == v[0].fight)
    only = usable == 0 and choices == 1
    if only and not special:
        mask[i, TEAM] = wp.int8(1)
    if v[0].way[i] == Z_WAY:
        for n in range(MOVES):
            ref = shown(v, i, me, v[0].active[me, i] + 0, n)
            if ref >= 0 and usable != 0:
                if fits_crystal(v, i, code_of(v, i, me, ref)):
                    mask[i, TEAM + MOVES * Z_WAY + n] = mask[i, TEAM + n]
    elif v[0].way[i] != 0:
        for n in range(MOVES):
            mask[i, TEAM + MOVES * v[0].way[i] + n] = mask[i, TEAM + n]
    if only and special:
        mask[i, TEAM] = wp.int8(1)
    if any + usable == 0 and not only:
        mask[i, 0] = wp.int8(1)


class Observer:
    """The observations of one side of an engine's battles, laid out by the package's ``HumanVisibleBattleEncoder``."""

    def __init__(self, engine, encoder, side: int = 0):
        self.engine, self.encoder, self.side = engine, encoder, side
        v, device, lanes = View(), engine.device, engine.lanes
        for name, value in self._rules(engine.tables, encoder).items():
            if isinstance(value, int):
                setattr(v, name, value)
            else:
                setattr(v, f"r_{name}", wp.array(np.ascontiguousarray(value), dtype=wp.float32 if name == "move_values" else int, device=device))
        for name, shape in _STATE.items():
            shape = tuple(KNOWN // 2 if size == KNOWN and engine.tables.gen > 3 else size for size in shape)
            setattr(v, name, wp.zeros((*shape, lanes), dtype=int, device=device))
        v.effects = wp.zeros((2, TEAM, lanes), dtype=Bits, device=device)
        self.view, self._views = v, wp.array([v], dtype=View, device=device)
        counts = {name: len(names) for name, names in encoder._feature_names.items()}
        self.categorical = wp.zeros((lanes, counts["categorical"]), dtype=wp.int64, device=device)
        self.continuous = wp.zeros((lanes, counts["continuous"]), dtype=wp.float32, device=device)
        self.binary = wp.zeros((lanes, counts["binary"]), dtype=wp.int8, device=device)
        self.action_mask = wp.zeros((lanes, v.actions), dtype=wp.int8, device=device)
        self.follow(np.ones(lanes, dtype=bool))

    def follow(self, fresh=None):
        """Read what the engine's last step told the player, or with ``fresh`` only the start of those battles"""
        started = fresh is not None
        fresh = np.zeros(self.engine.lanes, dtype=bool) if fresh is None else fresh
        fresh = fresh if isinstance(fresh, wp.array) else wp.array(fresh, dtype=bool, device=self.engine.device)
        wp.launch(_follow, dim=self.engine.lanes, inputs=[self._views, self.engine._batch, fresh, started], device=self.engine.device)

    def encode(self) -> dict[str, wp.array]:
        out = [self.categorical, self.continuous, self.binary, self.action_mask]
        wp.launch(_encode, dim=self.engine.lanes, inputs=[self._views, self.engine._batch, *out], device=self.engine.device)
        return dict(zip(("categorical", "continuous", "binary", "action_mask"), out))

    def _rules(self, t: Tables, encoder) -> dict:
        """poke-env's data by the engine's ids"""
        dex, config, types = GenData.from_gen(t.gen), encoder.config, list(t.type_id)
        ids = lambda names, table: [table.get(name, 0) for name in names]  # noqa: E731
        enum = lambda value, table: table.get(value.name.lower(), 0)  # noqa: E731
        type_id = [enum(PokemonType.from_name(name), encoder.type_ids) for name in types]
        type_id += [0, encoder.type_ids["three_question_marks"]]

        # Effects: one bit for each that a message can name, in the order of their ids
        effect_names = [t.effect_name(effect)[1] if 0 < effect < CB + len(CONDITIONS) else "" for effect in range(MOVE_EFFECT)]
        effect_names += [t.effect_name(MOVE_EFFECT + row)[1] for row in MOVE_IDS.values()]
        logger, texts = logging.getLogger("poke-env"), lambda texts: {name: text.split("|") for name, text in texts.items()}
        starts, ends = (texts({name: text for name, text in lines.items() if name in t.conditions or name == "autotomize"}) for lines in
                        ((STARTS | STARTS_1, ENDS | ENDS_1) if t.gen == 1 else (STARTS, ENDS)))
        fixed = dict(minimize="MINIMIZE", charge="Charge", yawn="yawn", nightmare="Nightmare", disable="Disable", uproar="Uproar",
        typechange="typechange", slowstart="Slow Start", bide="move: Bide", leechseed="Leech Seed", attract="move: Attract", protect="Protect",
                     substitute="Substitute", magnitude="move: Magnitude", beatup="move: Beat Up", skillswap="Skill Swap", **{f"perish{n}": f"perish{n}" for n in range(4)},
                     **{f"stockpile{n}": f"stockpile{n}" for n in range(1, 4)}, typeadd="typeadd", glaiverush="Glaive Rush",
                     protosynthesis="Protosynthesis", quarkdrive="Quark Drive", quickguard="Quick Guard", pulse="Orichalcum Pulse",
                     poltergeist="move: Poltergeist", dynamax="Dynamax", instruct="Instruct", skydrop="Sky Drop", octolock="Octolock",
                     mimicry="Mimic",
                     **{f"fallen{n}": f"fallen{n or 'undefined'}" for n in range(6)},
                     **{ability + stat: ability + stat for ability in ("protosynthesis", "quarkdrive") for stat in BOOSTS[:5]})
        was, logger.disabled = logger.disabled, True  # it reports every name it does not know
        try:
            effects = {name: Effect.from_showdown_message(name) for name in {
                *effect_names, *fixed.values(), *HAZED.values(), *(part[3].split("{")[0] for part in (*starts.values(), *ends.values()) if len(part) > 3)}}
        finally:
            logger.disabled = was
        members = sorted(set(effects.values()), key=lambda effect: enum(effect, encoder.effect_ids))
        if len(members) > 32 * WORDS:
            raise ValueError(f"{len(members)} effects do not fit in {32 * WORDS} bits")
        bit = {name: members.index(effect) for name, effect in effects.items()}

        def does(name: str, parts: list[str] | None) -> tuple[int, int]:
            if parts is None:
                return NOTHING, 0
            if name in SIDE_CONDITIONS and parts[1].startswith("-side"):
                return SIDE, SIDE_CONDITIONS.index(name)
            if name in SPORTS and t.gen == 4:  # in Gen 5 they are effects of a Pokemon
                return SPORT, SPORTS.index(name)
            if name in FIELD_CONDITIONS + TERRAINS:  # Ion Deluge and Fairy Lock are only told as they start
                return (NOTHING, 0) if parts[1] == "-fieldactivate" else (FIELD, FIELDS.index(name.removesuffix("field")))
            if parts[1] in ("-endability", "-mustrecharge"):
                return (ABILITY_OFF, 0) if parts[1] == "-endability" else (RECHARGE, 0)
            if "{move}" in parts[3]:
                return BY_MOVE, 0
            return (BY_VALUE, 0) if "{value}" in parts[3] else (EFFECT, bit[parts[3].split("{")[0]])

        # Moves: the rows, a Hidden Power of each type, the turn of recharging, and "Fight" of Gen 1
        names = [*MOVE_IDS, *(f"hiddenpower{name.lower()}" for name in types), "recharge", "fight"]
        pressed_targets = {"all", "allAdjacent", "allAdjacentFoes", "any", "normal", "randomNormal", "scripted"}
        moves, values = np.zeros((len(names), 8), np.int32), np.zeros((len(names), 5), np.float32)
        for code, name in enumerate(names):
            if name not in ("recharge", "fight") and name not in dex.moves:  # Hidden Power is never Normal
                continue
            move, entry = Move(name, gen=t.gen), Move(name, gen=t.gen).entry
            target = entry.get("target", "")
            moves[code] = (encoder.move_ids.get(name, 0), move.max_pp, Move.should_be_stored(name, t.gen),
                           target in pressed_targets or "mustpressure" in entry.get("flags", ()),
                           move.base_power > 0 and move.type is PokemonType.ELECTRIC, target == "all", enum(move.category, encoder.move_category_ids),
                           enum(move.type, encoder.type_ids))
            values[code] = (encoder._normalized(move.base_power, 300.0), move.accuracy, encoder._normalized(entry.get("priority", 0), 7.0),
                            encoder._normalized(DynamaxMove(move).base_power, 300.0), 1)

        # Lines that change nothing in poke-env. The adapter of Gen 4 makes Beat Up's one of them, and acts at an upkeep.
        tags = {name: text.split("|")[1] if "|" in text else text for name, text in TEXT.items()}
        quiet = AbstractBattle.MESSAGES_TO_IGNORE | {"", "win", "tie", "message", "bigerror"}
        ignored = [tag in quiet and name != "upkeep" or name in ("immune_ohko", "immune_confusion", "immune_oblivious")
            or (name == "beat_up" and t.gen == 4)
                   for name, tag in tags.items()]

        species = {name: dex.pokedex[name] for name in t.species}
        each = lambda values: rows(SPECIES_IDS, {name: value if isinstance(value, list) else [value] for name, value in values.items()})  # noqa: E731
        first = {to_id_str(mon["name"]): SPECIES_IDS[name] for name, mon in t.species.items()}
        at = lambda name: encoder.feature_indices.get(name, (None, -1))[1]  # noqa: E731
        teams, sizes = ("own_team", "opponent_team"), config.team_size > 1
        step = [max(at(f"{team}.1.{name}") - at(f"{team}.0.{name}") if at(f"{team}.0.{name}") >= 0 else 0 for team in teams) if sizes else 0
                for name in MON.values()]
        second = lambda name: at(name.replace(".0.", ".1.")) - at(name) if config.move_slots > 1 else 0  # noqa: E731
        ends_with_turn = sum(1 << k for k, effect in enumerate(members) if effect in _ENDS_ON_TURN_EFFECTS)
        words = lambda some: np.array([(some >> 32 * word) & 0xFFFFFFFF for word in range(WORDS)], np.uint32).astype(np.int32)  # noqa: E731
        statuses = {number: name for name, number in STATUS.items()}
        return dict(
            me=self.side, typed=len(MOVE_IDS), recharge=len(names) - 2, fight=len(names) - 1, move_slots=config.move_slots, max_effects=config.max_effects,
            max_fields=config.max_fields, max_sides=config.max_side_conditions, team_size=min(config.team_size, TEAM),
            actions=SinglesEnv.get_action_space_size(t.gen),
            category_step=second(BATTLE["move"]), move_step=second(BATTLE["power"]),
            **{name: bit[text] for name, text in fixed.items() if name in _NUMBERS},
            begin=[does(name, starts.get(name)) for name in CONDITIONS], finish=[does(name, ends.get(name)) for name in CONDITIONS],
            named=[bit[name] for name in effect_names], hazed=[bit[HAZED.get(name, "")] for name in CONDITIONS], layers=[0, *(bit[f"stockpile{n}"] for n in range(1, 4))],
            perish=[bit[f"perish{n}"] for n in range(4)], effect_id=[enum(effect, encoder.effect_ids) for effect in members],
            ends_with_turn=words(ends_with_turn), moves=moves, move_values=values,
            item_id=np.array([0] * ITEM_BASE + ids(ITEM_IDS, encoder.item_ids)),
            z_crystal=[[0, 0]] * ITEM_BASE + [[enum(kind, encoder.type_ids) if kind else 0, 1 + MOVE_IDS[move] if move else 0]
                                              for kind, move in (Z_CRYSTAL.get(name, (None, None)) for name in ITEM_IDS)],
            keeps_item=np.array([0] * ITEM_BASE + ["berry" not in name and "herb" not in name for name in ITEM_IDS], np.int32),
            ability_id=[0, *ids(ABILITY_IDS, encoder.ability_ids), 0], species_id=each({name: encoder.species_ids.get(name,
            0) for name in species})[:, 0],
            species_types=each({name: [*(enum(PokemonType.from_name(kind), encoder.type_ids) for kind in mon["types"]), 0, 0][:3]
                                for name, mon in species.items()}),
            one_ability=each({name: ABILITY_IDS[to_id_str(mon["abilities"]["0"])] if len(mon["abilities"]) == 1 and t.gen > 2 else 0
                              for name, mon in species.items()})[:, 0],
            base_species=each({name: first[to_id_str(mon["baseSpecies"])] for name, mon in t.species.items()})[:, 0],
            forme_ability=each({name: ABILITY_IDS[to_id_str(mon["abilities"]["0"])] if self._keeps_ability(mon.get("forme", "")) else 0
                                for name, mon in species.items()})[:, 0],
            named_as=each({name: SPECIES_IDS[{"greninjabond": "greninja", "rockruffdusk": "rockruff"}.get(name, name)] for name in species})[:, 0],
            calyrex=each({name: "calyrex" in name for name in species})[:, 0],
            mega=each({name: SPECIES_IDS.get(name if name.endswith("mega") else name + "mega", -1) for name in species})[:, 0],
            primal=each({name: SPECIES_IDS.get(name + "primal", SPECIES_IDS[name]) for name in species})[:, 0],
            fallen=[bit["fallenundefined"], *(bit[f"fallen{n}"] for n in range(1, 6))],
            boosted=[[bit[ability + stat] for stat in BOOSTS[:5]] for ability in ("protosynthesis", "quarkdrive")],
            variants=np.array([words(sum(1 << bit[ability + stat] for stat in BOOSTS[:5])) for ability in ("protosynthesis", "quarkdrive")]),
            ignored=ignored, normal=type_id[types.index("Normal")], unnamed=type_id[-1], adapter=int(t.gen == 4), gen=t.gen, type_id=type_id,
            gender_id=[enum(gender, encoder.gender_ids) for gender in (PokemonGender.NEUTRAL, PokemonGender.MALE, PokemonGender.FEMALE)],
            status_id=[0, *(enum(Status[statuses[k].upper()], encoder.status_ids) for k in range(1, FAINTED)), enum(Status.FNT, encoder.status_ids)],
            weather_id=[enum(Weather[name.upper()], encoder.weather_ids) if name in WEATHERS else 0 for name in CONDITIONS],
            field_id=[enum(Field[name], encoder.field_ids) for name in ("ELECTRIC_TERRAIN", "GRASSY_TERRAIN", "GRAVITY", "MAGIC_ROOM",
            "MISTY_TERRAIN",
                                                                          "MUD_SPORT", "NEUTRALIZING_GAS", "PSYCHIC_TERRAIN", "TRICK_ROOM",
                                                                          "WATER_SPORT", "WONDER_ROOM")],
            side_id=[enum(self._side(name), encoder.side_condition_ids) for name in SIDE_CONDITIONS],
            most=[STACKABLE_CONDITIONS.get(self._side(name), 0) for name in SIDE_CONDITIONS],
            battle_at=[at(name) for name in BATTLE.values()], mon_at=[[at(f"{team}.0.{name}") for name in MON.values()] for team in teams], step=step)

    @staticmethod
    def _keeps_ability(forme: str) -> bool:
        """Whether poke-env takes a forme's ability from its data"""
        return forme.startswith("Mega") or forme in ("Primal", "Stellar", "Terastal") or forme.endswith("-Tera")

    @staticmethod
    def _side(name: str) -> SideCondition:
        return SideCondition.from_data(name)
