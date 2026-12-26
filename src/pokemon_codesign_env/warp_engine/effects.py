"""What moves, abilities and items do to a Pokemon: damage, healing, stat stages, statuses, volatiles, weather, items, fainting.

Effects are named by id: ``effect`` is what causes a change (0 for nothing in particular), ``source`` the side that causes it, or -1.
Functions that can fail return Showdown's result: TRUE, FALSE, NULL (fails without a message), UNDEF or an amount.
"""

import warp as wp

from .events import *  # noqa: F403
from .state import *  # noqa: F403
from .tables import EV, FALSE_SWIPE_ROW

# Showdown's action orders, which also name the action
INSTASWITCH, BEFORE_TURN, BEFORE_MOVE, REVIVE, RUN_SWITCH, SWITCH_OUT, MEGA_EVOLVE, DYNAMAX, TERASTALLIZE, CHARGE_MOVE, CUSTAP, RESIDUAL = 3, 4, 5, 6, 101, 103, 104, 105, 106, 107, 201, 300  # see also events
MEGA_WAY, Z_WAY, DYNAMAX_WAY, TERA_WAY = 1, 2, 3, 4  # how a move can be used, besides plainly: actions from MOVES + TEAM on, four for each
SMASHED = wp.vec4i(DEF, SPD, ATK, SPA)
Action = wp.types.vector(length=6, dtype=int)  # kind, priority in tenths, speed, side, slot, argument


@wp.func
def is_move(effect: int) -> bool:
    """Whether an effect has effectType Move: a move, or hitting oneself in confusion"""
    return effect >= FX.move or effect == FX.confused


@wp.func
def queued(b: Batch, i: int, k: int) -> Action:
    return Action(b[0].queue[0, k, i], b[0].queue[1, k, i], b[0].queue[2, k, i], b[0].queue[3, k, i], b[0].queue[4, k, i], b[0].queue[5, k, i])


@wp.func
def place_action(b: Batch, i: int, k: int, a: Action):
    for field in range(6):
        b[0].queue[field, k, i] = a[field]


@wp.func
def will_act(b: Batch, i: int) -> bool:
    for k in range(b[0].queue_length[i]):
        kind = b[0].queue[0, k, i]
        if kind == USE_MOVE or kind == FIRST_MOVE or kind == SWITCH_OUT or kind == INSTASWITCH:
            return True
    return False


@wp.func
def remove_action(b: Batch, i: int, place: int):
    for k in range(place + 1, b[0].queue_length[i]):
        place_action(b, i, k - 1, queued(b, i, k))
    b[0].queue_length[i] = b[0].queue_length[i] - 1


@wp.func
def cancel_actions(b: Batch, i: int, s: int, slot: int):
    """``cancelAction``"""
    kept = int(0)
    for k in range(b[0].queue_length[i]):
        a = queued(b, i, k)
        if a[3] != s or a[4] != slot or a[0] == RESIDUAL or a[0] == BEFORE_TURN:
            if kept != k:
                place_action(b, i, kept, a)
            kept += 1
    b[0].queue_length[i] = kept


@wp.func
def put_first(b: Batch, i: int, a: Action):
    for k in range(b[0].queue_length[i], 0, -1):
        place_action(b, i, k, queued(b, i, k - 1))
    place_action(b, i, 0, a)
    b[0].queue_length[i] = b[0].queue_length[i] + 1


# Weather


@wp.func
def put_volatile(b: Batch, i: int, s: int, volatile: int, turns: int):
    """``addVolatile`` of a condition that nothing refuses. Two conditions with an ``Immunity`` handler (Magnet Rise and Telekinesis) still draw."""
    condition_immune(b, i, s, volatile)
    put(b, i, s, volatile, turns)


@wp.func(inline=False)
def paradox(b: Batch, i: int, s: int, volatile: int, active_now: bool):
    """Protosynthesis and Quark Drive begin and end with the sun or the terrain, unless Booster Energy began them."""
    ATK; SPE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if not active_now:
        if has(b, i, s, volatile) and b[0].extra[s, volatile - CB, i] == 0:
            drop(b, i, s, volatile)
            say(b, i, T.paradox_end, s, what=wp.where(volatile == V.protosynthesis, A.protosynthesis, A.quarkdrive))
        return
    if not has(b, i, s, volatile):
        start_paradox(b, i, s, volatile, 0)


@wp.func
def start_paradox(b: Batch, i: int, s: int, volatile: int, booster: int):
    """``booster`` is 1 when Booster Energy starts it."""
    ability = wp.where(volatile == V.protosynthesis, A.protosynthesis, A.quarkdrive)
    put_volatile(b, i, s, volatile, 0)
    b[0].extra[s, volatile - CB, i] = booster
    say(b, i, wp.where(booster != 0, T.boosted, T.active), s, what=ability)
    best = int(ATK)
    for k in range(ATK, SPE + 1):
        if seen_stat(b, i, s, k) > seen_stat(b, i, s, best):
            best = k
    set_data(b, i, s, volatile, best)
    say(b, i, T.paradox, s, what=ability, value=best)


@wp.func(inline=False)
def mimic_terrain(b: Batch, i: int, s: int):
    """Mimicry takes the type of the terrain, or gives the Pokemon its own types back."""
    terrain = b[0].terrain[i]
    species = b[0].species[s, active(b, i, s), i]
    first = b[0].species_table[species, 1] + 0
    second = b[0].species_table[species, 2] + 0
    if terrain != 0:
        second = b[0].no_type
        first = wp.where(terrain == V.electricterrain, b[0].electric, wp.where(terrain == V.grassyterrain, b[0].grass, wp.where(
            terrain == V.mistyterrain, b[0].fairy, b[0].psychic)))
    if type_of(b, i, s, 0) == first and type_of(b, i, s, 1) == second and type_of(b, i, s, 2) == b[0].no_type:
        return
    if not set_type(b, i, s, first):
        return
    b[0].types[s, 1, i] = second
    see_types(b, i, s)
    if terrain != 0 or b[0].transformed[s, i] != 0:
        say(b, i, T.mimicry, s, value=first, cause=second)
        if terrain == 0:
            hint(b, i, HINT.mimicry, 0)
    else:
        say(b, i, T.active, s, what=A.mimicry)
        say(b, i, T.mimicry_end, s)


@wp.func
def terrain_change(b: Batch, i: int, s: int):
    """The ``TerrainChange`` event for one Pokemon"""
    ability = b[0].ability[s, i]
    if ignores_ability(b, i, s):
        return
    if ability == A.mimicry:
        mimic_terrain(b, i, s)
    elif ability == A.quarkdrive and hp(b, i, s) > 0:
        paradox(b, i, s, V.quarkdrive, b[0].terrain[i] == V.electricterrain)


@wp.func(inline=False)
def plant_seed(b: Batch, i: int, s: int):
    """Electric Seed and the like"""
    item = held(b, i, s)
    terrain = b[0].terrain[i]
    if terrain != 0 and ((item == I.electricseed and terrain == V.electricterrain) or (item == I.grassyseed and terrain == V.grassyterrain) or (
            item == I.mistyseed and terrain == V.mistyterrain) or (item == I.psychicseed and terrain == V.psychicterrain)):
        use_item(b, i, s)


@wp.func
def each_terrain_change(b: Batch, i: int):
    first = first_active(b, i)
    for k in range(2):
        s = next_active(first, k)
        if s >= 0:
            terrain_change(b, i, s)
            if not ignores_item(b, i, s):
                plant_seed(b, i, s)


# Formes


@wp.func
def seen_species(b: Batch, i: int, s: int, forme: int) -> int:
    """What the players see instead of ``forme``: Illusion hides it."""
    disguise = b[0].disguise[s, active(b, i, s), i]
    if disguise != 0:
        return b[0].species[s, disguise - 1, i]
    return forme


@wp.func
def change_forme(b: Batch, i: int, s: int, forme: int, kind: int, ability: int):
    """``formeChange`` until the Pokemon leaves the field. ``kind`` is its message, ``ability`` the one that does it, if any."""
    set_forme(b, i, s, forme)
    see_tera(b, i, s)
    shown = forme
    if ability == 0:
        shown = seen_species(b, i, s, forme)
    say(b, i, kind, s, value=shown, cause=ability)


@wp.func
def nameless(b: Batch, i: int) -> bool:
    """Whether Showdown does not know that the effects of the move in use come from a move: those of Max Moves"""
    return (mv(b, i, C.powered) & IS_MAX) != 0 and mv(b, i, C.row) != M.gmaxsnooze


@wp.func
def infiltrates(b: Batch, i: int) -> bool:
    """Whether Infiltrator helps the effects of the move in use"""
    return mv(b, i, C.infiltrates) != 0 and not nameless(b, i)


@wp.func
def main_effect(b: Batch, i: int) -> bool:
    """Whether the player is told what stops the effects of the move in use"""
    return mv(b, i, C.secondaries) == 0 and not nameless(b, i)


@wp.func
def grown(b: Batch, i: int, s: int) -> bool:
    """Whether Dynamax has doubled the HP of the active Pokemon"""
    if not has(b, i, s, V.dynamax):
        return False
    return data(b, i, s, V.dynamax) != 0


@wp.func
def base_max_hp(b: Batch, i: int, s: int) -> int:
    """``baseMaxhp``: the most HP without Dynamax"""
    if grown(b, i, s):
        return max_hp(b, i, s) // 2
    return max_hp(b, i, s)


@wp.func
def plain_hp(b: Batch, i: int, s: int, amount: int) -> int:
    """``getUndynamaxedHP``"""
    if grown(b, i, s):
        return (amount + 1) // 2
    return amount


@wp.func
def renew_max_hp(b: Batch, i: int, s: int, slot: int):
    """``updateMaxHp``"""
    most = full_hp(b, i, s, slot)
    if slot == active(b, i, s) and grown(b, i, s):
        most *= 2
    old = b[0].max_hp[s, slot, i] + 0
    if most == old or (hp(b, i, s) == 0 and 2 * most == old):  # it may have fainted Dynamaxed
        return
    b[0].max_hp[s, slot, i] = most
    if b[0].hp[s, slot, i] > 0:
        b[0].hp[s, slot, i] = wp.max(most - (old - b[0].hp[s, slot, i]), 1)
        say(b, i, T.heal, s, what=V.leechseed)  # a silent one


@wp.func(inline=False)
def settle_forme(b: Batch, i: int, s: int, forme: int, mark: int):
    """``formeChange`` for good, without the ability that comes with it"""
    slot = active(b, i, s)
    b[0].species[s, slot, i] = forme
    b[0].marks[s, slot, i] = b[0].marks[s, slot, i] | mark
    set_forme(b, i, s, forme)
    see_tera(b, i, s)
    say(b, i, T.details, s, what=tera_of(b, i, s), value=seen_species(b, i, s, forme))
    renew_max_hp(b, i, s, slot)


@wp.func
def first_ability(b: Batch, i: int, s: int):
    """The ability that comes with a new forme, one that does nothing when it starts, in the place of one that does nothing when it ends"""
    slot = active(b, i, s)
    ability = b[0].species_table[b[0].species[s, slot, i], 10]
    b[0].base_ability[s, slot, i] = ability
    b[0].ability[s, i] = ability
    b[0].ability_data[s, i] = 0


@wp.func
def freeze_face(b: Batch, i: int, s: int):
    """Ice Face comes back in hail and snow."""
    sky = weather(b, i)
    if (sky == V.hail or sky == V.snowscape) and b[0].forme[s, i] == S.eiscuenoice:
        say(b, i, T.active, s, what=A.iceface)
        b[0].ability_data[s, i] = 0
        settle_forme(b, i, s, S.eiscue, 0)


@wp.func(inline=False)
def weather_change(b: Batch, i: int, s: int, by_lock: bool):
    """The ``WeatherChange`` event for one Pokemon. ``by_lock``: Cloud Nine or Air Lock came or went."""
    ability = b[0].ability[s, i]
    if ability == A.iceface:
        if not by_lock and hp(b, i, s) > 0 and not skipped(b, i, ability, s):
            freeze_face(b, i, s)
        return
    if ability == A.protosynthesis:
        if hp(b, i, s) > 0 and not ignores_ability(b, i, s):
            paradox(b, i, s, V.protosynthesis, weather(b, i) == V.sunnyday)
        return
    if (ability != A.forecast and ability != A.flowergift) or ignores_ability(b, i, s) or b[0].transformed[s, i] != 0 or (hp(b, i, s) == 0
            and (b[0].gen < 5 or ability == A.flowergift)):
        return
    base = b[0].species_table[b[0].species[s, active(b, i, s), i], 0]
    sky = sky_for(b, i, s)
    if ability == A.flowergift and base == 421:
        forme = wp.where(sky == V.sunnyday, S.cherrimsunshine, S.cherrim)
        if b[0].forme[s, i] != forme:
            set_forme(b, i, s, forme)
            see_tera(b, i, s)
            say(b, i, T.forme_ability, s, value=forme, cause=ability)
    if ability == A.forecast and base == 351:
        forme = int(S.castform)
        if sky == V.sunnyday:
            forme = S.castformsunny
        elif sky == V.raindance:
            forme = S.castformrainy
        elif sky == V.hail or sky == V.snowscape:
            forme = S.castformsnowy
        if b[0].forme[s, i] != forme:
            set_forme(b, i, s, forme)
            see_tera(b, i, s)
            say(b, i, T.forme_ability, s, value=forme, cause=ability)


@wp.func
def each_weather_change(b: Batch, i: int, by_lock: bool):
    first = first_active(b, i)
    for k in range(2):
        s = next_active(first, k)
        if s >= 0:
            if not suppressed(b, i, s, b[0].ability[s, i]):
                weather_change(b, i, s, by_lock)


@wp.func
def weather_refused(b: Batch, i: int, sky: int, source: int, by_ability: bool) -> bool:
    """The ``SetWeather`` event: strong weather gives way only to other strong weather while a Pokemon with its ability is there."""
    h = collect(b, i, EV.SetWeather, source, source)
    h = sort(b, i, h)
    old = b[0].weather[i] + 0
    if is_strong(sky):
        return False
    for k in range(h.n):
        effect = effect_of(h, k)
        if skipped(b, i, effect, holder_of(h, k)):
            continue
        if (effect == A.desolateland and old == V.desolateland) or (effect == A.primordialsea and old == V.primordialsea) or (
                effect == A.deltastream and old == V.deltastream):
            if by_ability:
                say(b, i, T.weather_kept, source, what=b[0].ability[source, i], value=old)
            elif mv(b, i, C.weather) != 0:
                say(b, i, T.weather_refused, source, what=FX.move + mv(b, i, C.row), value=old)
            return True
    return False


@wp.func(inline=False)
def set_weather(b: Batch, i: int, sky: int, source: int, by_ability: bool) -> int:
    """``setWeather``. Up to Gen 5, weather from an ability has no end."""
    if b[0].weather[i] == sky:
        if by_ability and (b[0].turns[0, sky - CB, i] == 0 or b[0].gen > 5):
            return FALSE
        if not by_ability and (b[0].gen > 2 or sky == V.sandstorm):
            return FALSE
    if b[0].gen > 5:
        if weather_refused(b, i, sky, source, by_ability):
            return NULL
    turns = int(5)
    if (sky == V.raindance and has_item(b, i, source, I.damprock)) or (sky == V.sunnyday and has_item(b, i, source, I.heatrock)):
        turns = 8
    if (sky == V.sandstorm and has_item(b, i, source, I.smoothrock)) or ((sky == V.hail or sky == V.snowscape)
                                                                                   and has_item(b, i, source, I.icyrock)):
        turns = 8
    if (by_ability and b[0].gen < 6) or is_strong(sky):
        turns = 0
    if b[0].weather[i] != 0:
        drop(b, i, 0, b[0].weather[i])
    b[0].weather[i] = sky
    put(b, i, 0, sky, turns)
    b[0].by[0, sky - CB, i] = 8 * source + active(b, i, source)
    if by_ability:
        write(b, i, T.weather, -1, sky, ref(b, i, source), 0, b[0].ability[source, i])
    else:
        write(b, i, T.weather, -1, sky, -1, 0, 0)
    each_weather_change(b, i, False)
    return TRUE


@wp.func
def set_terrain(b: Batch, i: int, terrain: int, source: int, ability: int) -> int:
    """``setTerrain`` by a move, or by an ability unless that is 0"""
    if b[0].terrain[i] == terrain:
        return FALSE
    if b[0].terrain[i] != 0:
        drop(b, i, 0, b[0].terrain[i])
    b[0].terrain[i] = terrain
    put(b, i, 0, terrain, wp.where(has_item(b, i, source, I.terrainextender), 8, 5))
    say(b, i, T.start, source, what=terrain, by=wp.where(ability != 0, source, -1), cause=ability)
    each_terrain_change(b, i)
    return TRUE


@wp.func
def clear_terrain(b: Batch, i: int):
    if b[0].terrain[i] != 0:
        end(b, i, 0, b[0].terrain[i])
        b[0].terrain[i] = 0
        each_terrain_change(b, i)


@wp.func
def clear_weather(b: Batch, i: int):
    write(b, i, T.weather_end, -1, 0, -1, 0, 0)
    drop(b, i, 0, b[0].weather[i])
    b[0].weather[i] = 0
    each_weather_change(b, i, False)


# Leaving the field and fainting


@wp.func
def forget_gains(b: Batch, i: int, s: int, by_item: int):
    """What Opportunist, or with ``by_item`` 1 Mirror Herb, would copy"""
    for stat in range(7):
        b[0].gain[by_item, s, stat, i] = 0


@wp.func
def drop_disguise(b: Batch, i: int, s: int):
    """The ``End`` of Illusion, which a Pokemon that is called back keeps"""
    slot = active(b, i, s)
    if b[0].disguise[s, slot, i] != 0 and b[0].called_back[s, i] == 0:
        b[0].disguise[s, slot, i] = 0
        say(b, i, T.replace, s, value=b[0].forme[s, i])
        say(b, i, T.illusion_end, s)


@wp.func
def spread_gas(b: Batch, i: int, s: int):
    """Neutralizing Gas enters: disguises and strong weathers end."""
    say(b, i, T.ability, s, what=A.neutralizinggas)
    b[0].ability_data[s, i] = 0
    for t in range(2):
        if b[0].in_play[t, i] == 0:
            continue
        if has_item(b, i, t, I.abilityshield):
            say(b, i, T.block, t, what=I.abilityshield)
            continue
        drop_disguise(b, i, t)
        ability = b[0].ability[t, i]
        if ability == A.desolateland or ability == A.primordialsea or ability == A.deltastream:
            end_ability(b, i, t)


@wp.func(inline=False)
def clear_gas(b: Batch, i: int, s: int):
    """The ``End`` of Neutralizing Gas: the ability of the foe starts again. Apart from ``end_ability``, which starting an ability can reach."""
    foe = 1 - s
    if b[0].ability[s, i] != A.neutralizinggas or b[0].transformed[s, i] != 0 or (b[0].in_play[foe, i] != 0
            and has_ability(b, i, foe, A.neutralizinggas)):
        return
    say(b, i, T.gas_end, s)
    if b[0].ability_data[s, i] != 0:
        return
    b[0].ability_data[s, i] = 1
    first_active(b, i)
    ability = b[0].ability[foe, i] + 0
    if b[0].in_play[foe, i] == 0 or b[0].ability_table[ability, AC.cantsuppress] != 0 or has_item(b, i, foe, I.abilityshield):
        return
    if ability == A.trace:  # finds nothing to copy yet
        b[0].ability_data[foe, i] = int(not ignores_ability(b, i, foe))
        return
    begin_ability(b, i, foe)
    if ability == A.gluttony:
        b[0].ability_data[foe, i] = 0


@wp.func
def leave_ability(b: Batch, i: int, s: int):
    """The ability's ``End``, whichever it is"""
    end_ability(b, i, s)
    clear_gas(b, i, s)


@wp.func
def is_zen(b: Batch, i: int, s: int) -> bool:
    return b[0].forme[s, i] == S.darmanitanzen or b[0].forme[s, i] == S.darmanitangalarzen


@wp.func(inline=False)
def end_ability(b: Batch, i: int, s: int):
    """The ability's ``End``"""
    ability = b[0].ability[s, i]
    if ability == A.airlock or ability == A.cloudnine:
        b[0].ability_data[s, i] = 1
        each_weather_change(b, i, True)
    elif ability == A.desolateland or ability == A.primordialsea or ability == A.deltastream:
        sky = b[0].weather[i] + 0
        if sky != 0:
            if b[0].by[0, sky - CB, i] == 8 * s + active(b, i, s):
                foe = 1 - s
                if not fainted(b, i, foe) and has_ability(b, i, foe, ability):
                    b[0].by[0, sky - CB, i] = 8 * foe + active(b, i, foe)
                else:
                    clear_weather(b, i)
    elif ability == A.protosynthesis or ability == A.quarkdrive:
        drop(b, i, s, wp.where(ability == A.protosynthesis, V.protosynthesis, V.quarkdrive))
        say(b, i, T.paradox_silent, s, what=ability)
    elif ability == A.slowstart and b[0].called_back[s, i] == 0:
        say(b, i, T.slow_silent, s)
    elif ability == A.illusion:
        drop_disguise(b, i, s)
    elif ability == A.zenmode:
        if has(b, i, s, V.zenmode) and hp(b, i, s) > 0:
            b[0].transformed[s, i] = 0
            drop(b, i, s, V.zenmode)
            if is_zen(b, i, s):
                change_forme(b, i, s, wp.where(b[0].forme[s, i] == S.darmanitanzen, S.darmanitan, S.darmanitangalar), T.forme_silent, ability)
    elif ability == A.flashfire:
        remove(b, i, s, V.flashfire)
    elif ability == A.supremeoverlord:
        say(b, i, T.fallen_end, s, value=b[0].ability_data[s, i])
    elif ability == A.unnerve or ability == A.asoneglastrier or ability == A.asonespectrier or ability == A.gorillatactics:
        b[0].ability_data[s, i] = 0
    elif ability == A.opportunist:
        forget_gains(b, i, s, 0)
    elif hp(b, i, s) > 0 and ability == A.unburden:
        drop(b, i, s, V.unburden)


@wp.func
def forget_attacks(b: Batch, i: int, s: int):
    for slot in range(TEAM):
        b[0].attack_time[s, slot, i] = 0
        b[0].damage_time[s, slot, i] = 0
        b[0].damaged_this_turn[s, slot, i] = 0


@wp.func
def most_pp(b: Batch, i: int, s: int, k: int) -> int:
    """``maxpp``. PP Ups belong to the move the slot started with: Sketch has none, and neither has a slot that only Transform fills."""
    row = b[0].slot_move[s, k, i]
    first = b[0].start_moves[s, active(b, i, s), k, i]
    if b[0].gen > 4:
        if b[0].transformed[s, i] != 0:
            return wp.min(b[0].move[row, C.pp], 5)
        if b[0].slot_virtual[s, k, i] != 0 or first == M.sketch:
            return b[0].move[row, C.base_pp]
        return b[0].move[row, C.pp]
    if first < 0 or first == M.sketch or first == M.trumpcard or row == M.sketch:
        return b[0].move[row, C.base_pp]
    if b[0].gen < 3 and b[0].move[row, C.base_pp] == 40:
        return 61
    return b[0].move[row, C.base_pp] * 8 // 5


@wp.func
def base_moves(b: Batch, i: int, s: int):
    slot = active(b, i, s)
    for k in range(MOVES):
        b[0].slot_move[s, k, i] = b[0].moves[s, slot, k, i]
        b[0].slot_pp[s, k, i] = b[0].pp[s, slot, k, i]
        b[0].slot_virtual[s, k, i] = 0


@wp.func(inline=False)
def clear_volatile(b: Batch, i: int, s: int, flags: bool, passed: bool):
    """``clearVolatile``. ``passed`` keeps what Baton Pass hands on."""
    slot = active(b, i, s)
    foe = 1 - s
    if not passed:
        for stat in range(7):
            b[0].boosts[s, stat, i] = 0
    if not passed or b[0].no_copy[V.trapper - CB] != 0:
        if has(b, i, s, V.trapper):
            drop(b, i, foe, V.trapped)
        if has(b, i, s, V.trapped):
            drop(b, i, foe, V.trapper)
    for c in range(FIRST_VOLATILE, FIRST_VOLATILE + VOLATILE_COUNT):
        if not passed or b[0].no_copy[c] != 0:
            b[0].on[s, c, i] = 0
    if b[0].gen == 1:  # which has them on the Pokemon
        drop(b, i, s, V.reflect)
        drop(b, i, s, V.lightscreen)
    if flags:
        b[0].switch_flag[s, i] = 0
        b[0].force_switch[s, i] = 0
    base_moves(b, i, s)
    b[0].transformed[s, i] = 0
    b[0].ability[s, i] = b[0].base_ability[s, slot, i]
    b[0].hidden_type_now[s, i] = b[0].hidden_type[s, slot, i]
    b[0].hidden_power_now[s, i] = b[0].hidden_power[s, slot, i]
    b[0].last_move[s, i] = -1
    b[0].last_encore[s, i] = -1
    b[0].last_used[s, i] = -1
    b[0].result[s, i] = 0
    b[0].last_result[s, i] = 0
    b[0].hurt_this_turn[s, i] = 0
    b[0].raised_now[s, i] = 0
    b[0].lowered_now[s, i] = 0
    b[0].newly_switched[s, i] = 1
    b[0].called_back[s, i] = 0
    forget_attacks(b, i, s)
    set_forme(b, i, s, b[0].species[s, slot, i])


@wp.func
def faint(b: Batch, i: int, s: int, source: int, effect: int):
    """``pokemon.faint``: out of HP now, announced by ``faint_messages``"""
    slot = active(b, i, s)
    if b[0].fainted[s, slot, i] != 0:
        return
    for k in range(b[0].faints[i]):
        if b[0].faint_side[k, i] == s:
            return
    b[0].hp[s, slot, i] = 0
    b[0].switch_flag[s, i] = 0
    k = b[0].faints[i]
    b[0].faint_side[k, i] = s
    b[0].faint_source[k, i] = source
    b[0].faint_effect[k, i] = effect
    b[0].faints[i] = k + 1


@wp.func
def check_win(b: Batch, i: int, last: int = -1):
    """``checkWin``. From Gen 5 the side whose Pokemon fainted ``last`` wins if both have none left."""
    if b[0].ended[i] != 0 or (b[0].left[0, i] > 0 and b[0].left[1, i] > 0):
        return
    b[0].ended[i] = 1
    b[0].winner[i] = -1
    if b[0].left[0, i] > 0:
        b[0].winner[i] = 0
    if b[0].left[1, i] > 0:
        b[0].winner[i] = 1
    if b[0].winner[i] < 0 and b[0].gen > 4:
        b[0].winner[i] = last
    write(b, i, T.phase, -1, 0, -1, 0, 0)
    write(b, i, wp.where(b[0].winner[i] < 0, T.tie, T.win), -1, 0, -1, b[0].winner[i], 0)


@wp.func
def let_go(b: Batch, i: int, s: int):
    """Sky Drop is interrupted for ``s``. Whoever used it can have left the field."""
    slot = b[0].by[s, V.skydrop - CB, i]
    there = b[0].in_play[1 - s, i] != 0 and active(b, i, 1 - s) == slot
    write(b, i, T.sky_drop_ends, 16 * (1 - s) + 8 * int(there) + slot, 0, -1, 0, 0)


@wp.func(inline=False)
def faint_messages(b: Batch, i: int, last_first: bool, check: bool):
    """``faintMessages``: announce the fainted Pokemon in order, with Destiny Bond and Grudge"""
    if b[0].ended[i] != 0 or b[0].faints[i] == 0:
        return
    if last_first and b[0].faints[i] == 2:
        for_side = b[0].faint_side[0, i] + 0
        for_source = b[0].faint_source[0, i] + 0
        for_effect = b[0].faint_effect[0, i] + 0
        b[0].faint_side[0, i] = b[0].faint_side[1, i]
        b[0].faint_source[0, i] = b[0].faint_source[1, i]
        b[0].faint_effect[0, i] = b[0].faint_effect[1, i]
        b[0].faint_side[1, i] = for_side
        b[0].faint_source[1, i] = for_source
        b[0].faint_effect[1, i] = for_effect
    must_check = int(check)
    last = int(-1)
    count = b[0].faints[i] + 0
    last_source = int(-1)
    last_effect = int(0)
    while b[0].faints[i] > 0:
        s = b[0].faint_side[0, i] + 0
        source = b[0].faint_source[0, i] + 0
        effect = b[0].faint_effect[0, i] + 0
        left = b[0].faints[i] - 1
        for k in range(left):
            b[0].faint_side[k, i] = b[0].faint_side[k + 1, i]
            b[0].faint_source[k, i] = b[0].faint_source[k + 1, i]
            b[0].faint_effect[k, i] = b[0].faint_effect[k + 1, i]
        b[0].faints[i] = left
        last_source = source
        last_effect = effect
        slot = active(b, i, s)
        if b[0].fainted[s, slot, i] != 0:
            continue
        last = s
        say(b, i, T.faint, s)
        b[0].left[s, i] = b[0].left[s, i] - 1
        b[0].total_fainted[s, i] = wp.min(b[0].total_fainted[s, i] + 1, 100)
        b[0].fainted_now[s, i] = 1
        if has_ability(b, i, 1 - s, A.soulheart):
            boost_one(b, i, 1 - s, SPA, 1, 1 - s, A.soulheart)
        delayed = effect == FX.move + M.futuresight or effect == FX.move + M.doomdesire
        if source >= 0 and source != s and is_move(effect) and not delayed:
            if has(b, i, s, V.destinybond) and has(b, i, source, V.dynamax):
                hint(b, i, HINT.bond, 0)
            elif has(b, i, s, V.destinybond):
                say(b, i, T.active, s, what=FX.move + M.destinybond)
                faint(b, i, source, -1, V.destinybond)
            if has(b, i, s, V.grudge) and not fainted(b, i, source) and b[0].last_move[source, i] >= 0:
                k = find_move(b, i, source, b[0].last_move[source, i])
                if k >= 0:
                    set_pp(b, i, source, k, 0)
                    say(b, i, T.active_move, source, what=FX.move + M.grudge, value=b[0].last_move[source, i])
        if has(b, i, s, V.skydrop) and has(b, i, s, V.twoturnmove):
            let_go(b, i, s)
        if has_ability(b, i, s, A.illusion):
            b[0].disguise[s, slot, i] = 0
        leave_ability(b, i, s)
        end_item(b, i, s, held(b, i, s))
        b[0].disguise[s, slot, i] = 0
        regresses = (b[0].marks[s, slot, i] & REGRESSES) != 0
        if regresses and b[0].transformed[s, i] == 0:
            b[0].species[s, slot, i] = b[0].start_species[s, slot, i]
            b[0].base_ability[s, slot, i] = b[0].start_ability[s, slot, i]
        clear_volatile(b, i, s, False, False)
        b[0].fainted[s, slot, i] = 1
        b[0].in_play[s, i] = 0
        if b[0].tera[s, i] == 1 + slot:
            b[0].tera[s, i] = 0
        if regresses:
            write(b, i, T.details_silent, 16 * s + slot, 0, -1, b[0].species[s, slot, i], 0)
            renew_max_hp(b, i, s, slot)
            b[0].marks[s, slot, i] = b[0].marks[s, slot, i] - REGRESSES
        if b[0].faints[i] > left:
            must_check = 1
    if b[0].gen == 1:
        b[0].queue_length[i] = 0
    elif b[0].gen < 4:  # a Pokemon that faints ends everybody's turn, in Gen 2 only their moves
        for s in range(2):
            if fainted(b, i, s):
                continue
            if b[0].gen < 3:
                cancel_move(b, i, s)
            else:
                cancel_actions(b, i, s, active(b, i, s))
    if must_check != 0:
        check_win(b, i, last)
    if b[0].ended[i] == 0 and last_source >= 0 and is_move(last_effect) and b[0].gen > 4:
        if b[0].absent[i] == 0 or b[0].user[i] != last_source:
            after_faint(b, i, last_source, count)


@wp.func(inline=False)
def after_faint(b: Batch, i: int, s: int, count: int):
    """The ``AfterFaint`` event for side ``s``, whose move made ``count`` Pokemon faint"""
    ATK; SPA  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if ignores_ability(b, i, s):
        return
    ability = b[0].ability[s, i]
    if ability == A.battlebond:
        slot = active(b, i, s)
        if b[0].forme[s, i] == S.greninjabond and hp(b, i, s) > 0 and b[0].transformed[s, i] == 0 and b[0].left[1 - s,
                i] > 0 and (b[0].marks[s, slot, i] & BONDED) == 0:
            if b[0].gen < 9:
                say(b, i, T.active, s, what=ability)
                settle_forme(b, i, s, S.greninjaash, REGRESSES)
                first_ability(b, i, s)
            else:
                change = Stages()
                change[ATK] = 1
                change[SPA] = 1
                change[SPE] = 1
                boost(b, i, s, change, s, ability, False)
                say(b, i, T.active, s, what=ability)
            b[0].marks[s, slot, i] = b[0].marks[s, slot, i] | BONDED
    elif ability == A.moxie or ability == A.chillingneigh:
        boost_one(b, i, s, ATK, count, s, ability)
    elif ability == A.grimneigh:
        boost_one(b, i, s, SPA, count, s, ability)
    elif ability == A.asoneglastrier:
        boost_one(b, i, s, ATK, count, s, A.chillingneigh)
    elif ability == A.asonespectrier:
        boost_one(b, i, s, SPA, count, s, A.grimneigh)
    elif ability == A.beastboost:
        best = int(ATK)
        for stat in range(1, 5):
            if b[0].stat[s, stat, i] > b[0].stat[s, best, i]:
                best = stat
        boost_one(b, i, s, best, count, s, ability)


# Damage and healing


@wp.func
def lose_hp(b: Batch, i: int, s: int, amount: int, source: int, effect: int) -> int:
    """``pokemon.damage``: returns the HP lost"""
    slot = active(b, i, s)
    done = wp.min(amount, b[0].hp[s, slot, i])
    if done <= 0:
        return 0
    b[0].hp[s, slot, i] = b[0].hp[s, slot, i] - done
    if b[0].hp[s, slot, i] == 0:
        faint(b, i, s, source, effect)
    return done


@wp.func
def is_berry(b: Batch, effect: int) -> bool:
    if effect < ITEM_BASE or effect >= CB:
        return False
    return b[0].item_table[effect, IC.berry] != 0


@wp.func
def try_heal(b: Batch, i: int, s: int, source: int, effect: int, amount: int) -> int:
    """The ``TryHeal`` event: the amount, FALSE under Heal Block, or, for Liquid Ooze, minus 10 minus the damage to do"""
    h = collect(b, i, EV.TryHeal, s, source)
    if h.n == 0:
        return amount
    h = sort(b, i, h)
    value = int(amount)
    modifier = int(4096)
    drains = effect == FX.drain or effect == V.leechseed or effect == FX.move + M.strengthsap
    for k in range(h.n):
        handler = effect_of(h, k)
        if skipped(b, i, handler, holder_of(h, k)):
            continue
        if handler == I.bigroot and (drains or effect == V.ingrain or effect == V.aquaring):
            if b[0].gen < 5:
                value = value * 13 // 10
            else:
                modifier = chain(modifier, 5324)
        elif handler == A.ripen:
            if effect == I.berryjuice or effect == I.leftovers:
                say(b, i, T.active, s, what=handler)
            if is_berry(b, effect):
                modifier = chain(modifier, 8192)
        elif handler == V.healblock and (effect == FX.z_power or (effect >= FX.move and b[0].moving[i] != 0 and (mv(b, i, C.powered) & IS_Z) != 0)):
            continue
        elif handler == V.healblock and (drains or effect == V.wish or b[0].gen > 4):
            return FALSE
        elif handler == A.liquidooze and drains and not (b[0].gen < 5 and b[0].moving[i] != 0 and mv(b, i, C.row) == M.dreameater):
            return -10 - value
    return modify(value, modifier)


@wp.func
def gain_hp(b: Batch, i: int, s: int, amount: int, source: int, effect: int) -> int:
    """``heal`` after its event: the HP gained, FALSE if the Pokemon is fainted or has them all. Wishes have their own message."""
    slot = active(b, i, s)
    if amount < 0:
        return amount
    if b[0].hp[s, slot, i] == 0 or b[0].hp[s, slot, i] >= b[0].max_hp[s, slot, i]:
        return FALSE
    gained = wp.min(amount, b[0].max_hp[s, slot, i] - b[0].hp[s, slot, i])
    b[0].hp[s, slot, i] = b[0].hp[s, slot, i] + gained
    if effect != V.wish and effect != V.healingwish and effect != V.lunardance and effect != V.healreplacement:
        other = int(-1)
        if source >= 0 and source != s:
            other = ref(b, i, source)
            if b[0].absent[i] != 0:  # Enigma Berry names the Pokemon that foresaw the attack
                other = 16 * source + b[0].absent[i] - 1
        write(b, i, T.heal, ref(b, i, s), effect, other, 0, 0)
    return gained


@wp.func(inline=False)
def heal_from(b: Batch, i: int, s: int, amount: int, source: int, effect: int) -> int:
    """``heal_plain`` for healing that someone else causes"""
    return gain_hp(b, i, s, try_heal(b, i, s, -1, effect, wp.max(amount, 1)), source, effect)


@wp.func(inline=False)
def heal_plain(b: Batch, i: int, s: int, amount: int, effect: int) -> int:
    """``heal`` for effects Liquid Ooze does not turn around. An amount below 1 counts as 1."""
    return heal_from(b, i, s, amount, -1, effect)


@wp.func
def damage_event(b: Batch, i: int, s: int, source: int, effect: int, amount: int) -> int:
    """The ``Damage`` event"""
    CB; FALSE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    h = collect(b, i, EV.Damage, s, source)
    if effect == FX.move + M.falseswipe or effect == FX.move + M.holdback:
        h = add_row(b, i, h, FALSE_SWIPE_ROW, ON, effect, s, b[0].speed[s, i])
    if h.n == 0:
        return amount
    h = sort(b, i, h)
    value = int(amount)
    by_move = is_move(effect) and not (b[0].gen > 4 and source == s and effect != FX.confused)  # a crash is not the move itself
    for k in range(h.n):
        handler = effect_of(h, k)
        if handler < FX.move:
            if skipped(b, i, handler, holder_of(h, k)):
                continue
        fatal = value >= hp(b, i, s)
        if handler == A.magicguard:
            if not by_move:
                if b[0].gen > 6 and effect > 0 and effect < ITEM_BASE and source >= 0:
                    say(b, i, T.active, source, what=effect)
                return FALSE
        elif handler == A.poisonheal:
            if effect == V.psn or effect == V.tox:
                heal_plain(b, i, s, base_max_hp(b, i, s) // 8, A.poisonheal)
                return FALSE
        elif handler == A.heatproof:
            if effect == V.brn:
                value = wp.max(value // 2, 1)
        elif handler == A.rockhead:
            if effect == FX.recoil and mv(b, i, C.row) != M.struggle:
                return NULL
        elif handler == A.gluttony:
            b[0].ability_data[s, i] = 1
        elif handler == A.disguise:
            masked = b[0].forme[s, i] == S.mimikyu or b[0].forme[s, i] == S.mimikyutotem
            if by_move and masked and (b[0].gen > 7 or b[0].transformed[s, i] == 0):
                if b[0].gen == 7 and source >= 0 and (effect == FX.move + M.rollout or effect == FX.move + M.iceball):
                    rolling = wp.where(effect == FX.move + M.rollout, V.rollout, V.iceball)
                    b[0].extra[source, rolling - CB, i] = b[0].extra[source, rolling - CB, i] + 1
                say(b, i, T.active, s, what=handler)
                b[0].ability_data[s, i] = 1
                return 0
        elif handler == A.iceface:
            if by_move and effect != FX.confused and mv(b, i, C.category) == 0 and b[0].forme[s, i] == S.eiscue:
                say(b, i, T.active, s, what=handler)
                b[0].ability_data[s, i] = 1
                return 0
        elif handler == A.damp:
            if effect == A.aftermath:
                return FALSE
        elif handler == A.berserk or handler == A.angershell:  # healing Berries wait until the move is over
            many = mv(b, i, C.max_hits) > 1 or mv(b, i, C.row) == M.beatup or (mv(b, i, C.sheer) != 0 and source >= 0
                and has_ability(b, i, source, A.sheerforce))
            b[0].ability_data[s, i] = int(by_move and (effect == FX.confused or not many))
        elif handler == A.sturdy:
            if by_move and fatal and hp(b, i, s) == max_hp(b, i, s):
                say(b, i, T.ability, s, what=handler)
                value = hp(b, i, s) - 1
        elif handler == I.focussash:
            if by_move and fatal and hp(b, i, s) == max_hp(b, i, s):
                if use_item(b, i, s):
                    value = hp(b, i, s) - 1
        elif handler == V.focussash:
            if by_move and fatal:
                set_data(b, i, s, V.focussash, 1)
                value = hp(b, i, s) - 1
        elif handler == V.endure:
            if by_move and fatal:
                say(b, i, T.active, s, what=FX.move + M.endure)
                value = hp(b, i, s) - 1
        elif handler == I.focusband:
            odds = wp.where(b[0].gen < 3, 256, 10)
            lucky = roll(b, i, odds) < wp.where(b[0].gen < 3, 30, 1)
            if lucky and fatal and by_move:
                say(b, i, T.active, s, what=I.focusband)
                value = hp(b, i, s) - 1
        elif handler == V.bide:
            if by_move and source >= 0:
                set_data(b, i, s, V.bide, data(b, i, s, V.bide) + value)
                b[0].extra[s, V.bide - CB, i] = 1 + source
                b[0].by[s, V.bide - CB, i] = active(b, i, source)
        elif handler == V.counter or handler == V.mirrorcoat:
            physical = mv(b, i, C.category) == 0 or mv(b, i, C.row) == M.hiddenpower
            if by_move and source >= 0 and source != s and physical == (handler == V.counter) and mv(b, i, C.category) != 2:
                set_data(b, i, s, handler, 2 * value)
        elif handler >= FX.move:  # False Swipe
            if fatal:
                value = hp(b, i, s) - 1
        if value == 0:
            break
    return value


@wp.func(inline=False)
def damage(b: Batch, i: int, s: int, amount: int, source: int, effect: int, now: bool) -> int:
    """``damage``, without the drain of a move. With ``now`` a Pokemon it knocks out faints at once."""
    if hp(b, i, s) == 0:
        return 0
    if effect == V.sandstorm or effect == V.hail:
        if condition_immune(b, i, s, effect):
            return 0
    # A Gen 5 hit can do nothing at all, which still counts and is told
    value = damage_event(b, i, s, source, effect, wp.where(amount == 0 and effect >= FX.move, 0, wp.max(amount, 1)))
    if value < 0:
        return value
    done = 0
    if value > 0:
        done = lose_hp(b, i, s, value, source, effect)
    if done != 0:
        b[0].hurt_this_turn[s, i] = hp(b, i, s)
    by = -1
    if source != s or effect < ITEM_BASE:
        by = source
    say(b, i, T.damage, s, what=effect, by=by, value=data(b, i, s, V.partiallytrapped))
    if now and done > 0 and hp(b, i, s) == 0:
        faint_messages(b, i, True, True)
    return done


@wp.func(inline=False)
def direct_damage(b: Batch, i: int, s: int, amount: int, kind: int):
    """``directDamage``: nothing can change it. ``kind`` is its message."""
    if hp(b, i, s) > 0:
        lose_hp(b, i, s, wp.max(amount, 1), s, 0)
        say(b, i, kind, s)


@wp.func(inline=False)
def heal(b: Batch, i: int, s: int, amount: int, source: int, effect: int) -> int:
    """``heal`` for drained HP, which Liquid Ooze turns into damage"""
    value = try_heal(b, i, s, source, effect, wp.max(amount, 1))
    if value <= -10:
        damage(b, i, s, -10 - value, source, A.liquidooze, b[0].gen < 7)
        return 0
    return gain_hp(b, i, s, value, source, effect)


# Stat stages


@wp.func
def keeps_stages(b: Batch, i: int, s: int, falls: int, effect: int, tell: bool) -> int:
    """The ``TryBoost`` event for bits of falling stats: those that stay. A move does not ``tell`` when it is a secondary's effect that is stopped."""
    ATK  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if has_item(b, i, s, I.clearamulet):
        if tell and effect != FX.move + M.octolock:
            say(b, i, T.fail_drop, s, cause=I.clearamulet)
        return falls
    ability = b[0].ability[s, i]
    kept = 0
    value = 0
    if b[0].hook[EV.TryBoost * PREFIXES + ON, ability] == 0 and ability != A.flowerveil:
        ability = 0
    if b[0].gen < 5 and b[0].speed[s, i] <= 0 and has(b, i, s,
            V.mist):  # Trick Room makes speeds negative, and Mist, a side's condition, has speed 0
        ability = 0
    if ability == A.clearbody or ability == A.whitesmoke or ability == A.fullmetalbody:
        kept = falls
    elif ability == A.flowerveil:
        if has_type(b, i, s, b[0].grass):
            kept = falls
    elif ability == A.bigpecks:
        kept = falls & (1 << DEF)
        value = 3
    elif ability == A.hypercutter:
        kept = falls & (1 << ATK)
        value = 1
    elif effect == A.intimidate and (ability == A.innerfocus or ability == A.owntempo or ability == A.oblivious or ability == A.scrappy):
        kept = falls & (1 << ATK)
        value = 1
    elif ability == A.keeneye or ability == A.illuminate or ability == A.mindseye:
        kept = falls & (1 << ACCURACY)
        value = 2
    if kept != 0:
        if skipped(b, i, ability, s):
            kept = 0
        elif tell and ability == A.flowerveil:
            say(b, i, T.block, s, what=ability, by=s)
        elif tell and effect != FX.move + M.octolock:
            say(b, i, T.fail_drop, s, value=value, cause=ability)
    if kept != falls and (has(b, i, s, V.mist) or has(b, i, s, V.whitemist)) and not (b[0].gen > 4 and b[0].moving[i] != 0 and effect == FX.move + mv(b, i, C.row)
            and effect != FX.move + M.stickyweb and infiltrates(b, i)):
        kept = falls
        if tell:
            say(b, i, T.active, s, what=FX.move + M.mist)
    return kept


@wp.func
def gather(b: Batch, i: int, s: int, by_item: int, stat: int, by: int):
    """The foe's Opportunist, or its Mirror Herb with ``by_item`` 1, will copy what side ``s`` has gained."""
    foe = 1 - s
    place = int(1)
    for other in range(7):
        place += int(b[0].gain[by_item, foe, other, i] != 0)
    if b[0].gain[by_item, foe, stat, i] == 0:
        b[0].gain[by_item, foe, stat, i] = 256 * place
    b[0].gain[by_item, foe, stat, i] = b[0].gain[by_item, foe, stat, i] + by


@wp.func(inline=False)
def after_boost(b: Batch, i: int, s: int, done: Stages, order: Stages, effect: int) -> int:
    """The ``AfterBoost`` event for the changes ``done`` to side ``s``: what the foe will copy, and Eject Pack. It returns, in the order they run,
    Rattled (1) and Adrenaline Orb (2) in two bits each, which cause a boost of their own."""
    if b[0].gen < 7:
        return 0
    h = collect(b, i, EV.AfterBoost, s, -1)
    if h.n == 0:
        return 0
    h = sort(b, i, h)
    answers = int(0)
    for k in range(h.n):
        handler = effect_of(h, k)
        if skipped(b, i, handler, holder_of(h, k)):
            continue
        if handler == A.opportunist or handler == I.mirrorherb:
            if effect == A.opportunist or effect == I.mirrorherb:
                continue
            for j in range(7):
                stat = order[j]
                if stat == 7:
                    break
                if done[stat] > 0:
                    gather(b, i, s, int(handler == I.mirrorherb), stat, done[stat])
        elif handler == I.ejectpack:
            if b[0].moving[i] == 0 or b[0].mv[C.row, i] != M.partingshot:
                for stat in range(7):
                    if done[stat] < 0:
                        b[0].item_data[s, i] = 1
        elif handler == A.rattled:
            answers = 4 * answers + 1
        elif handler == I.adrenalineorb:
            answers = 4 * answers + 2
    return answers


@wp.func(inline=False)
def own_boost(b: Batch, i: int, s: int, stat: int, asked: int, effect: int):
    """What an ability or Adrenaline Orb gives its holder while another boost is under way: Defiant, Competitive, Guard Dog, Rattled"""
    if hp(b, i, s) == 0:
        return
    by = int(asked)
    if has_ability(b, i, s, A.simple):
        by *= 2
    elif has_ability(b, i, s, A.contrary):
        by = -by
    change = Stages()
    change[stat] = wp.clamp(b[0].boosts[s, stat, i] + by, -6, 6) - b[0].boosts[s, stat, i]
    if change[stat] != 0:
        b[0].boosts[s, stat, i] = b[0].boosts[s, stat, i] + change[stat]
        if effect < ITEM_BASE:
            say(b, i, T.ability_boost, s, what=effect)
    if change[stat] != 0 or effect != A.rattled:
        cause = wp.where(effect >= ITEM_BASE and change[stat] != 0, effect, 0)
        say(b, i, wp.where(b[0].boosts[s, stat, i] == -6 or change[stat] < 0, T.unboost, T.boost), s, what=stat, value=wp.abs(change[stat]),
            cause=cause)
    order = Stages()
    order[0] = stat
    order[1] = 7
    after_boost(b, i, s, change, order, effect)
    if change[stat] > 0:
        b[0].raised_now[s, i] = 1
    elif change[stat] < 0:
        b[0].lowered_now[s, i] = 1


@wp.func(inline=False)
def stat_order(b: Batch, i: int, s: int, change: Stages, effect: int) -> Stages:
    """The order in which a boost names its stats: some have Speed first, or what rises, or an order of their own"""
    order = Stages()
    first = wp.where(effect == FX.move + M.curse or effect == FX.move + M.vcreate or effect == FX.move + M.shiftgear, SPE, 0)
    for k in range(7):
        order[k] = (first + k) % 7
    if effect == FX.move + M.shellsmash:
        for k in range(4):
            order[k] = SMASHED[k]
    elif effect == A.opportunist or effect == I.mirrorherb:
        for stat in range(7):
            order[stat] = 7  # nothing
            for k in range(7):
                if b[0].gain[int(effect == I.mirrorherb), s, k, i] // 256 == stat + 1:
                    order[stat] = k
    elif effect == A.moody or effect == A.angershell:
        n = int(0)
        for stat in range(7):
            if change[stat] > 0:
                order[n] = stat
                n += 1
        for stat in range(7):
            if change[stat] <= 0:
                order[n] = stat
                n += 1
    return order


@wp.func(inline=False)
def boost(b: Batch, i: int, s: int, change: Stages, source: int, effect: int, quiet: bool) -> int:
    """``boost``: TRUE if any stage changed, else NULL. ``quiet`` is for what comes with a move or an ability's own message."""
    left = change
    if source >= 0 and source != s and effect != A.mirrorarmor:
        if has_ability(b, i, s, A.mirrorarmor) and not has_item(b, i, s, I.clearamulet) and not suppressed(b, i, s, A.mirrorarmor) and hp(b, i,
                s) > 0 and b[0].left[1 - s, i] > 0:
            if not (has(b, i, s, V.mist) and b[0].speed[s, i] <= 0):
                alive = hp(b, i, source) > 0
                lands = True
                if effect == FX.move + M.stickyweb and b[0].gen < 9:  # the web's layer may have left since
                    layer = b[0].by[s, V.stickyweb - CB, i] + 0
                    alive = b[0].hp[layer // 16, layer % 16, i] > 0
                    lands = layer // 16 == source and layer % 16 == active(b, i, source)
                order = stat_order(b, i, s, change, effect)
                for k in range(7):
                    stat = order[k]
                    if left[stat] < 0 and b[0].boosts[s, stat, i] > -6:
                        back = Stages()
                        back[stat] = wp.max(left[stat], -6 - b[0].boosts[s, stat, i])
                        left[stat] = 0
                        if alive:
                            say(b, i, T.ability, s, what=A.mirrorarmor)
                        if alive and lands:
                            change_stages(b, i, source, back, s, A.mirrorarmor, True)
    return change_stages(b, i, s, left, source, effect, quiet)


@wp.func(inline=False)
def change_stages(b: Batch, i: int, s: int, asked: Stages, source: int, effect: int, quiet: bool) -> int:
    """``boost`` without Mirror Armor"""
    ATK; SPE; SPA  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    change = asked
    startled = bool(False)  # Adrenaline Orb does not care whether Intimidate was stopped, only whether Attack could fall
    if hp(b, i, s) == 0:
        return 0
    if b[0].gen > 4:
        if b[0].in_play[s, i] == 0 or (b[0].gen > 5 and b[0].left[1 - s, i] == 0):
            return FALSE
        if has_ability(b, i, s, A.simple) and not suppressed(b, i, s, A.simple) and effect != FX.z_power:
            change = change + change
        elif has_ability(b, i, s, A.contrary) and not suppressed(b, i, s, A.contrary) and effect != FX.z_power:
            change = -change
        elif has_ability(b, i, s, A.ripen) and is_berry(b, effect):
            change = change + change
        startled = effect == A.intimidate and (change[ATK] == 0 or wp.clamp(b[0].boosts[s, ATK, i] + change[ATK], -6, 6) != b[0].boosts[s, ATK, i])
        if effect == A.intimidate and change[ATK] != 0 and b[0].boosts[s, ATK, i] > -6:
            if has_ability(b, i, s, A.guarddog) and not suppressed(b, i, s, A.guarddog):
                change[ATK] = 0
                own_boost(b, i, s, ATK, 1, A.guarddog)
    keeps = int(0)  # bits of the stats that cannot fall
    if source >= 0 and source != s:
        for stat in range(7):
            keeps += int(change[stat] < 0 and b[0].boosts[s, stat, i] > -6) << stat
        if keeps != 0:
            keeps = keeps_stages(b, i, s, keeps, effect, not is_move(effect) or effect != FX.move + mv(b, i, C.row) or mv(b, i, C.secondaries) == 0
                or nameless(b, i))
    result = int(NULL)
    by_ability = effect < ITEM_BASE
    named = bool(quiet)
    raised = int(0)
    lowered = int(0)
    order = stat_order(b, i, s, change, effect)
    capped = Stages()  # worked out at the start, though Defiant may raise a stat on the way
    for stat in range(7):
        capped[stat] = wp.clamp(b[0].boosts[s, stat, i] + change[stat], -6, 6) - b[0].boosts[s, stat, i]
    for k in range(7):
        stat = order[k]
        if stat == 7:
            break
        if change[stat] == 0 or ((keeps >> stat) & 1) != 0:
            continue
        new = wp.clamp(b[0].boosts[s, stat, i] + capped[stat], -6, 6)
        if b[0].gen < 3 and stat < 5 and change[stat] > 0:
            if old_stat(b, i, s, stat, False, True, False) == 999:
                new = b[0].boosts[s, stat, i] + 0
        by = new - b[0].boosts[s, stat, i]
        b[0].boosts[s, stat, i] = new
        raised += int(by > 0)
        lowered += int(by < 0)
        kind = wp.where(by < 0 or new == -6, T.unboost, T.boost)
        if by == 0:
            if by_ability == quiet:
                say(b, i, kind, s, what=stat)
            continue
        result = TRUE
        if effect == FX.move + M.bellydrum or effect == A.angerpoint:
            say(b, i, T.setboost, s, value=new, cause=effect)
            continue
        if by_ability and not named:
            say(b, i, T.ability_boost, s, what=effect)
            named = True
        say(b, i, kind, s, what=stat, value=wp.abs(by), cause=wp.where(by_ability or (effect >= CB and effect != FX.z_power), 0, effect))
        if by < 0 and (has_ability(b, i, s, A.defiant) or has_ability(b, i, s, A.competitive)):
            webbed = effect == FX.move + M.stickyweb and b[0].gen < 9
            if source >= 0 and source != s and not (webbed and b[0].by[s, V.stickyweb - CB, i] // 16 == s):
                own_boost(b, i, s, wp.where(b[0].ability[s, i] == A.defiant, ATK, SPA), 2, b[0].ability[s, i])
            elif webbed:
                once = 2 << (2 * s + int(b[0].ability[s, i] == A.defiant))
                if (b[0].hinted[i] & once) == 0:
                    b[0].hinted[i] = b[0].hinted[i] | once
                    hint(b, i, HINT.webbed, b[0].ability[s, i])
    for stat in range(7):
        if change[stat] == 0 or ((keeps >> stat) & 1) != 0:
            capped[stat] = 0
    answers = after_boost(b, i, s, capped, order, effect)
    for k in range(2):
        answer = (answers >> (2 - 2 * k)) & 3
        if answer == 1 and effect == A.intimidate and capped[ATK] != 0:
            own_boost(b, i, s, SPE, 1, A.rattled)
        elif answer == 2 and startled and b[0].boosts[s, SPE, i] < 6 and hp(b, i, s) > 0:
            say(b, i, T.used, s, what=I.adrenalineorb)
            own_boost(b, i, s, SPE, 1, I.adrenalineorb)
            after_use_item(b, i, s, I.adrenalineorb)
    if raised > 0:
        b[0].raised_now[s, i] = 1
    if lowered > 0:
        b[0].lowered_now[s, i] = 1
    return result


@wp.func(inline=False)
def boost_one(b: Batch, i: int, s: int, stat: int, by: int, source: int, effect: int) -> int:
    change = Stages()
    change[stat] = by
    return boost(b, i, s, change, source, effect, False)


# Items


@wp.func
def clear_status(b: Batch, i: int, s: int):
    """``clearStatus``"""
    if status(b, i, s) == SLP and has(b, i, s, V.nightmare):
        drop(b, i, s, V.nightmare)
        say(b, i, T.nightmare_end, s)
    b[0].status[s, active(b, i, s), i] = 0


@wp.func
def cure_status(b: Batch, i: int, s: int) -> bool:
    slot = active(b, i, s)
    if b[0].hp[s, slot, i] == 0 or b[0].status[s, slot, i] == 0:
        return False
    say(b, i, T.cured, s)
    clear_status(b, i, s)
    return True


@wp.func(inline=False)
def after_use_item(b: Batch, i: int, s: int, item: int):
    """The item is gone for good: Recycle can bring it back, and Unburden starts."""
    b[0].last_item[s, i] = item
    b[0].used_item[s, i] = 1
    b[0].item[s, active(b, i, s), i] = 0
    b[0].item_data[s, i] = 0
    lighter(b, i, s)


@wp.func
def lighter(b: Batch, i: int, s: int):
    """Unburden starts when an item is gone."""
    if has_ability(b, i, s, A.unburden) and hp(b, i, s) > 0 and not has(b, i, s, V.unburden):
        put_volatile(b, i, s, V.unburden, 0)


@wp.func(inline=False)
def use_item(b: Batch, i: int, s: int, source: int = -1) -> bool:
    """``useItem`` with the stages that the item changes. ``source`` is whoever the event that makes it do so is about, if not the holder."""
    item = held(b, i, s)
    if hp(b, i, s) == 0 or item == 0 or b[0].in_play[s, i] == 0:
        return False
    say(b, i, wp.where(item == I.redcard, T.carded, T.used), s, what=item, by=1 - s)
    if b[0].gen > 4 or item == I.berserkgene:
        change = Stages()
        some = bool(item == I.mirrorherb)
        for stat in range(5):
            change[stat] = b[0].item_table[item, IC.raises_atk + stat]
            some = some or change[stat] != 0
        if item == I.mirrorherb:
            for stat in range(7):
                change[stat] = b[0].gain[1, s, stat, i] % 256
        if some:
            boost(b, i, s, change, wp.where(source < 0, s, source), item, False)
    after_use_item(b, i, s, item)
    return True


@wp.func
def use_gem(b: Batch, i: int, s: int):
    """A Gem works even for a user that has just knocked itself out."""
    item = held(b, i, s)
    if b[0].in_play[s, i] == 0:
        return
    say(b, i, T.gem, s, what=item)
    after_use_item(b, i, s, item)
    put_volatile(b, i, s, V.gem, 1)


@wp.func
def pop_balloon(b: Batch, i: int, s: int):
    if has_item(b, i, s, I.airballoon):
        say(b, i, T.used, s, what=I.airballoon)
        b[0].item[s, active(b, i, s), i] = 0
        lighter(b, i, s)


@wp.func
def eject(b: Batch, i: int, s: int):
    """Eject Pack, once a stage has fallen"""
    if b[0].item_data[s, i] == 0 or hp(b, i, s) == 0 or bench_left(b, i, s) == 0 or b[0].switch_flag[0, i] == 1 or b[0].switch_flag[1, i] == 1:
        return
    if use_item(b, i, s):
        b[0].switch_flag[s, i] = 1


@wp.func
def reflect_gains(b: Batch, i: int, s: int, source: int):
    """Mirror Herb, once the foe has gained a stage"""
    ready = bool(False)
    for stat in range(7):
        ready = ready or b[0].gain[1, s, stat, i] != 0
    if ready:
        if use_item(b, i, s, source):
            forget_gains(b, i, s, 1)


@wp.func(inline=False)
def end_item(b: Batch, i: int, s: int, item: int):
    """The ``End`` of an item that is lost or leaves with its holder"""
    if item == I.utilityumbrella and not ignores_item(b, i, s):
        umbrella(b, i, s)


@wp.func
def umbrella(b: Batch, i: int, s: int):
    """Utility Umbrella makes its holder look at the sky again."""
    sky = weather(b, i)
    if sky == V.sunnyday or sky == V.raindance or sky == V.desolateland or sky == V.primordialsea:
        weather_change(b, i, s, False)


@wp.func
def energize(b: Batch, i: int, s: int):
    """Booster Energy, which works only once it has started"""
    if b[0].item_data[s, i] == 0 or b[0].transformed[s, i] != 0:
        return
    volatile = int(0)
    if has_ability(b, i, s, A.protosynthesis) and weather(b, i) != V.sunnyday:
        volatile = V.protosynthesis
    elif has_ability(b, i, s, A.quarkdrive) and b[0].terrain[i] != V.electricterrain:
        volatile = V.quarkdrive
    if volatile != 0:
        if use_item(b, i, s) and not has(b, i, s, volatile):
            start_paradox(b, i, s, volatile, 1)


@wp.func
def take_item(b: Batch, i: int, s: int, source: int) -> int:
    """``takeItem``: the item, 0 if there is none, FALSE if it cannot be taken"""
    slot = active(b, i, s)
    if b[0].knocked_off[s, slot, i] != 0 or b[0].knocked_off[source, active(b, i, source), i] != 0:
        return FALSE
    item = held(b, i, s)
    if item == 0:
        return 0
    if not can_take(b, i, s, source, item):
        return FALSE
    b[0].item[s, slot, i] = 0
    if b[0].gen > 4:
        b[0].item_data[s, i] = 0
        end_item(b, i, s, item)
    return item


@wp.func(inline=False)
def can_take(b: Batch, i: int, s: int, source: int, item: int) -> bool:
    """The ``TakeItem`` event on side ``s``"""
    ability = b[0].ability[s, i]
    if ability == A.stickyhold or ability == A.multitype or ability == A.unburden:
        if not skipped(b, i, ability, s):
            if ability == A.multitype and b[0].gen < 5:
                return False
            holds = ability == A.stickyhold and (b[0].gen < 5 or (hp(b, i, s) > 0 and item != I.stickybarb))
            if holds and (source != s or (b[0].moving[i] != 0 and mv(b, i, C.row) == M.knockoff)):
                say(b, i, T.active, s, what=ability)
                return False
            if ability == A.unburden and hp(b, i, s) > 0 and not has(b, i, s, V.unburden):
                put_volatile(b, i, s, V.unburden, 0)
    return not keeps_item(b, i, item, s, source)


@wp.func(inline=False)
def white_herb(b: Batch, i: int, s: int, entering: bool):
    """White Herb. When a Pokemon comes in (``entering``), one that does nothing now is used up all the same."""
    idle = ignores_item(b, i, s)
    if held(b, i, s) != I.whiteherb or (idle and not entering):
        return
    low = bool(False)
    for stat in range(7):
        low = low or b[0].boosts[s, stat, i] < 0
    if low:
        if use_item(b, i, s) and not idle:
            lift_stages(b, i, s)
            say(b, i, T.restored, s)


@wp.func
def lift_stages(b: Batch, i: int, s: int):
    for stat in range(7):
        b[0].boosts[s, stat, i] = wp.max(b[0].boosts[s, stat, i], 0)


# Volatiles


@wp.func
def charging(row: int) -> int:
    """The volatile of a two-turn move while it charges"""
    if row == M.fly:
        return V.fly
    if row == M.bounce:
        return V.bounce
    if row == M.dig:
        return V.dig
    if row == M.dive:
        return V.dive
    if row == M.shadowforce:
        return V.shadowforce
    if row == M.skullbash:
        return V.skullbash
    if row == M.razorwind:
        return V.razorwind
    if row == M.skyattack:
        return V.skyattack
    if row == M.phantomforce:
        return V.phantomforce
    if row == M.skydrop:
        return V.skydrop
    if row == M.geomancy:
        return V.geomancy
    if row == M.freezeshock:
        return V.freezeshock
    if row == M.iceburn:
        return V.iceburn
    if row == M.meteorbeam:
        return V.meteorbeam
    if row == M.electroshot:
        return V.electroshot
    if row == M.solarblade:
        return V.solarblade
    return V.solarbeam


@wp.func(inline=False)
def stop_charging(b: Batch, i: int, s: int):
    """The End of ``twoturnmove``"""
    if has(b, i, s, V.twoturnmove):
        drop(b, i, s, charging(data(b, i, s, V.twoturnmove)))
        drop(b, i, s, V.twoturnmove)


@wp.func
def swap_power_trick(b: Batch, i: int, s: int):
    attack = b[0].stat[s, ATK, i] + 0
    b[0].stat[s, ATK, i] = b[0].stat[s, DEF, i]
    b[0].stat[s, DEF, i] = attack


@wp.func
def opposite(b: Batch, i: int, s: int, t: int) -> bool:
    """Whether two Pokemon are of opposite gender"""
    return gender(b, i, s) + gender(b, i, t) == 3


@wp.func
def attract(b: Batch, i: int, s: int, source: int, effect: int) -> int:
    """Infatuate side ``s``; its Destiny Knot infatuates the other"""
    if hp(b, i, s) == 0 or has(b, i, s, V.attract):
        return FALSE
    if condition_immune(b, i, s, V.attract):
        return FALSE
    if veiled(b, i, s, V.attract, effect):
        return NULL
    if not opposite(b, i, s, source):
        return FALSE
    put(b, i, s, V.attract, 0)
    b[0].by[s, V.attract - CB, i] = active(b, i, source)
    if has_item(b, i, s, I.destinyknot) and source != s and not has(b, i, source, V.attract) and hp(b, i, source) > 0:
        if not condition_immune(b, i, source, V.attract):
            put(b, i, source, V.attract, 0)
            b[0].by[source, V.attract - CB, i] = active(b, i, s)
            say(b, i, T.start, source, what=V.attract, by=s, cause=I.destinyknot)
    if effect == A.cutecharm:
        say(b, i, T.start, s, what=V.attract, by=source, cause=effect)
    else:
        say(b, i, T.start, s, what=V.attract)
    return TRUE


@wp.func
def stockpile(b: Batch, i: int, s: int):
    """Raise both defenses. ``extra`` counts the raises that worked: Def, and SpD in sixteens."""
    c = V.stockpile - CB
    defense = b[0].boosts[s, DEF, i] + 0
    special = b[0].boosts[s, SPD, i] + 0
    change = Stages()
    change[DEF] = 1
    change[SPD] = 1
    boost(b, i, s, change, s, V.stockpile, False)
    b[0].extra[s, c, i] = b[0].extra[s, c, i] + int(b[0].boosts[s, DEF, i] != defense) + 16 * int(b[0].boosts[s, SPD, i] != special)


@wp.func
def cancel_move(b: Batch, i: int, s: int) -> bool:
    """``cancelMove``"""
    k = will_move(b, i, s)
    if k < 0:
        return False
    remove_action(b, i, k)
    return True


@wp.func
def bring_down(b: Batch, i: int, s: int):
    """Gravity and Smack Down end Fly and Bounce."""
    drop(b, i, s, V.bounce)
    drop(b, i, s, V.fly)
    cancel_move(b, i, s)
    stop_charging(b, i, s)


@wp.func
def lighten(b: Batch, i: int, s: int):
    """Autotomize takes 100 kg off"""
    if b[0].gen > 5:
        b[0].weight[s, i] = wp.max(b[0].weight[s, i] - 1000, 1)
    say(b, i, T.start, s, what=V.autotomize)


@wp.func
def smacks_down(b: Batch, i: int, s: int) -> bool:
    """The Start of ``smackdown``: whether there is something to bring down"""
    applies = has_type(b, i, s, b[0].flying) or has_ability(b, i, s, A.levitate)
    if has_item(b, i, s, I.ironball) or has(b, i, s, V.ingrain) or has(b, i, 0, V.gravity):
        applies = False
    if has(b, i, s, V.fly) or has(b, i, s, V.bounce):
        applies = True
        bring_down(b, i, s)
    if has(b, i, s, V.magnetrise) or has(b, i, s, V.telekinesis):
        applies = True
        drop(b, i, s, V.magnetrise)
        drop(b, i, s, V.telekinesis)
    return applies


@wp.func
def restart_volatile(b: Batch, i: int, s: int, volatile: int, source: int, effect: int) -> int:
    """Adding a volatile that is there already"""
    c = volatile - CB
    if volatile == V.lockedmove and b[0].gen < 3:
        return FALSE
    if volatile == V.lockedmove:
        if b[0].extra[s, c, i] >= 2:
            b[0].turns[s, c, i] = 2
        return TRUE
    if volatile == V.stall:
        if b[0].gen < 3:
            b[0].data[s, c, i] = b[0].data[s, c, i] // 2
        else:
            b[0].data[s, c, i] = wp.where(b[0].gen < 6, wp.min(b[0].data[s, c, i] * 2, wp.where(b[0].gen < 5, 8, 256)),
                wp.min(b[0].data[s, c, i] * 3, 729))
        b[0].turns[s, c, i] = 2
        return TRUE
    if volatile == V.furycutter:
        b[0].data[s, c, i] = wp.min(b[0].data[s, c, i] * 2, wp.where(b[0].gen < 5, 16, wp.where(b[0].gen == 5, 8, 4)))
        b[0].turns[s, c, i] = 2
        return TRUE
    if volatile == V.minimize or volatile == V.defensecurl:
        return NULL
    if volatile == V.charge:
        if effect == A.electromorphosis or effect == A.windpower:
            say(b, i, T.charged, s, value=mv(b, i, C.row), cause=effect)
        else:
            say(b, i, T.start, s, what=volatile)
        return TRUE
    if volatile == V.healblock:
        if effect == FX.move + M.psychicnoise:
            return UNDEF
        say(b, i, T.fail_heal_block, s)
        if b[0].result[source, i] == 0:
            b[0].result[source, i] = FALSE
        return TRUE
    if volatile == V.gmaxchistrike:
        if b[0].data[s, c, i] >= 3:
            return FALSE
        b[0].data[s, c, i] = b[0].data[s, c, i] + 1
        say(b, i, T.start, s, what=volatile)
        return TRUE
    if volatile == V.powertrick:
        swap_power_trick(b, i, s)
        end(b, i, s, volatile)
        return TRUE
    if volatile == V.laserfocus:
        b[0].turns[s, c, i] = 2
        say(b, i, T.start, s, what=volatile)
        return TRUE
    if volatile == V.autotomize:
        if b[0].species_table[b[0].forme[s, i], 3] - 1000 * b[0].data[s, c, i] > 1:
            b[0].data[s, c, i] = b[0].data[s, c, i] + 1
            lighten(b, i, s)
        return TRUE
    if volatile == V.smackdown:
        if has(b, i, s, V.fly) or has(b, i, s, V.bounce):
            bring_down(b, i, s)
            say(b, i, T.start, s, what=volatile)
        return TRUE
    if volatile == V.stockpile:
        if b[0].data[s, c, i] >= 3:
            return FALSE
        b[0].data[s, c, i] = b[0].data[s, c, i] + 1
        say(b, i, T.start, s, what=volatile, value=b[0].data[s, c, i])
        if b[0].gen > 3:
            stockpile(b, i, s)
        return TRUE
    return FALSE


@wp.func
def terrain_move(b: Batch, terrain: int) -> int:
    """The effect of the move that makes this terrain"""
    if terrain == V.electricterrain:
        return FX.move + M.electricterrain
    if terrain == V.grassyterrain:
        return FX.move + M.grassyterrain
    return FX.move + wp.where(terrain == V.mistyterrain, M.mistyterrain, M.psychicterrain)


@wp.func
def safeguarded(b: Batch, i: int, s: int, volatile: int, source: int, effect: int) -> bool:
    """Safeguard against confusion and Yawn"""
    if not (volatile == V.confusion or volatile == V.yawn) or not has(b, i, s, V.safeguard) or source < 0 or source == s or effect < FX.move:
        return False
    if b[0].gen > 4 and infiltrates(b, i):
        return False
    if main_effect(b, i):
        say(b, i, T.active, s, what=FX.move + M.safeguard)
    return True


@wp.func
def veiled(b: Batch, i: int, s: int, volatile: int, effect: int) -> bool:
    """Aroma Veil, Sweet Veil and Flower Veil against volatiles"""
    ability = b[0].ability[s, i]
    stops = False
    if ability == A.aromaveil:
        stops = volatile == V.attract or volatile == V.disable or volatile == V.encore or volatile == V.healblock or volatile == V.taunt or volatile == V.torment
    elif ability == A.sweetveil:
        stops = volatile == V.yawn
    elif ability == A.flowerveil:
        stops = volatile == V.yawn and has_type(b, i, s, b[0].grass)
    if not stops or skipped(b, i, ability, s):
        return False
    if ability != A.aromaveil or (is_move(effect) and not nameless(b, i)):
        say(b, i, T.block, s, what=ability, by=s)
    return True


@wp.func
def volatile_refused(b: Batch, i: int, s: int, volatile: int, source: int, effect: int) -> bool:
    """The ``TryAddVolatile`` event"""
    if volatile == V.flinch and (has(b, i, s, V.focuspunch) or has(b, i, s, V.dynamax)):
        return True
    ability = b[0].ability[s, i]
    refuses = False
    if volatile == V.flinch:
        refuses = ability == A.innerfocus
    elif volatile == V.confusion:
        refuses = ability == A.owntempo
    elif volatile == V.yawn:
        refuses = ability == A.purifyingsalt or ability == A.insomnia or ability == A.vitalspirit or (
            ability == A.shieldsdown and b[0].forme[s, i] == S.miniormeteor and b[0].transformed[s, i] == 0) or (ability == A.leafguard
            and sky_for(b, i, s) == V.sunnyday)
    if refuses:
        if not skipped(b, i, ability, s):
            if volatile == V.yawn:
                say(b, i, T.immune, s, cause=ability)
            return True
    if veiled(b, i, s, volatile, effect):
        return True
    terrain = b[0].terrain[i] + 0
    if terrain != 0:
        if (terrain == V.electricterrain and volatile == V.yawn) or (terrain == V.mistyterrain and volatile == V.confusion and b[0].gen > 6):
            if on_terrain(b, i, s):
                if volatile == V.yawn or (is_move(effect) and main_effect(b, i)):
                    say(b, i, T.active, s, what=terrain_move(b, terrain))
                return True
    return safeguarded(b, i, s, volatile, source, effect)


@wp.func
def slot_type(b: Batch, i: int, s: int, row: int) -> int:
    """The type in the name of a move slot, or -1: only Transform calls Hidden Power by its type"""
    if row == M.hiddenpower and b[0].transformed[s, i] != 0:
        return b[0].hidden_type_now[s, i]
    return -1


@wp.func(inline=False)
def add_volatile(b: Batch, i: int, s: int, volatile: int, source: int, effect: int) -> int:
    """``addVolatile`` with the condition's Start"""
    if hp(b, i, s) == 0:
        return FALSE
    if volatile == V.attract:
        return attract(b, i, s, source, effect)
    if has(b, i, s, volatile):
        return restart_volatile(b, i, s, volatile, source, effect)
    if condition_immune(b, i, s, volatile):
        return FALSE
    if volatile_refused(b, i, s, volatile, source, effect):
        return NULL
    c = volatile - CB
    turns = b[0].duration[c]
    if volatile == V.partiallytrapped:
        turns = 6
        if b[0].gen > 4:
            turns = 8
            if not has_item(b, i, source, I.gripclaw):
                turns = 5 + roll(b, i, 2)
        elif not has_item(b, i, source, I.gripclaw):
            turns = 3 + roll(b, i, wp.where(b[0].gen < 3, 3, 4))
    elif volatile == V.bide and b[0].gen < 3:
        turns = 3 + roll(b, i, 2)
    elif volatile == V.lockedmove and b[0].gen < 3:
        turns = 2 + roll(b, i, 2)
    elif volatile == V.disable:
        if b[0].gen > 4:
            turns = 5 - int(will_move(b, i, s) >= 0 or (b[0].moving[i] != 0 and b[0].user[i] == s and b[0].external_now[i] == 0))
        else:
            turns = wp.where(b[0].gen < 4, 2, 4) + roll(b, i, 4)
            if will_move(b, i, s) < 0:
                turns += 1
        k = find_move(b, i, s, b[0].last_move[s, i])
        if b[0].last_move[s, i] < 0 or (k < 0 and b[0].gen < 5):
            return FALSE
        if k >= 0:
            if b[0].slot_pp[s, k, i] == 0:
                return FALSE
    elif volatile == V.encore:
        if b[0].gen < 5:
            turns = wp.where(b[0].gen < 4, 3, 4)
            turns += roll(b, i, wp.where(b[0].gen < 4, 4, 5))
        elif will_move(b, i, s) < 0:
            turns += 1
        row = wp.where(b[0].gen < 3, b[0].last_encore[s, i], b[0].last_move[s, i])
        k = find_move(b, i, s, row)
        if row < 0 or k < 0 or (b[0].last_powered[s, i] & IS_Z) != 0 or has(b, i, s, V.dynamax):
            return FALSE
        if b[0].slot_pp[s, k, i] <= 0 or b[0].move[row, C.failencore] != 0:
            return FALSE
    elif volatile == V.taunt:
        if b[0].gen == 4:
            turns = 3 + roll(b, i, 3)
        elif b[0].gen > 4 and b[0].active_turns[s, i] != 0 and will_move(b, i, s) < 0:
            turns += 1
    elif volatile == V.torment:
        if has(b, i, s, V.dynamax):
            return FALSE
        if effect == FX.move + M.gmaxmeltdown:
            turns = 3
    elif volatile == V.uproar:
        if b[0].gen < 5:
            turns = wp.where(b[0].gen == 3, 2, 3) + roll(b, i, 4)
    elif volatile == V.roost or volatile == V.tarshot:
        if tera_of(b, i, s) != 0:
            if volatile == V.roost and tera_of(b, i, s) == 1 + b[0].flying:
                hint(b, i, HINT.roost, 0)
            return FALSE
    elif volatile == V.nightmare:
        if status(b, i, s) != SLP and not has_ability(b, i, s, A.comatose):
            return FALSE
    elif volatile == V.magnetrise and b[0].gen < 5:
        if has(b, i, s, V.ingrain) or b[0].ability[s, i] == A.levitate:
            return FALSE
    elif volatile == V.choicelock:
        if b[0].gen < 5:
            if b[0].last_move[s, i] < 0:
                return FALSE
        elif mv(b, i, C.row) < 0 or mv(b, i, C.bounced) != 0 or mv(b, i, C.caller) == M.snatch:
            return FALSE
    elif volatile == V.healblock and effect == FX.move + M.psychicnoise:
        turns = 2
    elif volatile == V.smackdown:
        if not smacks_down(b, i, s):
            return FALSE
    elif volatile == V.telekinesis:
        number = b[0].species_table[b[0].species[s, active(b, i, s), i], 0]
        if number == 50 or number == 51 or number == 769 or number == 770 or b[0].species[s, active(b, i, s), i] == S.gengarmega:
            say(b, i, T.immune, s)
            return NULL
        if has(b, i, s, V.smackdown) or has(b, i, s, V.ingrain):
            return FALSE
    put(b, i, s, volatile, turns)
    if source >= 0:
        b[0].by[s, c, i] = active(b, i, source)
    if volatile == V.partiallytrapped:
        b[0].data[s, c, i] = effect - FX.move
        b[0].extra[s, c, i] = wp.where(b[0].gen < 6, 16, 8)
        if has_item(b, i, source, I.bindingband):
            b[0].extra[s, c, i] = wp.where(b[0].gen < 6, 8, 6)
    elif volatile == V.stockpile or volatile == V.gmaxchistrike:
        b[0].data[s, c, i] = 1
    elif volatile == V.autotomize:
        b[0].data[s, c, i] = int(b[0].species_table[b[0].forme[s, i], 3] > 1)
        if b[0].data[s, c, i] != 0:
            lighten(b, i, s)
    elif volatile == V.disable or volatile == V.encore or volatile == V.choicelock:
        b[0].data[s, c, i] = b[0].last_move[s, i]
        if volatile == V.encore and b[0].gen < 3:
            b[0].data[s, c, i] = b[0].last_encore[s, i]
        if volatile == V.choicelock and b[0].gen > 4:
            b[0].data[s, c, i] = b[0].mv[C.row, i]
    if volatile == V.charge and (effect == A.electromorphosis or effect == A.windpower):
        say(b, i, T.charged, s, value=mv(b, i, C.row), cause=effect)
    elif volatile == V.disable and effect == A.cursedbody:
        say(b, i, T.start_cursed, s, by=source, value=b[0].data[s, c, i], cause=1 + slot_type(b, i, s, b[0].last_move[s, i]))
    elif (b[0].announced[c] & 1) != 0 and volatile != V.autotomize:
        write(b, i, wp.where(volatile == V.disable, T.start_disable, T.start), ref(b, i, s), volatile,
              wp.where(volatile == V.disable, slot_type(b, i, s, b[0].last_move[s, i]), ref(b, i, wp.max(source, 0))), b[0].data[s, c, i], effect)
    if volatile == V.confusion:
        least = wp.where(effect == FX.move + M.axekick, 3, 2)
        if effect == I.berserkgene:
            b[0].data[s, c, i] = 256
        else:
            b[0].data[s, c, i] = least + roll(b, i, 6 - least)
    elif volatile == V.encore:
        if b[0].gen < 5 and b[0].data[s, c, i] == M.pursuit and not has(b, i, s, V.pursuit):
            condition_immune(b, i, s, V.pursuit)
            put(b, i, s, V.pursuit, 1)
    elif volatile == V.lockedmove:
        if b[0].gen > 2:
            b[0].extra[s, c, i] = 2 + roll(b, i, 2)
        b[0].data[s, c, i] = effect - FX.move
    elif volatile == V.stall:
        b[0].data[s, c, i] = wp.where(b[0].gen < 3, 127, wp.where(b[0].gen < 6, 2, 3))
    elif volatile == V.furycutter:
        b[0].data[s, c, i] = 1
    elif volatile == V.substitute:
        b[0].data[s, c, i] = 100 * (max_hp(b, i, s) // 4)  # hundredths, because Psywave and Metal Burst take fractions
        if has(b, i, s, V.partiallytrapped):
            drop(b, i, s, V.partiallytrapped)
            say(b, i, T.trap_end, s, value=data(b, i, s, V.partiallytrapped))
    elif volatile == V.powertrick:
        swap_power_trick(b, i, s)
    elif volatile == V.stockpile and b[0].gen > 3:
        stockpile(b, i, s)
    elif volatile == V.gastroacid:
        end_ability(b, i, s)
    elif volatile == V.counter or volatile == V.mirrorcoat:
        b[0].data[s, c, i] = -1
    return TRUE


@wp.func(inline=False)
def end_stockpile(b: Batch, i: int, s: int):
    if has(b, i, s, V.stockpile) and b[0].gen == 3:
        end(b, i, s, V.stockpile)
    elif has(b, i, s, V.stockpile) and hp(b, i, s) > 0:
        layers = data(b, i, s, V.stockpile)
        defense = int(layers)
        special = int(layers)
        if b[0].gen > 6:
            defense = b[0].extra[s, V.stockpile - CB, i] % 16
            special = b[0].extra[s, V.stockpile - CB, i] // 16
        if defense + special > 0:
            change = Stages()
            change[DEF] = -defense
            change[SPD] = -special
            boost(b, i, s, change, s, V.stockpile, False)
        end(b, i, s, V.stockpile)
        if defense != layers or special != layers:
            hint(b, i, HINT.stockpile, 0)


@wp.func
def set_item(b: Batch, i: int, s: int, item: int) -> bool:
    """``setItem`` with the item's Start"""
    if hp(b, i, s) == 0 or b[0].in_play[s, i] == 0:
        return False
    b[0].item[s, active(b, i, s), i] = item
    b[0].clock[i] = b[0].clock[i] + 1
    b[0].item_order[s, i] = b[0].clock[i]
    b[0].item_data[s, i] = 0
    forget_gains(b, i, s, 1)
    start_item(b, i, s)
    return True


@wp.func
def start_item(b: Batch, i: int, s: int):
    item = held(b, i, s)
    if b[0].gen > 4 and item != 0:
        idle = ignores_item(b, i, s)
        if item == I.airballoon:
            if not idle and not has(b, i, 0, V.gravity):
                say(b, i, T.got, s, what=item)
        elif item == I.roomservice:
            if not idle and has(b, i, 0, V.trickroom):
                use_item(b, i, s)
        elif item == I.utilityumbrella:
            if idle:
                umbrella(b, i, s)
        elif item == I.boosterenergy:
            b[0].item_data[s, i] = 1
            energize(b, i, s)
        elif not idle:
            plant_seed(b, i, s)
    if b[0].gen > 4 and b[0].item_table[held(b, i, s), IC.choice] != 0:
        drop(b, i, s, V.choicelock)
    if held(b, i, s) == I.metronome:
        add_volatile(b, i, s, V.metronome, s, I.metronome)
    white_herb(b, i, s, True)


@wp.func
def restore_pp(b: Batch, i: int, s: int):
    """Leppa Berry"""
    chosen = int(-1)
    for k in range(MOVES):
        if chosen < 0 and b[0].slot_move[s, k, i] >= 0 and b[0].slot_pp[s, k, i] == 0:
            chosen = k
    for k in range(MOVES):
        if chosen < 0 and b[0].slot_move[s, k, i] >= 0:
            if b[0].slot_pp[s, k, i] < most_pp(b, i, s, k):
                chosen = k
    if chosen >= 0:
        write(b, i, T.leppa, ref(b, i, s), 0, slot_type(b, i, s, b[0].slot_move[s, chosen, i]), b[0].slot_move[s, chosen, i], 0)
        set_pp(b, i, s, chosen, wp.min(b[0].slot_pp[s, chosen, i] + wp.where(has_ability(b, i, s, A.ripen), 20, 10), most_pp(b, i, s, chosen)))


@wp.func
def spent_slot(b: Batch, i: int, s: int) -> int:
    """The slot that Mystery Berry fills up: that of the last move, if it has no PP left"""
    k = find_move(b, i, s, b[0].last_move[s, i])
    if b[0].last_move[s, i] < 0 or k < 0:
        return -1
    if b[0].slot_pp[s, k, i] != 0:
        return -1
    return k


@wp.func(inline=False)
def eat_effect(b: Batch, i: int, s: int, item: int, source: int):
    """The item's ``Eat`` on side ``s``, who need not be its holder"""
    heals = b[0].item_table[item, IC.heals]
    pinch = b[0].item_table[item, IC.pinch]
    cures = b[0].item_table[item, IC.cures]
    if heals != 0:
        amount = -heals
        if heals > 0:
            amount = base_max_hp(b, i, s) // heals
        heal_from(b, i, s, amount, source, item)
        dislikes = b[0].item_table[item, IC.dislikes]
        if dislikes != 0 and b[0].lowered[s, active(b, i, s), i] == dislikes:
            add_volatile(b, i, s, V.confusion, s, item)
    elif pinch != 0:
        boost_one(b, i, s, pinch - 1, 1, s, item)
    elif item == I.keeberry or item == I.marangaberry:
        boost_one(b, i, s, wp.where(item == I.keeberry, DEF, SPD), 1, s, item)
    elif cures != 0:
        if ((cures >> status(b, i, s)) & 1) != 0:
            cure_status(b, i, s)
    elif item == I.lumberry or item == I.miracleberry:
        cure_status(b, i, s)
        remove(b, i, s, V.confusion)
    elif item == I.mysteryberry:
        slot = spent_slot(b, i, s)
        if slot >= 0:
            set_pp(b, i, s, slot, wp.min(5, most_pp(b, i, s, slot)))
            write(b, i, T.leppa, ref(b, i, s), 0, slot_type(b, i, s, b[0].slot_move[s, slot, i]), b[0].slot_move[s, slot, i], 0)
    elif item == I.persimberry or item == I.bitterberry:
        remove(b, i, s, V.confusion)
    elif item == I.leppaberry:
        restore_pp(b, i, s)
    elif item == I.lansatberry:
        add_volatile(b, i, s, V.focusenergy, s, item)
    elif item == I.micleberry:
        add_volatile(b, i, s, V.micleberry, s, item)
    elif item == I.starfberry:
        count = int(0)
        for stat in range(5):
            count += int(b[0].boosts[s, stat, i] < 6)
        if count > 0:
            pick = int(roll(b, i, count))
            chosen = int(-1)
            for stat in range(5):
                if b[0].boosts[s, stat, i] < 6:
                    if pick == 0:
                        chosen = stat
                    pick -= 1
            boost_one(b, i, s, chosen, 2, s, item)


@wp.func(inline=False)
def eaten(b: Batch, i: int, s: int, item: int, source: int, stolen: bool):
    """The ``EatItem`` event"""
    if b[0].gen < 6 or ignores_ability(b, i, s):
        return
    ability = b[0].ability[s, i]
    if ability == A.cheekpouch:
        heal_from(b, i, s, base_max_hp(b, i, s) // 3, source, ability)
    elif ability == A.cudchew and is_berry(b, item) and not stolen:
        b[0].ability_data[s, i] = 4 * item + 2 - int(b[0].queue_length[i] == 0)
    elif ability == A.ripen:
        b[0].ability_data[s, i] = int(b[0].item_table[item, IC.resists] != b[0].no_type)


@wp.func(inline=False)
def may_eat(b: Batch, i: int, s: int, item: int) -> bool:
    """The ``TryEatItem`` event from Gen 5"""
    foe = 1 - s
    theirs = b[0].ability[foe, i]
    if (theirs == A.unnerve or theirs == A.asoneglastrier or theirs == A.asonespectrier) and hp(b, i, foe) > 0 and b[0].ability_data[foe, i] != 0:
        if not ignores_ability(b, i, foe):
            return False
    if (has_ability(b, i, s, A.berserk) or has_ability(b, i, s, A.angershell)) and b[0].ability_data[s, i] != 0:
        if b[0].item_table[item, IC.heals] != 0 or item == I.enigmaberry:
            return False
    if (b[0].item_table[item, IC.heals] != 0 or item == I.enigmaberry) and has(b, i, s, V.healblock):
        return False
    if has_ability(b, i, s, A.ripen):
        say(b, i, T.active, s, what=A.ripen)
    return True


@wp.func(inline=False)
def force_eat(b: Batch, i: int, s: int, source: int) -> bool:
    """``eatItem(true)``: without asking whether the Pokemon can"""
    item = held(b, i, s)
    if item == 0 or b[0].in_play[s, i] == 0:
        return False
    if hp(b, i, s) == 0 and item != I.jabocaberry and item != I.rowapberry:
        return False
    say(b, i, T.eaten, s, what=item)
    if not ignores_item(b, i, s):
        eat_effect(b, i, s, item, source)
    eaten(b, i, s, item, source, False)
    b[0].ate_berry[s, active(b, i, s), i] = 1
    after_use_item(b, i, s, item)
    return True


@wp.func
def eat_item(b: Batch, i: int, s: int, source: int = -1) -> bool:
    """``eatItem``. ``source`` is whoever the event that makes it eat is about, if not the eater."""
    item = held(b, i, s)
    if item == 0 or b[0].in_play[s, i] == 0:
        return False
    if hp(b, i, s) == 0 and item != I.jabocaberry and item != I.rowapberry:
        return False
    if b[0].gen > 4:
        if not may_eat(b, i, s, item):
            return False
    return force_eat(b, i, s, wp.where(source < 0, s, source))


# Statuses


@wp.func
def status_move(b: Batch, i: int, effect: int) -> bool:
    """Whether an effect is a move whose own purpose is a status, or, from Gen 5, Synchronize, which passes one on"""
    return (effect >= FX.move and mv(b, i, C.main_status) != 0) or (effect == A.synchronize and b[0].gen > 4)


@wp.func
def same_status(b: Batch, i: int, s: int, source: int, effect: int):
    """What ``setStatus`` tells about a Pokemon that has this status already"""
    if status_move(b, i, effect):
        new = mv(b, i, C.main_status)
        if effect == A.synchronize:
            new = status(b, i, source)
        if new == status(b, i, s):
            say(b, i, T.fail_status, s)
        else:
            fail(b, i, wp.max(source, 0))


@wp.func
def status_refused(b: Batch, i: int, s: int, new: int, source: int, effect: int) -> int:
    """The ``SetStatus`` event: TRUE if nothing refuses the status, else FALSE or NULL"""
    h = collect(b, i, EV.SetStatus, s, source)
    if h.n == 0:
        return TRUE
    h = sort(b, i, h)
    for k in range(h.n):
        handler = effect_of(h, k)
        if skipped(b, i, handler, holder_of(h, k)):
            continue
        if handler >= CB:
            touch(b, i, handler)
        if (handler == A.insomnia or handler == A.vitalspirit) and new == SLP or handler == A.limber and new == PAR or (
                handler == A.waterveil and new == BRN) or handler == A.immunity and (new == PSN or new == TOX):
            if status_move(b, i, effect):
                say(b, i, T.immune, s, cause=handler)
            return FALSE
        if handler == A.comatose or handler == A.purifyingsalt or (new == BRN and (handler == A.waterbubble or handler == A.thermalexchange)) or (
                handler == A.pastelveil and (new == PSN or new == TOX)):
            if status_move(b, i, effect):
                if prefix_of(h, k) == ALLY:
                    say(b, i, T.block, s, what=handler, by=s)
                else:
                    say(b, i, T.immune, s, cause=handler)
            return FALSE
        if handler == A.shieldsdown:
            if b[0].forme[s, i] == S.miniormeteor and b[0].transformed[s, i] == 0:
                if status_move(b, i, effect):
                    say(b, i, T.immune, s, cause=handler)
                return FALSE
            continue
        if handler == A.sweetveil and new == SLP:
            say(b, i, T.block, s, what=handler, by=s)
            return NULL
        if handler == A.flowerveil and source >= 0 and source != s and effect != 0 and effect != V.yawn:
            if has_type(b, i, s, b[0].grass):
                if is_move(effect) and main_effect(b, i):
                    say(b, i, T.block, s, what=handler, by=s)
                return NULL
        if handler == A.leafguard and (effect != FX.move + M.rest or b[0].gen > 4) and sky_for(b, i, s) == V.sunnyday:
            if b[0].gen > 4 and status_move(b, i, effect):
                say(b, i, T.immune, s, cause=handler)
            return FALSE
        if handler == A.magicguard and effect == V.toxicspikes:
            return FALSE
        if handler == V.safeguard and b[0].gen > 4 and effect >= FX.move and infiltrates(b, i):
            continue
        if handler == V.safeguard and effect != 0 and source >= 0 and source != s and effect != V.yawn:
            if effect == A.synchronize or (effect >= FX.move and main_effect(b, i)):
                say(b, i, T.active, s, what=FX.move + M.safeguard)
            return NULL
        if (handler == V.electricterrain and new == SLP) or handler == V.mistyterrain:
            if on_terrain(b, i, s):
                tells = effect == V.yawn or effect == A.synchronize
                if is_move(effect) and not tells:
                    tells = wp.where(handler == V.mistyterrain, mv(b, i, C.main_status) != 0, main_effect(b, i))
                if tells:
                    say(b, i, T.active, s, what=terrain_move(b, handler))
                return FALSE
        if handler == V.uproar and new == SLP:
            say(b, i, wp.where(holder_of(h, k) == s, T.fail_own_uproar, T.fail_uproar), s)
            return NULL
    return TRUE


@wp.func
def thaw_shaymin(b: Batch, i: int, s: int):
    """Freezing turns Sky Forme Shaymin back into Land Forme for good."""
    slot = active(b, i, s)
    end_ability(b, i, s)
    b[0].species[s, slot, i] = S.shaymin
    set_forme(b, i, s, S.shaymin)
    see_tera(b, i, s)
    b[0].base_ability[s, slot, i] = A.naturalcure
    b[0].ability[s, i] = A.naturalcure
    b[0].ability_data[s, i] = 0
    say(b, i, T.details, s, what=tera_of(b, i, s), value=seen_species(b, i, s, S.shaymin))
    say(b, i, T.forme, s, value=S.shaymin)


@wp.func
def sleep_turns(b: Batch, i: int) -> int:
    if b[0].gen == 1:
        return 1 + roll(b, i, 7)
    return 2 + roll(b, i, wp.where(b[0].gen < 3, 6, wp.where(b[0].gen < 5, 4, 3)))


@wp.func(inline=False)
def begin_status(b: Batch, i: int, s: int, new: int, source: int, effect: int) -> int:
    """``setStatus`` up to its ``AfterSetStatus`` event"""
    slot = active(b, i, s)
    if b[0].hp[s, slot, i] == 0 or b[0].in_play[s, i] == 0:
        return FALSE
    if b[0].status[s, slot, i] == new:
        same_status(b, i, s, source, effect)
        return FALSE
    corrodes = b[0].gen > 6 and (new == PSN or new == TOX) and has_ability(b, i, wp.where(source < 0, s, source), A.corrosion)
    if not corrodes and condition_immune(b, i, s, CB + new - 1):
        if status_move(b, i, effect):
            say(b, i, T.immune, s)
        return FALSE
    allowed = status_refused(b, i, s, new, source, effect)
    if allowed != TRUE:
        return allowed
    b[0].status[s, slot, i] = new
    b[0].carried[s, slot, i] = 0
    b[0].status_time[s, slot, i] = 0
    say(b, i, T.status, s, by=source, cause=wp.where(effect == FX.move + M.direclaw or effect == FX.move + M.gmaxbefuddle, 0, effect))
    if new == SLP:
        b[0].status_time[s, slot, i] = sleep_turns(b, i)
        b[0].sleep_time[s, slot, i] = wp.where(b[0].gen < 4, 0, b[0].status_time[s, slot, i])
        if has(b, i, s, V.nightmare):
            drop(b, i, s, V.nightmare)
            say(b, i, T.nightmare_end, s)
    if new == TOX and b[0].gen < 3:
        put(b, i, s, V.residualdmg, 0)
    if new == FRZ and b[0].forme[s, i] == S.shayminsky and b[0].species[s, slot, i] == S.shayminsky:
        thaw_shaymin(b, i, s)
    return TRUE


@wp.func
def after_status(b: Batch, i: int, s: int, new: int):
    """``AfterSetStatus``: Bide stops in Gen 4. Lum Berry comes last, after Synchronize."""
    if b[0].gen == 4 and (new == SLP or new == FRZ) and has(b, i, s, V.bide):
        remove(b, i, s, V.bide)
    if b[0].ability[0, i] == A.poisonpuppeteer and b[0].ability[1, i] == A.poisonpuppeteer and b[0].speed[0, i] == b[0].speed[1, i]:
        if hp(b, i, 0) > 0 and hp(b, i, 1) > 0:
            roll(b, i, 2)  # both have a handler


@wp.func(inline=False)
def lum_berry(b: Batch, i: int, s: int):
    if held(b, i, s) == I.lumberry and not ignores_item(b, i, s):
        eat_item(b, i, s)


@wp.func
def puppeteer(b: Batch, i: int, s: int, new: int, source: int, effect: int):
    """Poison Puppeteer confuses whom Pecharunt's moves poison"""
    if source >= 0 and source != s and is_move(effect) and (new == PSN or new == TOX):
        if has_ability(b, i, source, A.poisonpuppeteer) and b[0].species[source, active(b, i, source), i] == S.pecharunt:
            add_volatile(b, i, s, V.confusion, source, A.poisonpuppeteer)


@wp.func(inline=False)
def set_status(b: Batch, i: int, s: int, new: int, source: int, effect: int) -> int:
    """``setStatus``, whatever the Pokemon's status was"""
    result = begin_status(b, i, s, new, source, effect)
    if result != TRUE:
        return result
    after_status(b, i, s, new)
    late = False  # whether Synchronize comes before Poison Puppeteer
    if has_ability(b, i, 1 - s, A.poisonpuppeteer) and has_ability(b, i, s, A.synchronize) and not suppressed(b, i, s, A.synchronize):
        late = b[0].speed[s, i] > b[0].speed[1 - s, i]
        if b[0].speed[s, i] == b[0].speed[1 - s, i]:
            late = roll(b, i, 2) == 0
    if not late:
        puppeteer(b, i, s, new, source, effect)
    passes_on = source >= 0 and source != s and effect != V.toxicspikes and new != SLP and new != FRZ
    if passes_on and has_ability(b, i, s, A.synchronize) and not suppressed(b, i, s, A.synchronize):
        back = new
        if b[0].gen > 4:
            say(b, i, T.active, s, what=A.synchronize)
            if status(b, i, source) != 0 and hp(b, i, source) > 0 and b[0].in_play[source, i] != 0:
                same_status(b, i, source, s, A.synchronize)
        elif new == TOX:
            back = PSN
        if status(b, i, source) == 0:
            if begin_status(b, i, source, back, s, A.synchronize) == TRUE:
                after_status(b, i, source, back)
                if b[0].gen > 4 and has_ability(b, i, source, A.synchronize) and not suppressed(b, i, source, A.synchronize):  # and back again
                    say(b, i, T.active, source, what=A.synchronize)
                    if hp(b, i, s) > 0 and b[0].in_play[s, i] != 0:
                        same_status(b, i, s, source, A.synchronize)
                lum_berry(b, i, source)
    if late:
        puppeteer(b, i, s, new, source, effect)
    lum_berry(b, i, s)
    return TRUE


@wp.func
def try_status(b: Batch, i: int, s: int, new: int, source: int, effect: int) -> int:
    """``trySetStatus``: fails on a Pokemon that has a status"""
    if status(b, i, s) != 0:
        if hp(b, i, s) > 0 and b[0].in_play[s, i] != 0:
            same_status(b, i, s, source, effect)
        return FALSE
    return set_status(b, i, s, new, source, effect)


# Abilities


@wp.func
def forewarn(b: Batch, i: int, s: int):
    """Tell one of the foe's strongest moves"""
    foe = 1 - s
    if hp(b, i, foe) == 0:
        return
    best = int(1)
    count = int(0)
    ties = wp.vec4i()
    for k in range(MOVES):
        row = b[0].slot_move[foe, k, i]
        if row < 0:
            continue
        power = b[0].move[row, C.power] + 0
        if b[0].move[row, C.ohko] != 0:
            power = wp.where(b[0].gen < 5, 160, 150)
        if power == 1 and b[0].gen > 4:
            power = 80
        if row == M.counter or row == M.metalburst or row == M.mirrorcoat:
            power = 120
        if power == 0 and b[0].move[row, C.category] != 2:
            power = 80
        if power > best:
            best = power
            count = 0
        if power == best:
            ties[count] = row
            count += 1
    if count > 0:
        told = ties[roll(b, i, count)]
        if b[0].gen < 5:
            say(b, i, T.active_move, s, what=A.forewarn, value=told)
        else:
            say(b, i, T.warned, s, what=A.forewarn, by=foe, value=told)


@wp.func
def anticipates(b: Batch, i: int, s: int) -> bool:
    """Anticipation: whether the foe has a move that knocks out at once or is super effective"""
    foe = 1 - s
    if hp(b, i, foe) == 0:
        return False
    for k in range(MOVES):
        row = b[0].slot_move[foe, k, i]
        if row >= 0:
            kind = b[0].move[row, C.type] + 0
            if row == M.hiddenpower and b[0].gen > 5:
                kind = b[0].hidden_type_now[foe, i]
            immune = b[0].immune[kind, type_of(b, i, s, 0)] + b[0].immune[kind, type_of(b, i, s, 1)] + b[0].immune[kind, type_of(b, i, s, 2)] > 0
            if b[0].move[row, C.category] != 2 and (b[0].move[row, C.ohko] != 0 or (effectiveness(b, i, s, kind) > 0 and not immune)):
                return True
    return False


@wp.func(inline=False)
def change_shape(b: Batch, i: int, s: int, ability: int):
    """Schooling and Shields Down look at the HP."""
    slot = active(b, i, s)
    number = base_number(b, i, s)
    if b[0].transformed[s, i] != 0:
        return
    now = b[0].forme[s, i] + 0
    if ability == A.schooling and number == 746 and b[0].level[s, slot, i] >= 20:
        schools = 4 * hp(b, i, s) > max_hp(b, i, s)
        if schools and now == S.wishiwashi:
            change_forme(b, i, s, S.wishiwashischool, T.forme_by, ability)
        elif not schools and now == S.wishiwashischool:
            change_forme(b, i, s, S.wishiwashi, T.forme_by, ability)
    elif ability == A.shieldsdown and number == 774:
        shielded = 2 * hp(b, i, s) > max_hp(b, i, s)
        meteor = b[0].species_table[now, 11] != 0
        if shielded and not meteor:
            change_forme(b, i, s, S.miniormeteor, T.forme_by, ability)
        elif not shielded and meteor:
            change_forme(b, i, s, b[0].start_species[s, slot, i], T.forme_by, ability)


@wp.func(inline=False)
def begin_ability(b: Batch, i: int, s: int):
    """The ability's ``Start``, without Trace"""
    ATK; DEF; SPA; SPD; PSN; TOX; EVASION; TRUE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if ignores_ability(b, i, s):
        return
    ability = b[0].ability[s, i]
    foe = 1 - s
    if ability == A.intimidate:
        if b[0].gen > 4:
            if hp(b, i, foe) > 0:
                say(b, i, T.ability_boost, s, what=ability)
                if has(b, i, foe, V.substitute):
                    say(b, i, T.immune, foe)
                else:
                    cut = Stages()
                    cut[ATK] = -1
                    boost(b, i, foe, cut, s, ability, True)
            return
        broken = has(b, i, foe, V.substitutebroken) and data(b, i, foe, V.substitutebroken) == M.uturn and b[0].gen == 4
        if hp(b, i, foe) == 0 or has(b, i, foe, V.substitute) or broken:
            hint(b, i, wp.where(b[0].gen == 3, HINT.doll, HINT.intimidate), 0)
        else:
            say(b, i, T.ability_boost, s, what=ability)
            change = Stages()
            change[ATK] = -1
            boost(b, i, foe, change, s, ability, True)
    elif ability == A.pressure and b[0].gen == 3:
        say(b, i, T.pressure, s)
    elif ability == A.pressure or ability == A.moldbreaker or ability == A.teravolt or ability == A.turboblaze:
        say(b, i, T.ability, s, what=ability)
    elif ability == A.aurabreak or ability == A.comatose:
        say(b, i, T.ability, s, what=ability)
    elif (ability == A.darkaura or ability == A.fairyaura or ability == A.swordofruin or ability == A.tabletsofruin or ability == A.vesselofruin
          or ability == A.beadsofruin):
        if not breaking(b, i, s):
            say(b, i, T.ability, s, what=ability)
    elif ability == A.unnerve or ability == A.asoneglastrier or ability == A.asonespectrier:
        if b[0].ability_data[s, i] == 0:
            if ability != A.unnerve:
                say(b, i, T.as_one, s)
            say(b, i, T.ability, s, what=A.unnerve)
            b[0].ability_data[s, i] = 1
    elif ability == A.iceface:
        freeze_face(b, i, s)
    elif ability == A.gorillatactics:
        b[0].ability_data[s, i] = 0  # when Neutralizing Gas ends
    elif ability == A.schooling or ability == A.shieldsdown:
        change_shape(b, i, s, ability)
    elif ability == A.intrepidsword or ability == A.dauntlessshield:
        bit = wp.where(ability == A.intrepidsword, 1, 2)
        if b[0].gen < 9 or (b[0].spent[s, active(b, i, s), i] & bit) == 0:
            b[0].spent[s, active(b, i, s), i] = b[0].spent[s, active(b, i, s), i] | bit
            boost_one(b, i, s, wp.where(bit == 1, ATK, DEF), 1, s, ability)
    elif ability == A.embodyaspectteal or ability == A.embodyaspecthearthflame or ability == A.embodyaspectwellspring or ability == A.embodyaspectcornerstone:
        mask = wp.where(ability == A.embodyaspectteal, S.ogerpontealtera, wp.where(ability == A.embodyaspecthearthflame, S.ogerponhearthflametera,
            wp.where(
            ability == A.embodyaspectwellspring, S.ogerponwellspringtera, S.ogerponcornerstonetera)))
        if b[0].species[s, active(b, i, s), i] == mask and tera_of(b, i, s) != 0 and b[0].ability_data[s, i] == 0:
            b[0].ability_data[s, i] = 1
            boost_one(b, i, s, wp.where(ability == A.embodyaspectteal, SPE, wp.where(ability == A.embodyaspecthearthflame, ATK, wp.where(
                ability == A.embodyaspectwellspring, SPD, DEF))), 1, s, ability)
    elif ability == A.supersweetsyrup:
        if (b[0].spent[s, active(b, i, s), i] & 4) == 0:
            b[0].spent[s, active(b, i, s), i] = b[0].spent[s, active(b, i, s), i] | 4
            say(b, i, T.ability, s, what=ability)
            if hp(b, i, foe) > 0:
                if has(b, i, foe, V.substitute):
                    say(b, i, T.immune, foe)
                else:
                    sticky = Stages()
                    sticky[EVASION] = -1
                    boost(b, i, foe, sticky, s, ability, True)
    elif ability == A.supremeoverlord:
        if b[0].total_fainted[s, i] > 0:
            b[0].ability_data[s, i] = wp.min(b[0].total_fainted[s, i], 5)
            say(b, i, T.active, s, what=ability)
            say(b, i, T.fallen, s, value=b[0].ability_data[s, i])
    elif ability == A.screencleaner:
        told = bool(False)
        for k in range(3):
            screen = wp.where(k == 0, V.reflect, wp.where(k == 1, V.lightscreen, V.auroraveil))
            for turn in range(2):
                side = wp.where(turn == 0, s, foe)
                if has(b, i, side, screen):
                    if not told:
                        say(b, i, T.active, s, what=ability)
                    told = True
                    end(b, i, side, screen)
    elif ability == A.pastelveil:
        if status(b, i, s) == PSN or status(b, i, s) == TOX:
            say(b, i, T.active, s, what=ability)
            cure_status(b, i, s)
    elif ability == A.windrider:
        if has(b, i, s, V.tailwind):
            boost_one(b, i, s, ATK, 1, s, ability)
    elif ability == A.anticipation:
        if anticipates(b, i, s):
            say(b, i, T.ability, s, what=ability)
    elif (ability == A.drizzle and held(b, i, s) == I.blueorb and b[0].forme[s, i] == S.kyogre) or (
            ability == A.drought and held(b, i, s) == I.redorb and b[0].forme[s, i] == S.groudon):
        return  # the orb comes later
    elif ability == A.drizzle:
        set_weather(b, i, V.raindance, s, True)
    elif ability == A.drought:
        set_weather(b, i, V.sunnyday, s, True)
    elif ability == A.sandstream:
        set_weather(b, i, V.sandstorm, s, True)
    elif ability == A.snowwarning:
        set_weather(b, i, wp.where(b[0].gen < 9, V.hail, V.snowscape), s, True)
    elif ability == A.desolateland:
        set_weather(b, i, V.desolateland, s, True)
    elif ability == A.primordialsea:
        set_weather(b, i, V.primordialsea, s, True)
    elif ability == A.deltastream:
        set_weather(b, i, V.deltastream, s, True)
    elif ability == A.orichalcumpulse:
        if set_weather(b, i, V.sunnyday, s, True) == TRUE:
            say(b, i, T.pulse, s)
        elif weather(b, i) == V.sunnyday:
            say(b, i, T.active, s, what=ability)
    elif ability == A.electricsurge:
        set_terrain(b, i, V.electricterrain, s, ability)
    elif ability == A.grassysurge:
        set_terrain(b, i, V.grassyterrain, s, ability)
    elif ability == A.mistysurge:
        set_terrain(b, i, V.mistyterrain, s, ability)
    elif ability == A.psychicsurge:
        set_terrain(b, i, V.psychicterrain, s, ability)
    elif ability == A.hadronengine:
        if set_terrain(b, i, V.electricterrain, s, ability) != TRUE and b[0].terrain[i] == V.electricterrain:
            say(b, i, T.active, s, what=ability)
    elif ability == A.mimicry or ability == A.quarkdrive:
        terrain_change(b, i, s)
    elif ability == A.protosynthesis:
        weather_change(b, i, s, False)
    elif ability == A.airlock or ability == A.cloudnine:
        b[0].ability_data[s, i] = 0
        if b[0].gen > 4:
            each_weather_change(b, i, True)
    elif ability == A.forecast or ability == A.flowergift:
        weather_change(b, i, s, False)
    elif ability == A.slowstart:
        b[0].ability_data[s, i] = 5
        say(b, i, T.slow_start, s)
    elif ability == A.gluttony:
        b[0].ability_data[s, i] = 1
    elif ability == A.forewarn:
        forewarn(b, i, s)
    elif ability == A.frisk:
        if hp(b, i, foe) > 0 and b[0].gen > 5:
            if held(b, i, foe) != 0:
                say(b, i, T.frisked, foe, what=held(b, i, foe), by=s)
        elif hp(b, i, foe) > 0:
            roll(b, i, 1)
            if held(b, i, foe) != 0:
                say(b, i, T.frisk, s, what=held(b, i, foe))
    elif ability == A.truant and b[0].gen > 3:
        drop(b, i, s, V.truant)
        if b[0].active_turns[s, i] != 0 and (b[0].result[s, i] != 0 or will_move(b, i, s) < 0):
            add_volatile(b, i, s, V.truant, s, ability)
    elif ability == A.download and b[0].gen > 4:
        if hp(b, i, foe) > 0:
            theirs = seen_stat(b, i, foe, DEF)
            special_ = seen_stat(b, i, foe, SPD)
            if theirs != 0 and theirs >= special_:
                boost_one(b, i, s, SPA, 1, s, ability)
            elif special_ != 0:
                boost_one(b, i, s, ATK, 1, s, ability)
    elif ability == A.download:
        if hp(b, i, foe) > 0 and not has(b, i, foe, V.substitute):
            defense = staged(b[0].stat[foe, DEF, i], b[0].boosts[foe, DEF, i])
            special = staged(b[0].stat[foe, SPD, i], b[0].boosts[foe, SPD, i])
            boost_one(b, i, s, wp.where(defense != 0 and defense >= special, SPA, ATK), 1, s, ability)


@wp.func(inline=False)
def ability_shielded(b: Batch, i: int, s: int, by: int, cause: int) -> bool:
    """The ``SetAbility`` event: Ability Shield keeps the ability."""
    if not has_item(b, i, s, I.abilityshield):
        return False
    if cause > 0 and cause < ITEM_BASE and cause != A.trace:
        say(b, i, T.ability, by, what=cause)
    say(b, i, T.block, s, what=I.abilityshield)
    return True


@wp.func(inline=False)
def set_ability(b: Batch, i: int, s: int, ability: int, by: int, cause: int) -> int:
    """``setAbility`` with the checks of the ``SetAbility`` event, for a new ability other than Trace"""
    if hp(b, i, s) == 0:
        return FALSE
    if b[0].ability_table[ability, AC.cantsuppress] + b[0].ability_table[b[0].ability[s, i], AC.cantsuppress] != 0:
        return FALSE
    if b[0].gen < 5 and held(b, i, s) == I.griseousorb and not ignores_item(b, i, s):
        return FALSE
    if ability_shielded(b, i, s, by, cause):
        return NULL
    leave_ability(b, i, s)
    say(b, i, T.new_ability, s, what=ability, by=by, value=b[0].ability[s, i], cause=cause)
    b[0].ability[s, i] = ability
    b[0].ability_data[s, i] = 0
    if b[0].gen > 3:
        begin_ability(b, i, s)
    return TRUE


@wp.func(inline=False)
def trace(b: Batch, i: int, s: int):
    """Trace looks for an ability to copy at every update until it finds one."""
    foe = 1 - s
    if b[0].ability_data[s, i] == 0 or hp(b, i, foe) == 0:
        return
    ability = b[0].ability[foe, i]
    if b[0].gen > 4 and (ability == A.noability or b[0].ability_table[ability, AC.notrace] != 0):
        return
    roll(b, i, 1)
    if b[0].ability_table[ability, AC.notrace] == 0:
        set_ability(b, i, s, ability, foe, A.trace)


@wp.func
def start_ability(b: Batch, i: int, s: int):
    if b[0].ability[s, i] == A.trace:
        if b[0].gen == 3:
            if not ignores_ability(b, i, s) and hp(b, i, 1 - s) > 0:
                roll(b, i, 1)
                set_ability(b, i, s, b[0].ability[1 - s, i], 1 - s, A.trace)
        elif not ignores_ability(b, i, s):
            b[0].ability_data[s, i] = int(not (hp(b, i, 1 - s) > 0 and b[0].ability[1 - s, i] == A.noability))
            if has_item(b, i, s, I.abilityshield):
                say(b, i, T.block, s, what=I.abilityshield)
                b[0].ability_data[s, i] = 0
            trace(b, i, s)
    else:
        begin_ability(b, i, s)


# The Update event


@wp.func
def hungry(b: Batch, i: int, s: int) -> bool:
    """At or below a quarter of the HP, or half with Gluttony"""
    return 4 * hp(b, i, s) <= max_hp(b, i, s) or (2 * hp(b, i, s) <= max_hp(b, i, s) and has_ability(b, i, s, A.gluttony)
                                                  and b[0].ability_data[s, i] != 0)


@wp.func
def update_item(b: Batch, i: int, s: int, item: int):
    if item == I.boosterenergy:
        energize(b, i, s)
        return
    if item == I.mentalherb and b[0].gen > 4:
        lovely = has(b, i, s, V.attract)
        if lovely or has(b, i, s, V.taunt) or has(b, i, s, V.encore) or has(b, i, s, V.torment) or has(b, i, s, V.disable) or has(b, i, s,
                V.healblock):
            if use_item(b, i, s):
                remove(b, i, s, V.attract)
                if lovely:
                    say(b, i, T.attract_end, s, cause=item)
                remove(b, i, s, V.taunt)
                remove(b, i, s, V.encore)
                remove(b, i, s, V.torment)
                remove(b, i, s, V.disable)
                remove(b, i, s, V.healblock)
        return
    if item == I.mentalherb:
        if has(b, i, s, V.attract):
            if use_item(b, i, s):
                remove(b, i, s, V.attract)
                say(b, i, T.attract_end, s, cause=item)
        return
    if item == I.berryjuice:
        if 2 * hp(b, i, s) <= max_hp(b, i, s) and not (b[0].gen > 4 and has(b, i, s, V.healblock)):
            if has_ability(b, i, s, A.ripen):  # asked twice whether it can heal
                say(b, i, T.active, s, what=A.ripen)
            if use_item(b, i, s):
                heal_plain(b, i, s, 20, item)
        return
    if item == I.berserkgene:
        if use_item(b, i, s):
            add_volatile(b, i, s, V.confusion, s, item)
        return
    eats = bool(False)
    if b[0].item_table[item, IC.dislikes] != 0 and b[0].gen > 6:
        eats = hungry(b, i, s)
    elif b[0].item_table[item, IC.heals] != 0:
        eats = 2 * hp(b, i, s) <= max_hp(b, i, s)
    elif b[0].item_table[item, IC.pinch] != 0 or item == I.lansatberry or item == I.starfberry:
        eats = hungry(b, i, s)
    elif b[0].item_table[item, IC.cures] != 0:
        eats = status(b, i, s) != 0 and ((b[0].item_table[item, IC.cures] >> status(b, i, s)) & 1) != 0
    elif item == I.mysteryberry:
        eats = hp(b, i, s) > 0 and spent_slot(b, i, s) >= 0
    elif item == I.lumberry or item == I.miracleberry:
        eats = status(b, i, s) != 0 or has(b, i, s, V.confusion)
    elif item == I.persimberry or item == I.bitterberry:
        eats = has(b, i, s, V.confusion)
    elif item == I.leppaberry:
        for k in range(MOVES):
            eats = eats or (b[0].slot_move[s, k, i] >= 0 and b[0].slot_pp[s, k, i] == 0)
    if eats:
        eat_item(b, i, s)


@wp.func
def update(b: Batch, i: int, s: int):
    """The ``Update`` event for one Pokemon"""
    CB  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    h = Handlers()
    h = add_pokemon(b, i, h, EV.Update * PREFIXES + ON, s)
    if h.n == 0:
        return
    h = sort(b, i, h)
    ill = status(b, i, s)
    for k in range(h.n):
        effect = effect_of(h, k)
        if skipped(b, i, effect, s):
            continue
        ill = status(b, i, s)
        if effect == V.syrupbomb:
            if b[0].by[s, V.syrupbomb - CB, i] != active(b, i, 1 - s) or b[0].in_play[1 - s, i] == 0:
                remove(b, i, s, V.syrupbomb)
        elif effect == V.attract:
            if has(b, i, s, V.attract) and (b[0].by[s, V.attract - CB, i] != active(b, i, 1 - s) or b[0].in_play[1 - s, i] == 0):
                remove(b, i, s, V.attract)
        elif effect == V.fling:
            item = held(b, i, s)
            if hp(b, i, s) > 0:
                say(b, i, T.lost, s, what=item, cause=FX.move + M.fling)
                after_use_item(b, i, s, item)
                drop(b, i, s, V.fling)
            elif b[0].gen > 4:  # Showdown says so and remembers the item, but takes nothing from a Pokemon without HP
                say(b, i, T.lost, s, what=item, cause=FX.move + M.fling)
                b[0].last_item[s, i] = item
                b[0].used_item[s, i] = 1
        elif effect >= ITEM_BASE and effect < CB:
            update_item(b, i, s, effect)
        elif effect == A.trace:
            trace(b, i, s)
        elif effect == A.disguise:
            if b[0].ability_data[s, i] != 0 and (b[0].forme[s, i] == S.mimikyu or b[0].forme[s, i] == S.mimikyutotem):
                bust = wp.where(b[0].forme[s, i] == S.mimikyu, S.mimikyubusted, S.mimikyubustedtotem)
                settle_forme(b, i, s, bust, wp.where(b[0].gen < 9, REGRESSES, 0))
                if b[0].gen > 7:
                    damage(b, i, s, base_max_hp(b, i, s) // 8, s, effect, False)
        elif effect == A.iceface:
            if b[0].ability_data[s, i] != 0 and b[0].forme[s, i] == S.eiscue:
                settle_forme(b, i, s, S.eiscuenoice, 0)
        elif effect == A.oblivious and b[0].gen > 5:
            if has(b, i, s, V.attract):
                say(b, i, T.active, s, what=effect)
                remove(b, i, s, V.attract)
                say(b, i, T.attract_end, s, cause=effect)
            if has(b, i, s, V.taunt):
                say(b, i, T.active, s, what=effect)
                remove(b, i, s, V.taunt)
        elif effect == A.oblivious:
            if remove(b, i, s, V.attract):
                say(b, i, T.attract_end, s, cause=effect)
        elif effect == A.owntempo:
            if hp(b, i, s) > 0 and has(b, i, s, V.confusion):
                say(b, i, T.active, s, what=effect)
                remove(b, i, s, V.confusion)
        elif ((effect == A.insomnia or effect == A.vitalspirit) and ill == SLP) or (effect == A.limber and ill == PAR) or (effect == A.magmaarmor
                and ill == FRZ):
            say(b, i, T.active, s, what=effect)
            cure_status(b, i, s)
        elif ((effect == A.waterveil or effect == A.waterbubble or effect == A.thermalexchange) and ill == BRN) or (
                (effect == A.immunity or effect == A.pastelveil) and (ill == PSN or ill == TOX)):
            say(b, i, T.active, s, what=effect)
            cure_status(b, i, s)


@wp.func(inline=False)
def copy_gains(b: Batch, i: int, s: int):
    """Opportunist takes what the foe has gained"""
    if b[0].gen < 9:
        return
    change = Stages()
    gained = bool(False)
    for stat in range(7):
        change[stat] = b[0].gain[0, s, stat, i] % 256
        gained = gained or change[stat] > 0
    if gained and has_ability(b, i, s, A.opportunist) and hp(b, i, s) > 0:
        boost(b, i, s, change, s, A.opportunist, False)
        forget_gains(b, i, s, 0)


@wp.func
def emergency_exit(b: Batch, i: int, s: int, before: int):
    """The ``EmergencyExit`` event for a Pokemon that had ``before`` HP: it leaves once it has fallen to half"""
    if hp(b, i, s) == 0 or 2 * hp(b, i, s) > max_hp(b, i, s) or 2 * before <= max_hp(b, i, s):
        return
    if has_ability(b, i, s, A.emergencyexit) or has_ability(b, i, s, A.wimpout):
        if bench_left(b, i, s) > 0 and b[0].force_switch[s, i] == 0 and b[0].switch_flag[s, i] == 0:
            b[0].switch_flag[1 - s, i] = 0
            b[0].switch_flag[s, i] = 1
            say(b, i, T.active, s, what=b[0].ability[s, i])


@wp.func(inline=False)
def each_update(b: Batch, i: int):
    first = first_active(b, i)
    for k in range(2):
        s = next_active(first, k)
        if s >= 0:
            update(b, i, s)


# The place of a move in the turn


@wp.func
def move_priority(b: Batch, i: int, s: int, row: int) -> int:
    """The ``ModifyPriority`` event, in tenths"""
    if row < 0:
        return 0
    priority = b[0].move[row, C.priority] + 0
    if row == M.grassyglide and b[0].terrain[i] == V.grassyterrain:
        if grounded(b, i, s, False):
            priority += 1
    if has_ability(b, i, s, A.prankster) and b[0].move[row, C.category] == 2:
        priority += 1
    elif has_ability(b, i, s, A.galewings) and b[0].move[row, C.type] == b[0].flying and (b[0].gen == 6 or hp(b, i, s) == max_hp(b, i, s)):
        priority += 1
    elif has_ability(b, i, s, A.triage) and b[0].move[row, C.heal] != 0:
        priority += 3
    return 10 * priority


@wp.func
def head_start(b: Batch, i: int, s: int, row: int) -> int:
    """The ``FractionalPriority`` event from Gen 5, in tenths"""
    item = held(b, i, s)
    idle = ignores_item(b, i, s)
    value = 0
    if has_ability(b, i, s, A.stall) or ((item == I.laggingtail or item == I.fullincense) and not idle):
        value = -1
    late = has_ability(b, i, s, A.myceliummight) and b[0].move[row, C.category] == 2
    if late:
        value = -1
    elif has_ability(b, i, s, A.quickdraw) and b[0].move[row, C.category] != 2:
        if roll(b, i, 10) < 3:
            say(b, i, T.active, s, what=A.quickdraw)
            value = 1
    if value > 0 or late:
        return value
    if item == I.quickclaw and not idle:
        if roll(b, i, 5) == 0:
            say(b, i, T.active, s, what=item)
            value = 1
    elif item == I.custapberry and not idle:
        if hungry(b, i, s):
            if eat_item(b, i, s):
                say(b, i, T.consumed, s, what=item)
                value = 1
    return value


# Dynamax


@wp.func(inline=False)
def begin_dynamax(b: Batch, i: int, s: int):
    """The Pokemon Dynamaxes. ``extra`` counts its turns, ``data`` tells whether its HP doubled."""
    b[0].dynamax_used[s, i] = 1
    if hp(b, i, s) == 0:
        return
    slot = active(b, i, s)
    put(b, i, s, V.dynamax, 0)
    b[0].extra[s, V.dynamax - CB, i] = 0
    b[0].data[s, V.dynamax - CB, i] = 0
    remove(b, i, s, V.minimize)
    remove(b, i, s, V.substitute)
    if has(b, i, s, V.torment):
        drop(b, i, s, V.torment)
        say(b, i, T.torment_silent, s, what=V.torment)
    if (b[0].forme[s, i] == S.cramorantgulping or b[0].forme[s, i] == S.cramorantgorging) and b[0].transformed[s, i] == 0:
        change_forme(b, i, s, S.cramorant, T.forme, 0)
    say(b, i, T.start, s, what=V.dynamax, value=b[0].gigantamax[s, slot, i])
    if b[0].species[s, slot, i] == S.shedinja:
        return
    b[0].data[s, V.dynamax - CB, i] = 1
    b[0].max_hp[s, slot, i] = 2 * b[0].max_hp[s, slot, i]
    b[0].hp[s, slot, i] = 2 * b[0].hp[s, slot, i]
    say(b, i, T.heal, s, what=V.leechseed)  # a silent one


@wp.func(inline=False)
def end_dynamax(b: Batch, i: int, s: int):
    if not has(b, i, s, V.dynamax) or hp(b, i, s) == 0:
        return
    slot = active(b, i, s)
    say(b, i, T.end, s, what=V.dynamax)
    if grown(b, i, s):
        b[0].hp[s, slot, i] = plain_hp(b, i, s, hp(b, i, s))
        b[0].max_hp[s, slot, i] = base_max_hp(b, i, s)
        say(b, i, T.heal, s, what=V.leechseed)
    drop(b, i, s, V.dynamax)


@wp.func
def max_move(b: Batch, i: int, s: int, row: int, kind: int) -> int:
    """``getMaxMove``: the row of what a move of this type becomes"""
    if b[0].move[row, C.category] == 2:
        return M.maxguard
    slot = active(b, i, s)
    own = b[0].species_table[b[0].start_species[s, slot, i], 14] - 1
    if own >= 0 and b[0].gigantamax[s, slot, i] != 0:
        if b[0].move[own, C.type] == kind:
            return own
    return b[0].z_by_type[kind] + 0
