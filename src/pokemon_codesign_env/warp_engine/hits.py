"""What a move does to what it hits: the move's own code (``onTry``, ``onTryHit``, ``onHit`` ...), effects, secondaries and the handlers that answer
a hit.

A move that uses another move cannot call it from here, because Warp has no recursion: it writes the call to ``b.call`` and returns CALL,
which ``moves.use_move`` picks up.
"""

import warp as wp

from .damage import *  # noqa: F403
from .effects import *  # noqa: F403
from .events import *  # noqa: F403
from .state import *  # noqa: F403
from .tables import EFFECT_SIZE, EV, MAX_SECONDARIES, PREFIXES

CALL = -6
FROM_HIT, FROM_FAILURE = 1, 2  # how the calling move goes on: its onHit worked, or it was stopped
# What makes a Pokemon use a move, if not another move (0 and up) or its own choice (-1)
BY_QUICK_CLAW, BY_MAGIC_COAT, BY_LOCK, BY_SNATCH, BY_PURSUIT, BY_MAGIC_BOUNCE, BY_DANCER = -2, -3, -4, -5, -6, -7, -8
PAST_MAX_GUARD = wp.types.vector(length=27, dtype=int)(
    M.acupressure, M.afteryou, M.allyswitch, M.aromatherapy, M.aromaticmist, M.coaching, M.confide, M.copycat, M.curse, M.decorate, M.doomdesire,
    M.feint,
    M.futuresight, M.gmaxoneblow, M.gmaxrapidflow, M.healbell, M.holdhands, M.howl, M.junglehealing, M.lifedew, M.meanlook, M.perishsong, M.playnice,
    M.powertrick, M.roar, M.roleplay, M.tearfullook)
ALWAYS = 1000  # the chance of a secondary without one
BLOWN_AWAY = wp.types.vector(length=10, dtype=int)(V.reflect, V.lightscreen, V.auroraveil, V.safeguard, V.mist, V.spikes, V.toxicspikes,
    V.stealthrock,
                                                  V.stickyweb, V.gmaxsteelsurge)
SWAPPED = wp.types.vector(length=16, dtype=int)(V.mist, V.lightscreen, V.reflect, V.spikes, V.safeguard, V.tailwind, V.toxicspikes, V.stealthrock,
                                                V.stickyweb, V.auroraveil, V.luckychant, V.gmaxsteelsurge, V.gmaxcannonade, V.gmaxvinelash,
                                                V.gmaxwildfire, V.gmaxvolcalith)
_STAGES, _SELF = COLUMN["main_boost_atk"], COLUMN["main_self_atk"]


@wp.func
def call_move(b: Batch, i: int, row: int, s: int, caller: int, tail: int) -> int:
    b[0].call[0, i] = row
    b[0].call[1, i] = s
    b[0].call[2, i] = caller
    b[0].call[3, i] = tail
    return CALL


@wp.func
def known(b: Batch, i: int, s: int, row: int) -> bool:
    """``hasMove``"""
    return find_move(b, i, s, row) >= 0


@wp.func
def move_effect(b: Batch, i: int) -> int:
    return FX.move + mv(b, i, C.row)


# Sides and field


@wp.func
def add_side(b: Batch, i: int, s: int, condition: int, source: int) -> int:
    """``addSideCondition``"""
    c = condition - CB
    if b[0].on[s, c, i] != 0:
        most = 0
        if b[0].gen < 3:
            return FALSE
        if condition == V.spikes:
            most = 3
        elif condition == V.toxicspikes:
            most = 2
        if b[0].data[s, c, i] >= most:
            return FALSE
        b[0].data[s, c, i] = b[0].data[s, c, i] + 1
        say(b, i, T.start, s, what=condition)
        return TRUE
    turns = int(b[0].duration[c])
    if (condition == V.reflect or condition == V.lightscreen or condition == V.auroraveil) and has_item(b, i, source, I.lightclay):
        turns = 8
    put(b, i, s, condition, turns)
    b[0].by[s, c, i] = 16 * source + active(b, i, source)
    b[0].data[s, c, i] = 1
    say(b, i, T.start, s, what=condition)
    if condition == V.tailwind:  # the ``SideConditionStart`` event
        if has_ability(b, i, s, A.windrider):
            boost_one(b, i, s, ATK, 1, s, A.windrider)
        elif has_ability(b, i, s, A.windpower):
            add_volatile(b, i, s, V.charge, s, A.windpower)
    return TRUE


@wp.func
def clear_side(b: Batch, i: int, s: int, condition: int, cause: int):
    """``removeSideCondition`` by a move of effect ``cause`` that names the hazards and screens it blows away"""
    if has(b, i, s, condition):
        end(b, i, s, condition)
        say(b, i, T.side_cleared, s, what=condition, cause=cause)


@wp.func
def add_slot(b: Batch, i: int, s: int, condition: int, source: int) -> int:
    """``addSlotCondition``"""
    if b[0].on[s, condition - CB, i] != 0:
        return FALSE
    turns = int(b[0].duration[condition - CB])
    if condition == V.wish:
        turns = 2
        if b[0].turn[i] == 256 and b[0].gen > 4:  # Showdown says that the wish will never come true, but Custom Games do not wrap the turn count around
            hint(b, i, HINT.wish, b[0].turn[i])
    put(b, i, s, condition, turns)
    b[0].by[s, condition - CB, i] = active(b, i, source)
    b[0].data[s, condition - CB, i] = max_hp(b, i, source) // 2
    return TRUE


@wp.func
def end_magic_room(b: Batch, i: int):
    """Its end names who made it, wherever that Pokemon is now"""
    who = b[0].by[0, V.magicroom - CB, i] + 0
    write(b, i, T.end, -1, V.magicroom, who + 8 * int(b[0].in_play[who >> 4, i] != 0 and active(b, i, who >> 4) == who & 7), 0, 0)
    drop(b, i, 0, V.magicroom)


@wp.func
def start_field(b: Batch, i: int, condition: int, source: int) -> int:
    """``addPseudoWeather``: the rooms end themselves, Gravity brings everyone down"""
    if has(b, i, 0, condition):
        if condition == V.magicroom:
            end_magic_room(b, i)
            return TRUE
        if condition != V.trickroom and condition != V.wonderroom:
            return FALSE
        end(b, i, 0, condition)
        return TRUE
    put(b, i, 0, condition, b[0].duration[condition - CB])
    b[0].by[0, condition - CB, i] = 16 * source + active(b, i, source)
    say(b, i, T.start, 0, what=condition, by=source)
    if condition == V.iondeluge:
        hint(b, i, HINT.deluge, move_effect(b, i))
    if condition == V.gravity:
        for s in range(2):
            if fainted(b, i, s):
                continue
            falls = hp(b, i, s) > 0 and (has(b, i, s, V.bounce) or has(b, i, s, V.fly))
            grounds = has(b, i, s, V.magnetrise) or has(b, i, s, V.telekinesis) or has(b, i, s, V.skydrop)
            if falls:
                bring_down(b, i, s)
            if has(b, i, s, V.skydrop):
                cancel_move(b, i, s)
                let_go(b, i, s)
                stop_charging(b, i, s)
            drop(b, i, s, V.magnetrise)
            drop(b, i, s, V.telekinesis)
            if falls or grounds:
                say(b, i, T.active, s, what=FX.move + M.gravity)
    room_change(b, i, source)
    return TRUE


@wp.func(inline=False)
def room_change(b: Batch, i: int, source: int):
    """The ``PseudoWeatherChange`` event: Room Service"""
    h = collect(b, i, EV.PseudoWeatherChange, source, source)
    if h.n > 1:
        h = sort(b, i, h)
    for k in range(h.n):
        s = holder_of(h, k)
        if effect_of(h, k) == I.roomservice and has(b, i, 0, V.trickroom) and not skipped(b, i, I.roomservice, s):
            use_item(b, i, s)


@wp.func
def spin(b: Batch, i: int, s: int):
    """Rapid Spin and Mortal Spin free their user."""
    cause = FX.move + mv(b, i, C.row)
    if remove(b, i, s, V.leechseed):
        say(b, i, T.seed_end, s, cause=cause)
    clear_side(b, i, s, V.spikes, cause)
    clear_side(b, i, s, V.toxicspikes, cause)
    clear_side(b, i, s, V.stealthrock, cause)
    clear_side(b, i, s, V.stickyweb, cause)
    clear_side(b, i, s, V.gmaxsteelsurge, cause)
    remove(b, i, s, V.partiallytrapped)


# Protect and Fling


@wp.func
def stall(b: Batch, i: int, s: int) -> int:
    """Protect, Detect and Endure before they work: someone must still act, and the ``StallMove`` event"""
    if not will_act(b, i):
        return FALSE
    if has(b, i, s, V.stall):
        chance = data(b, i, s, V.stall)
        if b[0].gen < 3:
            return wp.where(roll(b, i, 255) < wp.where(chance == 0, 127, chance), TRUE, FALSE)
        if roll(b, i, chance) != 0 or chance == 256:  # Showdown then draws one in 2 ** 32
            if b[0].gen > 5:
                drop(b, i, s, V.stall)
            return FALSE
    return TRUE


@wp.func
def add_secondary(b: Batch, i: int, chance: int, new_status: int, volatile: int):
    k = mv(b, i, C.secondaries)
    if k >= MAX_SECONDARIES:
        b[0].problem[i] = 2
        return
    set_mv(b, i, C.chance_0 + k, chance)
    for column in range(EFFECT_SIZE):  # Sheer Force leaves the effects it took away
        set_mv(b, i, C.sec0_status + k * EFFECT_SIZE + column, 0)
    set_mv(b, i, C.sec0_status + k * EFFECT_SIZE, new_status)
    set_mv(b, i, C.sec0_volatile + k * EFFECT_SIZE, volatile)
    set_mv(b, i, C.secondaries, k + 1)


@wp.func
def prepare_fling(b: Batch, i: int, u: int) -> int:
    item = held(b, i, u)
    if has(b, i, u, V.embargo) or has(b, i, 0, V.magicroom) or item == 0 or (b[0].gen > 4 and has_ability(b, i, u, A.klutz)):
        return FALSE
    if keeps_item(b, i, item, u, u) or b[0].item_table[item, IC.fling_power] == 0:
        return FALSE
    set_mv(b, i, C.power, wp.max(b[0].item_table[item, IC.fling_power], 0))
    if b[0].item_table[item, IC.berry] != 0 or item == I.mentalherb or item == I.whiteherb:
        set_mv(b, i, C.item, item)
        if has_ability(b, i, u, A.cudchew):
            eaten(b, i, u, item, u, False)
    elif b[0].item_table[item, IC.fling_status] != 0 or b[0].item_table[item, IC.fling_volatile] != 0:
        add_secondary(b, i, ALWAYS, b[0].item_table[item, IC.fling_status], b[0].item_table[item, IC.fling_volatile])
    add_volatile(b, i, u, V.fling, u, FX.move + M.fling)
    return TRUE


@wp.func
def shields(row: int) -> bool:
    """Protect and the moves like it, which work less and less often in a row"""
    return row == M.protect or row == M.detect or row == M.endure or row == M.banefulbunker or row == M.burningbulwark or row == M.kingsshield or (
        row == M.obstruct or row == M.silktrap or row == M.spikyshield or row == M.maxguard)


@wp.func
def ally_switch(b: Batch, i: int, u: int) -> int:
    """Ally Switch counts how often it is used in a row"""
    if not has(b, i, u, V.allyswitch):
        put_volatile(b, i, u, V.allyswitch, 2)
        b[0].data[u, V.allyswitch - CB, i] = 3
        return TRUE
    chance = data(b, i, u, V.allyswitch)
    if roll(b, i, chance) != 0:
        drop(b, i, u, V.allyswitch)
        return FALSE
    b[0].data[u, V.allyswitch - CB, i] = wp.where(chance < 729, 3 * chance, chance)
    b[0].turns[u, V.allyswitch - CB, i] = 2
    return TRUE


@wp.func
def prepare(b: Batch, i: int, u: int) -> int:
    """The move's ``onPrepareHit``"""
    BY_TYPE; FALSE; SLP  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if shields(row):
        return stall(b, i, u)
    if row == M.allyswitch and b[0].gen > 8:
        return ally_switch(b, i, u)
    if row == M.fling:
        return prepare_fling(b, i, u)
    if row == M.toxic and (b[0].gen == 6 or b[0].gen == 7):
        if has_type(b, i, u, b[0].poison):
            add_volatile(b, i, u, V.toxic, u, FX.move + row)
        return TRUE
    if b[0].gen < 3 and mv(b, i, C.charge) != 0:
        return wp.where(status(b, i, u) == SLP, FALSE, TRUE)
    if row == M.destinybond:
        if hp(b, i, u) > 0:
            repeated = has(b, i, u, V.destinybond)
            drop(b, i, u, V.destinybond)
            if repeated and b[0].gen > 6:
                return FALSE
    elif row == M.ivycudgel:
        if mv(b, i, C.type) != b[0].grass:
            animate(b, i, BY_TYPE, mv(b, i, C.type))
    elif row == M.terablast:
        if tera_of(b, i, u) != 0:
            animate(b, i, BY_TYPE, tera_of(b, i, u) - 1)
    elif row == M.shellsidearm:
        animate(b, i, BY_CATEGORY, mv(b, i, C.category))
    elif row == M.naturalgift:
        item = held(b, i, u)
        if ignores_item(b, i, u) or b[0].item_table[item, IC.gift_power] == 0:
            return FALSE
        set_mv(b, i, C.power, b[0].item_table[item, IC.gift_power])
        after_use_item(b, i, u, item)
    return TRUE


@wp.func(inline=False)
def prepare_ability(b: Batch, i: int, u: int):
    """The ``PrepareHit`` event for the user's ability: Protean, Libero and Parental Bond"""
    if b[0].absent[i] != 0 or ignores_ability(b, i, u) or mv(b, i, C.futuremove) != 0:
        return
    ability = b[0].ability[u, i]
    if ability == A.protean or ability == A.libero:
        kind = mv(b, i, C.type) + 0
        if mv(b, i, C.bounced) != 0 or mv(b, i, C.caller) == BY_SNATCH or mv(b, i, C.calls) != 0 or kind >= b[0].no_type or only_type(b, i, u, kind):
            return
        if b[0].gen > 8 and b[0].ability_data[u, i] != 0:
            return
        if set_type(b, i, u, kind):
            b[0].ability_data[u, i] = 1
            say(b, i, T.typechange, u, value=kind, cause=ability)
    elif ability == A.parentalbond:
        if mv(b, i, C.category) != 2 and mv(b, i, C.max_hits) == 1 and mv(b, i, C.row) != M.beatup and mv(b, i,
                C.noparentalbond) == 0 and (mv(b, i, C.powered) & (IS_Z | IS_MAX)) == 0 and mv(b, i, C.charge) == 0:
            set_mv(b, i, C.min_hits, 2)
            set_mv(b, i, C.max_hits, 2)
            set_mv(b, i, C.bond, 1)


@wp.func(inline=False)
def snatched(b: Batch, i: int, u: int, t: int) -> int:
    """The ``PrepareHit`` event: Snatch steals the move"""
    if b[0].gen > 5:
        prepare_ability(b, i, u)
    if not has(b, i, 0, V.snatch) and not has(b, i, 1, V.snatch):
        return TRUE
    h = collect(b, i, EV.PrepareHit, u, t)
    if h.n == 0:
        return TRUE
    h = sort(b, i, h)
    if mv(b, i, C.snatch) == 0 or (mv(b, i, C.powered) & (IS_Z | IS_MAX)) != 0:
        return TRUE
    s = int(holder_of(h, 0))
    for k in range(h.n):
        if effect_of(h, k) == V.snatch:
            s = holder_of(h, k)
            break
    if b[0].gen > 4 and mv(b, i, C.caller) == BY_SNATCH:
        return TRUE
    drop(b, i, s, V.snatch)
    say(b, i, T.active, s, what=FX.move + M.snatch, by=u)
    if b[0].gen < 5 and s != u and has_ability(b, i, u, A.pressure):
        deduct_pp(b, i, s, M.snatch, 1)
    return call_move(b, i, mv(b, i, C.row), s, BY_SNATCH, FROM_FAILURE)


# The move's own checks


@wp.func
def future_sight(b: Batch, i: int, u: int, t: int) -> int:
    """Future Sight and Doom Desire work out their damage now and land it two turns later."""
    if has(b, i, t, V.futuremove):
        return FALSE
    amount = int(0)
    if b[0].gen < 5:
        kind = mv(b, i, C.type) + 0
        set_mv(b, i, C.type, b[0].no_type)
        amount = get_damage(b, i, u, t, False)
        set_mv(b, i, C.type, kind)
    put(b, i, t, V.futuremove, 3)
    if b[0].turn[i] >= 253:
        hint(b, i, HINT.overflow, 0)
    b[0].data[t, V.futuremove - CB, i] = amount
    b[0].extra[t, V.futuremove - CB, i] = mv(b, i, C.row)
    b[0].by[t, V.futuremove - CB, i] = active(b, i, u)
    say(b, i, T.future, u, what=move_effect(b, i))
    return wp.where(b[0].gen < 5 or (b[0].gen == 5 and mv(b, i, C.row) == M.futuresight), NULL, NOT_FAIL)


@wp.func
def last_resort(b: Batch, i: int, u: int) -> int:
    count = int(0)
    ready = bool(True)
    for k in range(MOVES):
        row = b[0].slot_move[u, k, i]
        if row >= 0:
            count += 1
            ready = ready and (row == M.lastresort or b[0].slot_used[u, k, i] != 0)
    return wp.where(ready and count > 1 and known(b, i, u, M.lastresort), TRUE, FALSE)


@wp.func
def whole_priority(tenths_: int) -> int:
    """The priority of a queued move in tenths, without what Quick Claw and the like add"""
    return tenths_ - ((tenths_ + 101) % 10 - 1)


@wp.func
def attempt(b: Batch, i: int, u: int, t: int) -> int:
    """The move's ``onTry``: TRUE, FALSE, or NULL if it told already why it fails"""
    row = mv(b, i, C.row)
    if row == M.futuresight or row == M.doomdesire:
        return future_sight(b, i, u, t)
    if row == M.endeavor and b[0].gen < 5:
        if hp(b, i, u) >= hp(b, i, t):
            say(b, i, T.fail, u)
            return NULL
        return TRUE
    if row == M.fakeout:
        if b[0].move_actions[u, i] > 1:
            hint(b, i, HINT.fakeout, 0)
            return FALSE
        return TRUE
    if row == M.feint and b[0].gen < 5:
        if not has(b, i, t, V.protect):
            say(b, i, T.fail, u)
            return NULL
        return TRUE
    if row == M.focuspunch and b[0].gen < 5:
        if has(b, i, u, V.focuspunch) and data(b, i, u, V.focuspunch) != 0:
            note(b, i, STILL)
            say(b, i, T.cant, u, what=V.focuspunch, value=row)
            return NULL
        return TRUE
    if row == M.darkvoid and b[0].gen > 6:
        if b[0].species_table[b[0].forme[u, i], 0] == 491 or mv(b, i, C.bounced) != 0:
            return TRUE
        say(b, i, T.fail_move, u, what=FX.move + row)
        hint(b, i, HINT.darkvoid, 0)
        return NULL
    if row == M.teleport and b[0].gen > 7:
        return wp.where(bench_left(b, i, u) > 0, TRUE, FALSE)
    if row == M.followme or row == M.teleport:
        return FALSE
    if row == M.lastresort:
        return last_resort(b, i, u)
    if row == M.afteryou or row == M.ragepowder or row == M.quash or row == M.allyswitch:
        return wp.where(row == M.ragepowder, FALSE, TRUE)
    if row == M.quickguard or row == M.wideguard or row == M.craftyshield or row == M.matblock:
        if b[0].gen == 5:
            if not will_act(b, i):
                return NULL
            return stall(b, i, u)
        if row == M.matblock and b[0].move_actions[u, i] > 1:
            hint(b, i, HINT.matblock, 0)
            return FALSE
        return wp.where(will_act(b, i), TRUE, FALSE)
    if row == M.noretreat:
        if has(b, i, u, V.noretreat):
            return FALSE
        if has(b, i, u, V.trapped):
            set_mv(b, i, C.main_volatile, 0)
        return TRUE
    if row == M.telekinesis:
        if has(b, i, 0, V.gravity):
            note(b, i, STILL)
            say(b, i, T.cant, u, what=V.gravity, value=row)
            return NULL
        return TRUE
    if row == M.skydrop:
        return wp.where(fainted(b, i, t), FALSE, TRUE)
    if row == M.poltergeist:
        return wp.where(held(b, i, t) != 0, TRUE, FALSE)
    if row == M.stuffcheeks:
        return wp.where(b[0].item_table[held(b, i, u), IC.berry] != 0, TRUE, FALSE)
    if row == M.belch:
        return wp.where(b[0].ate_berry[u, active(b, i, u), i] != 0, TRUE, FALSE)
    if row == M.auroraveil:
        return wp.where(weather(b, i) == V.hail or weather(b, i) == V.snowscape, TRUE, FALSE)
    if row == M.steelroller:
        return wp.where(b[0].terrain[i] != 0, TRUE, FALSE)
    if row == M.firstimpression:
        if b[0].move_actions[u, i] > 1:
            hint(b, i, HINT.impression, 0)
            return FALSE
        return TRUE
    if row == M.aurawheel and b[0].species_table[b[0].forme[u, i], 0] != 877:
        note(b, i, STILL)
        say(b, i, T.fail_move, u, what=FX.move + row)
        hint(b, i, HINT.morpeko, 0)
        return NULL
    if row == M.hyperspacefury and b[0].forme[u, i] != S.hoopaunbound:
        hint(b, i, HINT.hoopa, 0)
        note(b, i, STILL)
        say(b, i, wp.where(b[0].forme[u, i] == S.hoopa, T.fail_forme, T.fail_move), u, what=FX.move + row)
        return NULL
    if row == M.clangoroussoul:
        return wp.where(100 * hp(b, i, u) <= 33 * max_hp(b, i, u) or max_hp(b, i, u) == 1, FALSE, TRUE)
    if row == M.filletaway:
        return wp.where(2 * hp(b, i, u) <= max_hp(b, i, u) or max_hp(b, i, u) == 1, FALSE, TRUE)
    if row == M.round:
        k = will_move(b, i, 1 - u)
        if k >= 0:
            if b[0].queue[5, k, i] == M.round and b[0].way[1 - u, i] == 0:
                b[0].called_up[1 - u, i] = 1 + M.round
        return TRUE
    if row == M.upperhand:
        k = will_move(b, i, t)
        works = False
        if k >= 0:
            other = b[0].queue[5, k, i] + 0
            if other >= 0:
                works = whole_priority(b[0].queue[1, k, i]) > 0 and b[0].move[other, C.category] != 2
        return wp.where(works, TRUE, FALSE)
    if row == M.magnetrise or row == M.splash:
        if row == M.magnetrise and (has(b, i, u, V.ingrain) or has(b, i, u, V.smackdown)):
            return FALSE
        if has(b, i, 0, V.gravity):
            say(b, i, T.cant, u, what=V.gravity, value=row)
            return NULL
        return TRUE
    if row == M.metalburst or row == M.comeuppance:
        slot = last_damager(b, i, u)
        if slot < 0:
            return FALSE
        return wp.where(b[0].damaged_this_turn[u, slot, i] != 0, TRUE, FALSE)
    if row == M.sleeptalk or row == M.snore:
        return wp.where(status(b, i, u) == SLP or has_ability(b, i, u, A.comatose), TRUE, FALSE)
    if row == M.suckerpunch or row == M.thunderclap:
        k = will_move(b, i, t)
        works = False
        if k >= 0 and not has(b, i, t, V.mustrecharge):
            other = b[0].queue[5, k, i] + 0
            if other >= 0:
                works = b[0].move[other, C.category] != 2 or (other == M.mefirst and b[0].gen > 4)
        if not works and b[0].gen > 4:
            return FALSE
        if not works:
            say(b, i, T.fail, u)
            return NULL
        return TRUE
    if row == M.swallow and b[0].gen > 4 and mv(b, i, C.caller) == BY_SNATCH:
        return TRUE
    if row == M.swallow or row == M.spitup:
        return wp.where(has(b, i, u, V.stockpile), TRUE, FALSE)
    if row == M.stockpile:
        return wp.where(has(b, i, u, V.stockpile) and data(b, i, u, V.stockpile) >= 3, FALSE, TRUE)
    if row == M.rest and b[0].gen < 3:
        if hp(b, i, u) == max_hp(b, i, u):
            say(b, i, T.fail, u)
            return NULL
        return TRUE
    if row == M.rest:
        if status(b, i, u) == SLP or has_ability(b, i, u, A.comatose):
            return FALSE
        if hp(b, i, u) == max_hp(b, i, u):
            say(b, i, T.fail_heal, u)
            return NULL
        if has_ability(b, i, u, A.insomnia) or has_ability(b, i, u, A.vitalspirit):
            say(b, i, T.fail_awake, u, cause=b[0].ability[u, i])
            return NULL
    if (row == M.counter or row == M.mirrorcoat) and b[0].gen > 2:
        volatile = wp.where(row == M.counter, V.counter, V.mirrorcoat)
        return wp.where(has(b, i, u, volatile) and data(b, i, u, volatile) >= 0, TRUE, FALSE)
    return TRUE


@wp.func
def works_on(b: Batch, i: int, u: int, t: int) -> bool:
    """The move's ``onTryImmunity``"""
    row = mv(b, i, C.row)
    if row == M.attract or row == M.captivate:
        return opposite(b, i, u, t)
    if row == M.dreameater:
        return (status(b, i, t) == SLP or has_ability(b, i, t, A.comatose)) and not (b[0].gen < 5 and has(b, i, t, V.substitute))
    if row == M.endeavor:
        return hp(b, i, u) < hp(b, i, t)
    if row == M.octolock:
        return not type_shields(b, i, t, V.trapped)
    if row == M.leechseed:
        return not has_type(b, i, t, b[0].grass)
    if row == M.synchronoise:
        for k in range(3):
            own = type_of(b, i, u, k)
            if own != b[0].no_type and has_type(b, i, t, own):
                return True
        return False
    if row == M.trick or row == M.switcheroo:
        return not has_ability(b, i, t, A.stickyhold)
    if row == M.worryseed:
        return b[0].ability[t, i] != A.truant and b[0].ability[t, i] != A.insomnia
    return True


@wp.func
def me_first(b: Batch, i: int, u: int, t: int) -> int:
    k = will_move(b, i, t)
    if k < 0 or has(b, i, t, V.mustrecharge) or b[0].way[t, i] == Z_WAY:
        return FALSE
    row = b[0].queue[5, k, i]
    if row < 0:
        return FALSE
    if b[0].move[row, C.category] == 2 or b[0].move[row, C.failmefirst] != 0:
        return FALSE
    add_volatile(b, i, u, V.mefirst, u, FX.move + M.mefirst)
    return call_move(b, i, row, u, M.mefirst, FROM_FAILURE)


@wp.func
def sky_drop(b: Batch, i: int, u: int, t: int) -> int:
    """Sky Drop takes its target up, and drops it a turn later"""
    if has(b, i, u, V.skydrop):
        held_ = b[0].by[u, V.skydrop - CB, i] + 0
        drop(b, i, u, V.skydrop)
        if held_ != active(b, i, t):
            return FALSE
        if has_type(b, i, t, b[0].flying):
            say(b, i, T.immune, t)
            if b[0].gen == 5:
                say(b, i, T.sky_drop_end, t)
            return NOT_FAIL
        return TRUE
    if has(b, i, t, V.substitute):
        return FALSE
    if b[0].gen > 5 and weight_of(b, i, t) >= 2000:
        say(b, i, T.too_heavy, t, what=FX.move + M.skydrop)
        return NOT_FAIL
    say(b, i, T.prepare_at, u, what=FX.move + M.skydrop, by=t)
    if not has(b, i, u, V.twoturnmove):
        put_volatile(b, i, u, V.twoturnmove, 2)
        set_data(b, i, u, V.twoturnmove, M.skydrop)
        put_volatile(b, i, u, V.skydrop, 2)
        b[0].by[u, V.skydrop - CB, i] = active(b, i, t)
        note(b, i, STILL)
        snatched(b, i, u, t)
    return NOT_FAIL


@wp.func
def try_hit_code(b: Batch, i: int, u: int, t: int) -> int:
    """The move's ``onTryHit``: TRUE to go on, NOT_FAIL if it told already why it fails"""
    NOT_FAIL; TRUE; NULL; ATK  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if (b[0].gen > 4 and row == M.mirrormove) or (b[0].gen > 5 and row == M.naturepower):
        if row == M.naturepower:
            return call_move(b, i, nature_move(b, i), u, M.naturepower, FROM_FAILURE)
        last = b[0].last_move[t, i] + 0
        if last < 0 or (b[0].last_powered[t, i] & (IS_Z | IS_MAX)) != 0:
            return FALSE
        if b[0].move[last, C.nomirror] != 0:
            return FALSE
        return call_move(b, i, last, u, M.mirrormove, FROM_FAILURE)
    if row == M.curse:
        if b[0].gen > 4 and not has_type(b, i, u, b[0].ghost):
            set_mv(b, i, C.main_volatile, 0)
            set_mv(b, i, C.skips_hit, 1)
            set_mv(b, i, C.main_self_atk, 1)
            set_mv(b, i, C.main_self_def, 1)
            set_mv(b, i, C.main_self_spe, -1)
        if mv(b, i, C.main_volatile) != 0 and has(b, i, t, V.curse):
            return FALSE
    elif (row == M.lowkick or row == M.grassknot or row == M.heavyslam or row == M.heatcrash) and b[0].gen == 8:
        if has(b, i, t, V.dynamax):
            say(b, i, wp.where(row == M.grassknot, T.fail_grown, T.fail_dynamax), u, what=FX.move + row)
            note(b, i, STILL)
            return NULL
    elif row == M.skydrop:
        return sky_drop(b, i, u, t)
    elif b[0].gen < 3 and (row == M.foresight or row == M.lockon or row == M.mindreader):
        if has(b, i, t, V.foresight) or (row != M.foresight and has(b, i, t, V.lockon)):
            return FALSE
    elif b[0].gen < 3 and (row == M.roar or row == M.whirlwind):
        if will_act(b, i):
            return FALSE
    elif b[0].gen < 3 and row == M.swagger:
        if b[0].boosts[t, ATK, i] >= 6 or old_stat(b, i, t, ATK, False, True, False) == 999:
            say(b, i, T.miss_plain, u)
            return NULL
    elif row == M.poltergeist:
        say(b, i, T.haunted, t, what=held(b, i, t))
    elif row == M.simplebeam or row == M.entrainment:
        theirs = b[0].ability[t, i]
        if theirs == A.truant or b[0].ability_table[theirs, AC.cantsuppress] != 0 or theirs == wp.where(row == M.simplebeam, A.simple,
                b[0].ability[u, i]):
            return FALSE
        if row == M.entrainment and (t == u or has(b, i, t, V.dynamax) or b[0].ability_table[b[0].ability[u, i], AC.noentrain] != 0):
            return FALSE
    elif row == M.revivalblessing:
        return wp.where(any_fainted(b, i, u), TRUE, FALSE)
    elif row == M.shedtail:
        if bench_left(b, i, u) == 0:
            say(b, i, T.fail, u)
            return NOT_FAIL
        if has(b, i, u, V.substitute):
            say(b, i, T.fail_move, u, what=FX.move + row)
            return NOT_FAIL
        if hp(b, i, u) <= (max_hp(b, i, u) + 1) // 2:
            say(b, i, T.fail_move_weak, u, what=FX.move + row)
            return NOT_FAIL
    elif row == M.electrify:
        if will_move(b, i, t) < 0 and b[0].active_turns[t, i] != 0:
            return FALSE
    elif row == M.autotomize:
        if b[0].boosts[u, SPE, i] == wp.where(has_ability(b, i, u, A.contrary), -6, 6):
            return FALSE
    elif row == M.disable:
        if b[0].last_move[t, i] < 0 or b[0].last_move[t, i] == M.struggle or b[0].last_powered[t, i] != 0:
            return FALSE
    elif row == M.embargo and b[0].gen < 5:
        if b[0].ability[t, i] == A.multitype or held(b, i, t) == I.griseousorb:
            return FALSE
    elif row == M.foresight or row == M.odorsleuth:
        if has(b, i, t, V.miracleeye):
            return FALSE
    elif row == M.miracleeye:
        if has(b, i, t, V.foresight):
            return FALSE
    elif row == M.gastroacid or row == M.worryseed:
        if b[0].ability_table[b[0].ability[t, i], AC.cantsuppress] != 0:
            return FALSE
        if row == M.gastroacid and has_item(b, i, t, I.abilityshield):
            say(b, i, T.block, t, what=I.abilityshield)
            return NULL
    elif row == M.healingwish or row == M.lunardance:
        if bench_left(b, i, u) == 0:
            if b[0].gen > 4:
                fail(b, i, u)
                return NOT_FAIL
            return FALSE
    elif row == M.imprison and b[0].gen < 5:
        shared = bool(False)
        for k in range(MOVES):
            if b[0].slot_move[u, k, i] >= 0:
                shared = shared or known(b, i, 1 - u, b[0].slot_move[u, k, i])
        if not shared or hp(b, i, 1 - u) == 0:
            return FALSE
    elif row == M.lockon or row == M.mindreader:
        if has(b, i, u, V.lockon):
            return FALSE
    elif row == M.mefirst:
        return me_first(b, i, u, t)
    elif row == M.psychoshift:
        if status(b, i, u) == 0:
            return FALSE
        set_mv(b, i, C.main_status, status(b, i, u))
    elif row == M.roleplay:
        theirs = b[0].ability[t, i]
        own = b[0].ability[u, i]
        if theirs == own or b[0].ability_table[theirs, AC.failroleplay] != 0 or b[0].ability_table[own, AC.cantsuppress] != 0:
            return FALSE
    elif row == M.sleeptalk and b[0].gen < 5:
        if has(b, i, u, V.choicelock) or has(b, i, u, V.encore):
            return FALSE
    elif row == M.substitute:
        if has(b, i, u, V.substitute):
            say(b, i, T.fail_substitute, u)
            return NOT_FAIL
        if 4 * hp(b, i, u) <= max_hp(b, i, u) or max_hp(b, i, u) == 1:
            say(b, i, T.fail_weak, u)
            return NOT_FAIL
    elif row == M.uproar:
        for s in range(2):
            if status(b, i, s) == SLP:
                cure_status(b, i, s)
    elif row == M.yawn:
        if status(b, i, t) != 0:
            return FALSE
        if condition_immune(b, i, t, V.slp):
            return FALSE
    elif row == M.brickbreak or row == M.psychicfangs or row == M.ragingbull:
        if has(b, i, t, V.reflect):
            end(b, i, t, V.reflect)
        if has(b, i, t, V.lightscreen):
            end(b, i, t, V.lightscreen)
        if has(b, i, t, V.auroraveil):
            end(b, i, t, V.auroraveil)
    elif row == M.clangoroussoul or row == M.filletaway:
        if boost(b, i, u, stages_at(b, i, _STAGES), u, move_effect(b, i), False) != TRUE:
            return NULL
        for stat in range(7):
            set_mv(b, i, _STAGES + stat, 0)
    elif row == M.celebrate or row == M.happyhour:
        say(b, i, T.active, t, what=move_effect(b, i))
    elif row == M.spotlight:
        return FALSE
    elif row == M.splash:
        write(b, i, T.nothing, -1, 0, -1, 0, 0)
    return TRUE


@wp.func
def calm(b: Batch, i: int, u: int):
    """A move that keeps its user locked in ends when something protects its target"""
    if b[0].absent[i] == 0 and has(b, i, u, V.lockedmove):
        if b[0].turns[u, V.lockedmove - CB, i] == 2:
            drop(b, i, u, V.lockedmove)


@wp.func
def shield_volatile(effect: int) -> bool:
    return effect == V.banefulbunker or effect == V.burningbulwark or effect == V.kingsshield or effect == V.obstruct or effect == V.silktrap or (
        effect == V.spikyshield)


@wp.func
def strike_back(b: Batch, i: int, u: int, t: int, shield: int):
    """What a shield does to who touches it"""
    if shield == V.banefulbunker or shield == V.burningbulwark:
        try_status(b, i, u, wp.where(shield == V.banefulbunker, PSN, BRN), t, shield)
    elif shield == V.spikyshield:
        damage(b, i, u, base_max_hp(b, i, u) // 8, t, shield, False)
    elif shield == V.kingsshield:
        boost_one(b, i, u, ATK, wp.where(b[0].gen < 8, -2, -1), t, FX.move + M.kingsshield)
    elif shield == V.obstruct:
        boost_one(b, i, u, DEF, -2, t, FX.move + M.obstruct)
    else:
        boost_one(b, i, u, SPE, -1, t, FX.move + M.silktrap)


@wp.func
def pierce(b: Batch, i: int):
    """A Z-Move or Max Move goes through a guard, with a quarter of its damage"""
    if (mv(b, i, C.powered) & STRONG) != 0 and mv(b, i, C.row) != M.gmaxoneblow and mv(b, i, C.row) != M.gmaxrapidflow:
        set_mv(b, i, C.pierced, 1)


@wp.func
def bypasses_max_guard(row: int) -> bool:
    for k in range(27):
        if row == PAST_MAX_GUARD[k]:
            return True
    return False


@wp.func
def guarded(b: Batch, i: int, u: int, t: int, guard: int) -> int:
    """Quick Guard, Wide Guard, Mat Block and Crafty Shield: TRUE if they let the move through"""
    NULL  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    is_status = mv(b, i, C.category) == 2
    if guard == V.craftyshield:
        if mv(b, i, C.target) == 1 or mv(b, i, C.target) == 2 or not is_status:
            return TRUE
        say(b, i, T.active, t, what=FX.move + M.craftyshield)
        return NOT_FAIL
    if mv(b, i, C.protect) == 0:
        if guard == V.matblock or (guard == V.quickguard and mv(b, i, C.priority) > 0) or (guard == V.wideguard and mv(b, i, C.wide) != 0):
            pierce(b, i)
        return TRUE
    answer = NOT_FAIL
    if guard == V.quickguard:
        if b[0].gen == 5 and (row == M.feint or b[0].move[row, C.priority] <= 0):
            return TRUE
        if b[0].gen > 5 and mv(b, i, C.priority) <= 0:
            return TRUE
        if b[0].gen == 5:
            say(b, i, T.quick_guarded, t)
            answer = NULL
        else:
            say(b, i, T.active, t, what=FX.move + M.quickguard)
    elif guard == V.wideguard:
        if mv(b, i, C.wide) == 0 or (is_status and b[0].gen < 7):
            return TRUE
        say(b, i, T.active, t, what=FX.move + M.wideguard)
        answer = wp.where(b[0].gen < 7, NULL, NOT_FAIL)
    else:
        if is_status or t == u:
            return TRUE
        say(b, i, T.active_move, t, what=FX.move + M.matblock, value=row)
    calm(b, i, u)
    return answer


@wp.func(inline=False)
def try_hit_event(b: Batch, i: int, u: int, t: int) -> int:
    """The ``TryHit`` event for target ``t``: TRUE, NULL if something stops the move, or CALL for Magic Coat"""
    FROM_FAILURE; NULL; NOT_FAIL  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    h = Handlers()
    h = add_pokemon(b, i, h, EV.TryHit * PREFIXES + ON, t)
    h = add_conditions(b, i, h, EV.TryHit * PREFIXES + ON, t, 0, 1)
    h = add_field(b, i, h, EV.TryHit * PREFIXES + ON)
    if h.n == 0:
        return TRUE
    if h.n > 1:
        h = sort_stable(b, h, False)
    row = mv(b, i, C.row)
    kind = mv(b, i, C.type)
    for k in range(h.n):
        effect = effect_of(h, k)
        if skipped(b, i, effect, t):
            continue
        if effect == V.psychicterrain:
            if mv(b, i, C.priority) > 0 and t != u and not semi_invulnerable(b, i, t):
                if grounded(b, i, t, False):
                    say(b, i, T.active, t, what=FX.move + M.psychicterrain)
                    return NULL
                if b[0].move[row, C.priority] > 0:
                    hint(b, i, HINT.airborne, 0)
        elif effect >= FIRST_SIDE and effect < FIRST_SIDE + SIDE_COUNT:
            answer = guarded(b, i, u, t, effect)
            if answer != TRUE:
                return answer
        elif effect == V.protect or shield_volatile(effect):
            passes = effect == V.kingsshield or effect == V.obstruct or effect == V.silktrap or effect == V.burningbulwark
            if mv(b, i, C.protect) != 0 and not (passes and mv(b, i, C.category) == 2):
                say(b, i, T.protected, t)
                if b[0].gen > 4:
                    calm(b, i, u)
                    if effect != V.protect and b[0].absent[i] == 0:
                        if makes_contact(b, i, u, t, 0):
                            strike_back(b, i, u, t, effect)
                    return NOT_FAIL
                if b[0].absent[i] == 0 and has(b, i, u, V.lockedmove):
                    if b[0].extra[u, V.lockedmove - CB, i] >= 2:
                        b[0].turns[u, V.lockedmove - CB, i] = 2
                return NULL
            pierce(b, i)
        elif effect == V.maxguard:
            if not bypasses_max_guard(row):
                say(b, i, T.active, t, what=FX.move + M.maxguard)
                calm(b, i, u)
                return NOT_FAIL
        elif effect == V.magiccoat:
            if t != u and mv(b, i, C.bounced) == 0 and mv(b, i, C.reflectable) != 0 and not (b[0].gen > 4 and semi_invulnerable(b, i, t)):
                if b[0].gen < 5:
                    drop(b, i, t, V.magiccoat)
                return call_move(b, i, row, t, BY_MAGIC_COAT, FROM_FAILURE)
        elif effect == A.magicbounce:
            if t != u and mv(b, i, C.bounced) == 0 and mv(b, i, C.reflectable) != 0 and not semi_invulnerable(b, i, t):
                return call_move(b, i, row, t, BY_MAGIC_BOUNCE, FROM_FAILURE)
        elif effect == A.sturdy:
            if mv(b, i, C.ohko) != 0:
                say(b, i, T.immune, t, cause=effect)
                return NULL
        elif effect == A.oblivious:
            if row == M.captivate or (b[0].gen > 5 and (row == M.attract or row == M.taunt)):
                if b[0].gen > 5:
                    say(b, i, T.immune, t, cause=effect)
                else:
                    say(b, i, T.immune_oblivious, t)
                return NULL
        elif effect == A.soundproof:
            if mv(b, i, C.sound) != 0 and (t != u or b[0].gen < 8):
                say(b, i, T.immune, t, cause=effect)
                return NULL
        elif t != u:
            if effect == A.flashfire:
                spared = row == M.willowisp and (has_type(b, i, t, b[0].fire) or status(b, i, t) != 0 or has(b, i, t, V.substitute))
                if b[0].gen == 3 and spared:
                    continue
                if kind == b[0].fire and (status(b, i, t) != FRZ or b[0].gen > 4):
                    set_mv(b, i, C.accuracy, wp.where(b[0].gen > 4, 0, mv(b, i, C.accuracy)))
                    if not truthy(add_volatile(b, i, t, V.flashfire, t, A.flashfire)):
                        say(b, i, T.immune, t, cause=effect)
                    return NULL
            elif effect == A.wonderguard:
                if row == M.firefang and b[0].gen < 5:
                    if (b[0].hinted[i] & (2 << t)) == 0:
                        b[0].hinted[i] = b[0].hinted[i] | (2 << t)
                        hint(b, i, HINT.firefang, 0)
                elif row == M.skydrop and not has(b, i, u, V.skydrop):
                    continue
                elif mv(b, i, C.category) != 2 and (kind != b[0].no_type or (b[0].gen > 4 and row != M.struggle)):
                    if effectiveness_now(b, i, t, kind) <= 0 or move_immune(b, i, t, kind, mv(b, i, C.ignores_immunity)):
                        say(b, i, T.immune, t, cause=effect)
                        return NULL
            elif effect == I.safetygoggles:
                if mv(b, i, C.powder) != 0 and not has_type(b, i, t, b[0].grass):
                    say(b, i, T.active_move, t, what=effect, value=row)
                    return NULL
            elif effect == I.focussash:
                if hp(b, i, t) == max_hp(b, i, t):
                    add_volatile(b, i, t, V.focussash, t, I.focussash)
            elif effect == A.lightningrod or effect == A.stormdrain:
                if kind == wp.where(effect == A.lightningrod, b[0].electric, b[0].water):
                    if boost_one(b, i, t, SPA, 1, t, effect) != TRUE:
                        say(b, i, T.immune, t, cause=effect)
                    return NULL
            elif effect == A.sapsipper or effect == A.wellbakedbody or effect == A.windrider:
                if (effect == A.sapsipper and kind == b[0].grass) or (effect == A.wellbakedbody and kind == b[0].fire) or (
                        effect == A.windrider and mv(b, i, C.wind) != 0):
                    if boost_one(b, i, t, wp.where(effect == A.wellbakedbody, DEF, ATK), wp.where(effect == A.wellbakedbody, 2, 1), t,
                            effect) != TRUE:
                        say(b, i, T.immune, t, cause=effect)
                    return NULL
            elif (effect == A.bulletproof and mv(b, i, C.bullet) != 0) or (effect == A.goodasgold and mv(b, i, C.category) == 2) or (
                    effect == A.overcoat and mv(b, i, C.powder) != 0 and not has_type(b, i, t, b[0].grass)):
                say(b, i, T.immune, t, cause=effect)
                return NULL
            elif effect == A.motordrive:
                if kind == b[0].electric:
                    if boost_one(b, i, t, SPE, 1, t, effect) != TRUE:
                        say(b, i, T.immune, t, cause=effect)
                    return NULL
            elif (effect == A.voltabsorb and kind == b[0].electric and (row != M.thunderwave or b[0].gen > 3)) or ((effect == A.waterabsorb or effect == A.dryskin) and kind == b[0].water) or (
                    effect == A.eartheater and kind == b[0].ground):
                if heal_from(b, i, t, base_max_hp(b, i, t) // 4, u, effect) <= 0:
                    say(b, i, T.immune, t, cause=effect)
                return NULL
    return TRUE


# The move's onHit


@wp.func
def raise_random(b: Batch, i: int, s: int) -> int:
    """Acupressure"""
    count = int(0)
    for stat in range(7):
        count += int(b[0].boosts[s, stat, i] < 6)
    if (has(b, i, s, V.substitute) and b[0].gen < 5) or count == 0:
        return FALSE
    pick = int(roll(b, i, count))
    chosen = int(0)
    for stat in range(7):
        if b[0].boosts[s, stat, i] < 6:
            if pick == 0:
                chosen = stat
            pick -= 1
    boost_one(b, i, s, chosen, 2, s, FX.move + M.acupressure)
    return UNDEF


@wp.func
def usable_here(b: Batch, i: int, s: int, row: int) -> bool:
    """Whether Gravity and Heal Block let Assist, Copycat and Metronome pick a move, which only Gen 4 asks"""
    if b[0].gen > 4:
        return True
    return not ((has(b, i, 0, V.gravity) and b[0].move[row, C.gravity] != 0) or (has(b, i, s, V.healblock) and b[0].move[row, C.heal] != 0))


@wp.func
def assist(b: Batch, i: int, s: int) -> int:
    chosen = int(-1)
    count = int(0)
    for turn in range(2):  # count, then pick
        pick = int(-1)
        if turn == 1 and count > 0:
            pick = roll(b, i, count)
        for position in range(1, TEAM):
            for k in range(MOVES):
                if position < b[0].size[s, i]:
                    row = b[0].moves[s, b[0].order[s, position, i], k, i]
                    if row >= 0:
                        if b[0].move[row, C.noassist] == 0 and usable_here(b, i, s, row):
                            if turn == 0:
                                count += 1
                            else:
                                if pick == 0:
                                    chosen = row
                                pick -= 1
    if chosen < 0:
        return FALSE
    return call_move(b, i, chosen, s, M.assist, FROM_HIT)


@wp.func
def sleep_talk(b: Batch, i: int, s: int) -> int:
    count = int(0)
    chosen = int(-1)
    for turn in range(2):
        pick = int(-1)
        if turn == 1 and count > 0:
            pick = roll(b, i, count)
        for k in range(MOVES):
            row = b[0].slot_move[s, k, i]
            if row >= 0:
                if b[0].move[row, C.nosleeptalk] == 0 and b[0].move[row, C.charge] == 0:
                    if turn == 0:
                        count += 1
                    else:
                        if pick == 0:
                            chosen = row
                        pick -= 1
    if chosen < 0:
        return FALSE
    if b[0].gen == 3 and b[0].slot_pp[s, find_move(b, i, s, chosen), i] == 0:
        say(b, i, T.cant_call, s, value=chosen)
        return UNDEF
    return call_move(b, i, chosen, s, M.sleeptalk, FROM_HIT)


@wp.func
def nature_move(b: Batch, i: int) -> int:
    """What Nature Power becomes"""
    if b[0].gen == 3:
        return M.swift
    terrain = b[0].terrain[i] + 0
    if terrain == V.electricterrain:
        return M.thunderbolt
    if terrain == V.grassyterrain:
        return M.energyball
    if terrain == V.mistyterrain:
        return M.moonblast
    if terrain == V.psychicterrain:
        return M.psychic
    return wp.where(b[0].gen == 5, M.earthquake, M.triattack)


@wp.func
def metronome(b: Batch, i: int, s: int) -> int:
    if b[0].gen != 4 and b[0].gen > 2:
        return call_move(b, i, b[0].metronome_pool[roll(b, i, b[0].metronome_pool.shape[0])], s, M.metronome, FROM_HIT)
    count = int(0)
    total = b[0].metronome_pool.shape[0]
    for k in range(total):
        row = b[0].metronome_pool[k]
        count += int(usable_here(b, i, s, row) and not known(b, i, s, row))
    if count == 0:
        return FALSE
    pick = int(roll(b, i, count))
    for k in range(total):
        row = b[0].metronome_pool[k]
        if usable_here(b, i, s, row) and not known(b, i, s, row):
            if pick == 0:
                return call_move(b, i, row, s, M.metronome, FROM_HIT)
            pick -= 1
    return FALSE


@wp.func
def mirror_move(b: Batch, i: int, s: int) -> int:
    if b[0].gen < 3:
        last = b[0].last_move[1 - s, i] + 0
        if last < 0 or known(b, i, s, last):
            return FALSE
        return call_move(b, i, last, s, M.mirrormove, FROM_HIT)
    slot = int(-1)
    latest = int(0)
    for k in range(TEAM):
        if b[0].attack_time[s, k, i] > latest:
            latest = b[0].attack_time[s, k, i]
            slot = k
    foe = 1 - s
    if slot < 0:
        return FALSE
    if slot != active(b, i, foe) or b[0].last_move[foe, i] < 0:
        return FALSE
    row = b[0].attack_move[s, slot, i]
    if b[0].move[row, C.nomirror] != 0 or not known(b, i, foe, row):
        return FALSE
    return call_move(b, i, row, s, M.mirrormove, FROM_HIT)


@wp.func(inline=False)
def any_fainted(b: Batch, i: int, s: int) -> bool:
    count = int(0)
    for slot in range(b[0].size[s, i]):
        count += b[0].fainted[s, slot, i]
    return count > 0


@wp.func
def only_type(b: Batch, i: int, s: int, kind: int) -> bool:
    none = b[0].no_type + 0
    count = int(0)
    for k in range(3):  # Roost can leave only the second
        count += int(type_of(b, i, s, k) == none)
    return count == 2 and (type_of(b, i, s, 0) == kind or type_of(b, i, s, 1) == kind or type_of(b, i, s, 2) == kind)


@wp.func
def change_type(b: Batch, i: int, s: int, kind: int) -> int:
    if not set_type(b, i, s, kind):
        return FALSE
    say(b, i, T.typechange, s, value=kind)
    return UNDEF


@wp.func
def conversion(b: Batch, i: int, s: int) -> int:
    if b[0].gen > 5:
        kind = b[0].move[b[0].slot_move[s, 0, i], C.type]
        if has_type(b, i, s, kind):
            return FALSE
        return change_type(b, i, s, kind)
    count = int(0)
    chosen = int(-1)
    for turn in range(2):
        pick = int(-1)
        if turn == 1 and count > 0:
            pick = roll(b, i, count)
        for k in range(MOVES):
            row = b[0].slot_move[s, k, i]
            if row >= 0 and (row != M.conversion or b[0].gen < 4) and (row != M.curse or b[0].gen > 4):
                if not has_type(b, i, s, b[0].move[row, C.type]):
                    if turn == 0:
                        count += 1
                    else:
                        if pick == 0:
                            chosen = b[0].move[row, C.type]
                        pick -= 1
    if chosen < 0:
        return FALSE
    return change_type(b, i, s, chosen)


@wp.func
def conversion_two(b: Batch, i: int, u: int, t: int) -> int:
    if b[0].gen < 3 and b[0].last_move[t, i] < 0:
        return FALSE
    if b[0].last_used[t, i] < 0:
        return FALSE
    attack = b[0].last_used_type[t, i] + 0
    if b[0].gen < 3:
        attack = b[0].move[b[0].last_move[t, i], C.type]
        if b[0].last_move[t, i] == M.hiddenpower:
            attack = b[0].hidden_type_now[t, i]
        elif b[0].last_move[t, i] == M.beatup:
            attack = b[0].no_type
    if b[0].last_used[t, i] == M.struggle and b[0].gen < 5:
        attack = b[0].normal
    count = int(0)
    chosen = int(-1)
    for turn in range(2):
        pick = int(-1)
        if turn == 1 and count > 0:
            pick = roll(b, i, count)
        for kind in range(b[0].no_type):
            if (b[0].gen < 4 or not has_type(b, i, u, kind)) and (b[0].effect[attack, kind] < 0 or b[0].immune[attack, kind] != 0):
                if turn == 0:
                    count += 1
                else:
                    if pick == 0:
                        chosen = kind
                    pick -= 1
    if chosen < 0:
        return FALSE
    return change_type(b, i, u, chosen)


@wp.func
def cure_team(b: Batch, i: int, s: int, bell: bool) -> bool:
    """Heal Bell and Aromatherapy"""
    if b[0].gen < 3:
        say(b, i, T.cureteam, s, cause=FX.move + M.healbell)
        for slot in range(TEAM):
            if slot == active(b, i, s):
                clear_status(b, i, s)
            else:
                b[0].status[s, slot, i] = 0
        return True
    if b[0].gen > 4:
        deaf = bell and b[0].gen > 5 and has_ability(b, i, s, A.soundproof)  # on the bench abilities do nothing
        if deaf:  # its ``onAllyTryHitSide`` says so, but stops nothing
            say(b, i, T.immune, s, cause=A.soundproof)
        say(b, i, T.active, s, what=FX.move + wp.where(bell, M.healbell, M.aromatherapy))
        deaf = deaf and b[0].gen < 8
        if deaf:
            say(b, i, T.immune, s, cause=A.soundproof)
        cured = bool(False)
        for position in range(b[0].size[s, i]):
            slot = b[0].order[s, position, i]
            if b[0].hp[s, slot, i] == 0 or b[0].status[s, slot, i] == 0 or (deaf and position == 0):
                continue
            cured = True
            write(b, i, T.cured, 16 * s + slot + 8 * int(position == 0), 0, -1, 0, 0)
            if position == 0:
                clear_status(b, i, s)
            else:
                b[0].status[s, slot, i] = 0
        return cured or b[0].gen == 5
    ignored = mv(b, i, C.ignore_ability) != 0
    if bell:
        say(b, i, T.active, s, what=FX.move + M.healbell)
    else:
        say(b, i, T.cureteam, s, cause=FX.move + M.aromatherapy)
    for position in range(b[0].size[s, i]):
        slot = b[0].order[s, position, i]
        deaf = b[0].base_ability[s, slot, i] == A.soundproof
        if position == 0:
            deaf = has_ability(b, i, s, A.soundproof)
        if bell and deaf and not ignored:
            if position == 0 and b[0].in_play[s, i] != 0:
                say(b, i, T.immune, s, cause=A.soundproof)
            continue
        if b[0].hp[s, slot, i] == 0 or b[0].status[s, slot, i] == 0:
            continue
        if bell:
            write(b, i, T.cured_silent, wp.where(position == 0, ref(b, i, s), 16 * s + slot), 0, -1, 0, 0)
        if position == 0:
            clear_status(b, i, s)
        else:
            b[0].status[s, slot, i] = 0
    return True


@wp.func(inline=False)
def learn(b: Batch, i: int, u: int, t: int, own: int, blocked: int) -> int:
    """Mimic and Sketch: ``own`` is the move's row, ``blocked`` the column of moves it cannot copy"""
    UNDEF  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = b[0].last_move[t, i]
    if b[0].transformed[u, i] != 0 or row < 0 or (b[0].last_powered[t, i] & (IS_Z | IS_MAX)) != 0 or (has(b, i, t, V.substitute) and b[0].gen < 5):
        return FALSE
    k = find_move(b, i, u, own)
    if b[0].move[row, blocked] != 0 or known(b, i, u, row) or k < 0:
        return FALSE
    b[0].slot_move[u, k, i] = row
    b[0].slot_used[u, k, i] = 0
    b[0].slot_disabled[u, k, i] = 0
    b[0].slot_pp[u, k, i] = b[0].move[row, C.base_pp]
    if own == M.mimic:
        b[0].slot_virtual[u, k, i] = 1
        if b[0].gen > 4:
            say(b, i, T.mimic, u, value=row)
            return UNDEF
        b[0].slot_pp[u, k, i] = wp.min(b[0].move[row, C.base_pp], 5)
    else:
        b[0].slot_virtual[u, k, i] = 0
        slot = active(b, i, u)
        b[0].moves[u, slot, k, i] = row
        b[0].pp[u, slot, k, i] = b[0].move[row, C.base_pp]
        if b[0].gen > 4:
            say(b, i, T.active_move, u, what=FX.move + M.sketch, value=row)
            return UNDEF
    say(b, i, T.active_move, u, what=FX.move + M.mimic, value=row)  # Sketch too says Mimic
    return UNDEF


@wp.func(inline=False)
def copy_crit_volatiles(b: Batch, i: int, u: int, t: int, row: int):
    """Transform and Psych Up take over Focus Energy and Laser Focus. (Dragon Cheer needs an ally.)"""
    if b[0].gen < 6:
        return
    remove(b, i, u, V.focusenergy)
    remove(b, i, u, V.gmaxchistrike)
    remove(b, i, u, V.laserfocus)
    if has(b, i, t, V.focusenergy):
        add_volatile(b, i, u, V.focusenergy, u, FX.move + row)
    if has(b, i, t, V.gmaxchistrike) and hp(b, i, u) > 0:  # nobody is told
        put(b, i, u, V.gmaxchistrike, 0)
        set_data(b, i, u, V.gmaxchistrike, data(b, i, t, V.gmaxchistrike))
    if has(b, i, t, V.laserfocus):
        add_volatile(b, i, u, V.laserfocus, u, FX.move + row)


@wp.func
def transform(b: Batch, i: int, u: int, t: int, cause: int) -> int:
    """``transformInto``"""
    if fainted(b, i, t) or (b[0].transformed[t, i] != 0 and b[0].gen > 1) or b[0].disguise[t, active(b, i, t), i] + b[0].disguise[u, active(b, i, u), i] != 0:
        return FALSE
    if b[0].gen > 4 and (has(b, i, t, V.substitute) or b[0].transformed[u, i] != 0):
        return FALSE
    looks = b[0].species_table[b[0].forme[t, i], 0]
    if b[0].forme[t, i] == S.eternatuseternamax:
        return FALSE
    if ((looks == 1017 or looks == 1024) and tera_of(b, i, u) + tera_of(b, i, t) != 0) or is_stellar(b, i, u):
        return FALSE
    own = b[0].own_forme[u, i] + 0
    set_forme(b, i, u, b[0].forme[t, i])
    b[0].own_forme[u, i] = own
    b[0].transformed[u, i] = 1
    for k in range(2):
        kind = b[0].types[t, k, i] + 0
        if b[0].gen > 4:
            if plated(b, i, t):
                kind = own_type(b, i, t, k)
        b[0].types[u, k, i] = kind
        b[0].seen_types[u, k, i] = b[0].seen_types[t, k, i]
    see_tera(b, i, u)
    b[0].extra_type[u, i] = b[0].extra_type[t, i]
    b[0].weight[u, i] = b[0].weight[t, i]
    b[0].times_attacked[u, active(b, i, u), i] = b[0].times_attacked[t, active(b, i, t), i]
    for k in range(5):
        b[0].stat[u, k, i] = b[0].stat[t, k, i]
        b[0].modified[u, k, i] = b[0].modified[t, k, i]
    if b[0].gen < 5:
        b[0].hidden_type_now[u, i] = b[0].hidden_type_now[t, i]
        b[0].hidden_power_now[u, i] = b[0].hidden_power_now[t, i]
    for k in range(MOVES):
        row = b[0].slot_move[t, k, i] + 0
        b[0].slot_move[u, k, i] = row
        b[0].slot_used[u, k, i] = 0
        b[0].slot_disabled[u, k, i] = 0
        b[0].slot_virtual[u, k, i] = 1
        b[0].slot_pp[u, k, i] = 0
        if row >= 0:
            b[0].slot_pp[u, k, i] = wp.min(b[0].move[row, C.base_pp], 5)
    for stat in range(7):
        b[0].boosts[u, stat, i] = b[0].boosts[t, stat, i]
    copy_crit_volatiles(b, i, u, t, M.transform)
    say(b, i, T.transform, u, by=t, cause=cause)
    if b[0].gen < 3:
        return TRUE
    if b[0].gen > 4:
        old = b[0].ability[u, i] + 0
        leave_ability(b, i, u)
        b[0].ability[u, i] = b[0].ability[t, i]
        b[0].ability_data[u, i] = 0
        if b[0].ability[u, i] != old:
            start_ability(b, i, u)
        return TRUE
    new_ability(b, i, u, b[0].ability[t, i] + 0, -1, 0)
    number = b[0].species_table[b[0].forme[u, i], 0]
    item = held(b, i, u)
    if number == 487:
        shape = wp.where(item == I.griseousorb, S.giratinaorigin, S.giratina)
        if b[0].forme[u, i] != shape:
            set_forme(b, i, u, shape)
            say(b, i, T.forme, u, value=shape)
    elif number == 493:
        shape = b[0].plate_forme[b[0].item_table[item, IC.plate]]
        if b[0].forme[u, i] != shape:
            set_forme(b, i, u, shape)
            say(b, i, T.forme, u, value=shape)
    return TRUE


@wp.func
def new_ability(b: Batch, i: int, s: int, ability: int, by: int, cause: int):
    """End the old ability and start a new one, which can be Trace. Without a ``cause`` nothing is told."""
    leave_ability(b, i, s)
    if cause != 0:
        say(b, i, T.new_ability, s, what=ability, by=by, value=b[0].ability[s, i], cause=cause)
    b[0].ability[s, i] = ability
    b[0].ability_data[s, i] = 0
    if b[0].gen > 3:
        start_ability(b, i, s)


@wp.func
def swap_abilities(b: Batch, i: int, u: int, t: int) -> int:
    """``skillSwap``"""
    own = b[0].ability[u, i] + 0
    theirs = b[0].ability[t, i] + 0
    if fainted(b, i, u) or fainted(b, i, t) or has(b, i, u, V.dynamax) or has(b, i, t, V.dynamax) or (own == theirs
            and b[0].gen < 6) or b[0].ability_table[own, AC.failskillswap] + b[0].ability_table[theirs,
            AC.failskillswap] != 0:
        return FALSE
    for s in range(2):
        if b[0].gen < 5 and held(b, i, s) == I.griseousorb and not ignores_item(b, i, s):
            return FALSE
    if ability_shielded(b, i, t, u, 0):
        return NULL
    if ability_shielded(b, i, u, u, 0):
        return NULL
    say(b, i, T.skill_swap, u, what=theirs, by=t, value=own)
    end_ability(b, i, u)
    end_ability(b, i, t)
    b[0].ability[u, i] = theirs
    b[0].ability[t, i] = own
    b[0].ability_data[u, i] = 0
    b[0].ability_data[t, i] = 0
    if b[0].gen == 3:
        return UNDEF
    if hp(b, i, t) > 0 or b[0].gen > 4:
        start_ability(b, i, t)
    if hp(b, i, u) > 0 or b[0].gen > 4:
        start_ability(b, i, u)
    return UNDEF


@wp.func
def swap_items(b: Batch, i: int, u: int, t: int) -> int:
    """Trick and Switcheroo"""
    theirs = take_item(b, i, t, u)
    own = take_item(b, i, u, u)
    failed = theirs == FALSE or own == FALSE or (theirs == 0 and own == 0)
    if mv(b, i, C.row) == M.switcheroo and b[0].gen < 8:
        failed = held(b, i, t) != 0 or held(b, i, u) != 0 or (theirs <= 0 and own <= 0)
    if b[0].gen > 4 and not failed:  # each side must also be allowed to receive
        failed = (own > 0 and keeps_item(b, i, own, t, u)) or (theirs > 0 and keeps_item(b, i, theirs, u, t))
    if failed:
        if theirs > 0:
            b[0].item[t, active(b, i, t), i] = theirs
        if own > 0:
            b[0].item[u, active(b, i, u), i] = own
        return FALSE
    effect = move_effect(b, i)
    say(b, i, T.active, u, what=FX.move + M.trick, by=t)
    if own > 0:
        set_item(b, i, t, own)
        say(b, i, T.got, t, what=own, cause=effect)
    else:
        say(b, i, T.lost_silent, t, what=theirs, cause=effect)
    if theirs > 0:
        set_item(b, i, u, theirs)
        say(b, i, T.got, u, what=theirs, cause=effect)
    else:
        say(b, i, T.lost_silent, u, what=own, cause=effect)
    return UNDEF


@wp.func
def swap_stages(b: Batch, i: int, u: int, t: int, first: int, second: int):
    for stat in range(7):
        if (first < 0 and second < 0) or stat == first or stat == second:
            own = b[0].boosts[u, stat, i] + 0
            b[0].boosts[u, stat, i] = b[0].boosts[t, stat, i]
            b[0].boosts[t, stat, i] = own
    say(b, i, T.swapboost, u, by=t, cause=move_effect(b, i))


@wp.func
def set_hp(b: Batch, i: int, s: int, value: int):
    """``sethp``"""
    if hp(b, i, s) > 0:
        b[0].hp[s, active(b, i, s), i] = wp.clamp(value, 1, max_hp(b, i, s))


@wp.func
def trap(b: Batch, i: int, u: int, t: int) -> int:
    """Block, Mean Look and Spider Web: the trap lasts while the user stays"""
    if hp(b, i, t) == 0 or hp(b, i, u) == 0 or has(b, i, t, V.trapped):
        return FALSE
    if condition_immune(b, i, t, V.trapped):
        return FALSE
    put(b, i, t, V.trapped, 0)
    say(b, i, T.start, t, what=V.trapped)
    if b[0].gen > 4 and has(b, i, u, V.trapper):
        return UNDEF
    condition_immune(b, i, u, V.trapper)
    put(b, i, u, V.trapper, 0)
    return TRUE


@wp.func
def sunlight_heal(b: Batch, i: int, s: int) -> int:
    sky = sky_for(b, i, s)
    full = max_hp(b, i, s)
    if b[0].gen < 3:
        part = wp.where(sky == V.sunnyday, 1, wp.where(sky != 0, 4, 2))
        heal_plain(b, i, s, full // part, move_effect(b, i))
        return UNDEF
    if b[0].gen > 4:
        factor = 2048
        if sky == V.sunnyday:
            factor = 2732
        elif sky != 0:
            factor = 1024
        if heal_plain(b, i, s, modify(full, factor), move_effect(b, i)) <= 0:
            say(b, i, T.fail_heal, s)
            return wp.where(b[0].gen < 8, NULL, NOT_FAIL)
        return TRUE
    amount = full // 2
    if sky == V.sunnyday:
        amount = 2 * full // 3
    elif sky != 0:
        amount = full // 4
    heal_plain(b, i, s, amount, move_effect(b, i))
    return UNDEF


@wp.func
def fling_item(b: Batch, i: int, u: int, t: int, item: int):
    """What a flung item does to the target"""
    if item == I.mentalherb:
        if remove(b, i, t, V.attract):
            say(b, i, T.attract_end, t, cause=item)
    elif item == I.whiteherb:
        low = bool(False)
        for stat in range(7):
            low = low or b[0].boosts[t, stat, i] < 0
        if low:
            lift_stages(b, i, t)
            say(b, i, T.restored, t)
    elif not ignores_item(b, i, t):
        eat_effect(b, i, t, item, u)
    if is_berry(b, item) and (b[0].item_table[item, IC.eaten] != 0 or ignores_item(b, i, t)):
        eaten(b, i, t, item, u, False)
    if b[0].item_table[item, IC.eaten] != 0:
        b[0].ate_berry[t, active(b, i, t), i] = 1


@wp.func
def terrain_type(b: Batch, terrain: int) -> int:
    if terrain == V.electricterrain:
        return b[0].electric + 0
    if terrain == V.grassyterrain:
        return b[0].grass + 0
    return wp.where(terrain == V.mistyterrain, b[0].fairy, b[0].psychic)


@wp.func
def tidy_up(b: Batch, i: int, u: int) -> int:
    success = bool(False)
    for s in range(2):
        if remove(b, i, s, V.substitute):
            success = True
    for turn in range(2):
        s = wp.where(turn == 0, u, 1 - u)
        for k in range(5, 10):
            if has(b, i, s, BLOWN_AWAY[k]):
                end(b, i, s, BLOWN_AWAY[k])
                say(b, i, T.side_tidied, s, what=BLOWN_AWAY[k])
                success = True
    if success:
        say(b, i, T.active, u, what=FX.move + M.tidyup)
    change = Stages()
    change[ATK] = 1
    change[SPE] = 1
    if truthy(boost(b, i, u, change, u, FX.move + M.tidyup, True)):
        success = True
    return wp.where(success, TRUE, FALSE)


@wp.func
def copy_types(b: Batch, i: int, u: int, t: int) -> int:
    """Reflect Type"""
    number = b[0].species_table[b[0].forme[u, i], 0]
    if number == 493 or number == 773 or tera_of(b, i, u) != 0:
        return FALSE
    lost = b[0].no_type + 1
    first = type_of(b, i, t, 0)
    second = type_of(b, i, t, 1)
    if first == lost:
        first = b[0].no_type + 0
    if second == lost:
        second = b[0].no_type + 0
    if first == b[0].no_type:
        first = second
        second = b[0].no_type + 0
    if first == b[0].no_type:
        if b[0].extra_type[t, i] == 0:
            return FALSE
        first = b[0].normal + 0
    say(b, i, T.types_copied, u, by=t)
    b[0].types[u, 0, i] = first
    b[0].types[u, 1, i] = second
    b[0].extra_type[u, i] = b[0].extra_type[t, i]
    return UNDEF


@wp.func
def burn_type(b: Batch, i: int, u: int, kind: int):
    """Burn Up and Double Shock use up the user's type"""
    lost = b[0].no_type + 1
    first = type_of(b, i, u, 0)
    second = type_of(b, i, u, 1)
    if set_type(b, i, u, wp.where(first == kind, lost, first)):
        b[0].types[u, 1, i] = wp.where(second == kind, lost, second)
        see_types(b, i, u)
    say(b, i, T.types_burned, u, what=move_effect(b, i), value=type_of(b, i, u, 0), cause=type_of(b, i, u, 1) + 32 * b[0].extra_type[u, i])


@wp.func
def type_code(b: Batch, i: int, u: int, t: int, row: int) -> int:
    """``onHit`` of moves that change the target's types"""
    FALSE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if row == M.soak or row == M.magicpowder:
        kind = wp.where(row == M.soak, b[0].water, b[0].psychic)
        changed = not (only_type(b, i, t, kind) and b[0].gen > 5)
        if changed:
            changed = set_type(b, i, t, kind)
        if not changed:
            if row == M.magicpowder:
                return FALSE
            say(b, i, T.fail, t)
            return NULL
        say(b, i, T.typechange, t, value=kind)
    elif row == M.reflecttype:
        return copy_types(b, i, u, t)
    else:
        kind = wp.where(row == M.forestscurse, b[0].grass, b[0].ghost)
        if has_type(b, i, t, kind) or tera_of(b, i, t) != 0:
            return FALSE
        b[0].extra_type[t, i] = 1 + kind
        say(b, i, T.type_added, t, value=kind, cause=FX.move + row)
    return UNDEF


@wp.func
def heal_code(b: Batch, i: int, u: int, t: int, row: int) -> int:
    """``onHit`` of moves that heal"""
    effect = FX.move + row
    if row == M.strengthsap:
        if b[0].boosts[t, ATK, i] == -6:
            return FALSE
        attack = seen_stat(b, i, t, ATK)
        change = Stages()
        change[ATK] = -1
        worked = boost(b, i, t, change, u, effect, True) == TRUE
        healed = heal(b, i, u, attack, t, effect) > 0
        return wp.where(worked or healed, TRUE, FALSE)
    if row == M.purify:
        if not cure_status(b, i, t):
            if b[0].gen == 7:
                return FALSE
            fail(b, i, u)
            return NOT_FAIL
        heal_plain(b, i, u, (max_hp(b, i, u) + 1) // 2, effect)
        return UNDEF
    if row == M.junglehealing or row == M.lunarblessing:
        healed = heal_plain(b, i, t, modify(max_hp(b, i, t), 1024), effect) > 0
        cured = cure_status(b, i, t)
        return wp.where(healed or cured, TRUE, FALSE)
    if row == M.takeheart:
        change = Stages()
        change[SPA] = 1
        change[SPD] = 1
        worked = boost(b, i, u, change, u, effect, False) == TRUE
        cured = cure_status(b, i, u)
        return wp.where(worked or cured, TRUE, FALSE)
    amount = (base_max_hp(b, i, t) + 1) // 2
    if row == M.healpulse and b[0].gen > 5 and has_ability(b, i, u, A.megalauncher):
        amount = modify(base_max_hp(b, i, t), 3072)
    elif row == M.floralhealing and b[0].terrain[i] == V.grassyterrain:
        amount = modify(base_max_hp(b, i, t), 2732)
    elif row == M.shoreup:
        amount = modify(max_hp(b, i, t), wp.where(weather(b, i) == V.sandstorm, 2732, 2048))
    if heal_from(b, i, t, amount, u, effect) > 0:
        return TRUE
    if b[0].gen == 5:
        return FALSE
    say(b, i, T.fail_heal, t)
    return wp.where(b[0].gen < 8, NULL, NOT_FAIL)


@wp.func
def average_stats(b: Batch, i: int, u: int, t: int, first: int, second: int):
    """Guard Split and Power Split"""
    for turn in range(2):
        k = wp.where(turn == 0, first, second)
        mean = (b[0].stat[u, k, i] + b[0].stat[t, k, i]) // 2
        b[0].stat[u, k, i] = mean
        b[0].stat[t, k, i] = mean


@wp.func
def instruct(b: Batch, i: int, u: int, t: int) -> int:
    """Instruct: the target uses its last move again at once"""
    row = b[0].last_move[t, i] + 0
    if row < 0 or (b[0].last_powered[t, i] & (IS_Z | IS_MAX)) != 0 or has(b, i, t, V.dynamax):
        return FALSE
    if b[0].move[row, C.failinstruct] + b[0].move[row, C.charge] + b[0].move[row, C.recharge] != 0:
        return FALSE
    if has(b, i, t, V.beakblast) or has(b, i, t, V.focuspunch) or has(b, i, t, V.shelltrap):
        return FALSE
    k = find_move(b, i, t, row)
    if k >= 0:
        if b[0].slot_pp[t, k, i] <= 0:
            return FALSE
    say(b, i, T.instructed, t, by=u)
    slot = active(b, i, t)
    early = head_start(b, i, t, row)
    if row == M.pursuit or row == M.counter or row == M.mirrorcoat or row == M.chillyreception:  # Showdown puts first what comes before these moves, not the move
        put_first(b, i, Action(wp.where(row == M.chillyreception, CHARGE_MOVE, BEFORE_MOVE), 0, action_speed(b, i, t), t, slot, row))
    else:
        put_first(b, i, Action(FIRST_MOVE, move_priority(b, i, t, row) + early, action_speed(b, i, t), t, slot, row))
    return UNDEF


@wp.func
def newer_code(b: Batch, i: int, u: int, t: int, row: int) -> int:
    """``onHit`` of status moves that came after Gen 4"""
    ATK; DEF; SPA; SPE; TRUE; FALSE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if row == M.soak or row == M.magicpowder or row == M.reflecttype or row == M.forestscurse or row == M.trickortreat:
        return type_code(b, i, u, t, row)
    if row == M.healpulse or row == M.floralhealing or row == M.junglehealing or row == M.lunarblessing or row == M.purify or row == M.shoreup or (
            row == M.strengthsap or row == M.takeheart):
        return heal_code(b, i, u, t, row)
    if row == M.simplebeam or row == M.entrainment:
        new = A.simple
        by = -1
        if row == M.entrainment:
            new = b[0].ability[u, i] + 0
            by = u
        changed = set_ability(b, i, t, new, by, FX.move + row)
        if changed == TRUE:
            return UNDEF
        return changed
    if row == M.doodle:
        theirs = b[0].ability[t, i] + 0
        drawn_up = int(FALSE)
        if b[0].ability_table[theirs, AC.failroleplay] == 0 and b[0].ability[u, i] != theirs:
            drawn_up = set_ability(b, i, u, theirs, -1, FX.move + row)
        if drawn_up != TRUE:
            if drawn_up == FALSE:
                say(b, i, T.fail, u)
            note(b, i, STILL)
            return NOT_FAIL
    elif row == M.bestow:
        if held(b, i, t) != 0:
            return FALSE
        item = take_item(b, i, u, u)
        if item <= 0:
            return FALSE
        given = False
        if not keeps_item(b, i, item, t, u):
            given = set_item(b, i, t, item)
        if not given:
            b[0].item[u, active(b, i, u), i] = item
            return FALSE
        say(b, i, T.got, t, what=item, by=u, cause=FX.move + row)
    elif row == M.corrosivegas:
        item = take_item(b, i, t, u)
        if item > 0:
            say(b, i, T.lost, t, what=item, by=u, cause=FX.move + row)
        else:
            say(b, i, T.fail_move, t, what=FX.move + row)
    elif row == M.stuffcheeks:
        if boost_one(b, i, u, DEF, 2, u, FX.move + row) != TRUE:
            return NULL
        force_eat(b, i, u, u)
    elif row == M.guardsplit or row == M.powersplit:
        if row == M.guardsplit:
            average_stats(b, i, u, t, DEF, SPD)
        else:
            average_stats(b, i, u, t, ATK, SPA)
        say(b, i, T.active, u, what=FX.move + row, by=t)
    elif row == M.speedswap:
        fast = b[0].stat[t, SPE, i] + 0
        b[0].stat[t, SPE, i] = b[0].stat[u, SPE, i]
        b[0].stat[u, SPE, i] = fast
        say(b, i, T.active, u, what=FX.move + row, by=t)
    elif row == M.topsyturvy:
        turned = bool(False)
        for stat in range(7):
            turned = turned or b[0].boosts[t, stat, i] != 0
            b[0].boosts[t, stat, i] = -b[0].boosts[t, stat, i]
        if not turned:
            return FALSE
        say(b, i, T.invert, t, cause=FX.move + row)
    elif row == M.venomdrench:
        if status(b, i, t) != PSN and status(b, i, t) != TOX:
            return FALSE
        change = Stages()
        change[ATK] = -1
        change[SPA] = -1
        change[SPE] = -1
        return wp.where(boost(b, i, t, change, u, FX.move + row, False) == TRUE, TRUE, FALSE)
    elif row == M.instruct:
        return instruct(b, i, u, t)
    elif row == M.shedtail:
        direct_damage(b, i, u, (max_hp(b, i, u) + 1) // 2, T.damage)
    elif row == M.partingshot:
        change = Stages()
        change[ATK] = -1
        change[SPA] = -1
        worked = boost(b, i, t, change, u, FX.move + row, False) == TRUE
        if not worked and b[0].gen > 6 and not has_ability(b, i, t, A.mirrorarmor):
            set_mv(b, i, C.self_switch, 0)
        return TRUE  # so the move has not failed if nobody can come in
    return UNDEF


@wp.func
def suppress(b: Batch, i: int, u: int, t: int):
    """Core Enforcer takes away the ability of a target that has already acted"""
    if b[0].ability_table[b[0].ability[t, i], AC.cantsuppress] != 0 or b[0].newly_switched[t, i] != 0 or will_move(b, i, t) >= 0 or has_item(b, i, t,
            I.abilityshield):
        return
    if add_volatile(b, i, t, V.gastroacid, u, FX.move + M.coreenforcer) == TRUE:
        clear_gas(b, i, t)


@wp.func
def side_code(b: Batch, i: int, u: int, row: int) -> int:
    """``onHitSide``: Gear Up and Magnetic Flux"""
    if row != M.gearup and row != M.magneticflux:
        return UNDEF
    if not has_ability(b, i, u, A.plus) and not has_ability(b, i, u, A.minus):
        return FALSE
    change = Stages()
    if row == M.gearup:
        change[ATK] = 1
        change[SPA] = 1
    else:
        change[DEF] = 1
        change[SPD] = 1
    return wp.where(boost(b, i, u, change, u, FX.move + row, True) == TRUE, TRUE, FALSE)


@wp.func(inline=False)
def old_drum(b: Batch, i: int, u: int) -> int:
    """Belly Drum of Gen 2: without the HP it raises Attack two stages and then fails"""
    ATK; FALSE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    stage = b[0].boosts[u, ATK, i] + 0
    if stage >= 6:
        return FALSE
    if 2 * hp(b, i, u) <= max_hp(b, i, u):
        gained = 0
        if old_stat(b, i, u, ATK, False, True, False) != 999:
            gained = wp.min(2, 6 - stage)
        b[0].boosts[u, ATK, i] = stage + gained
        say(b, i, wp.where(gained > 0, T.boost_silent, T.boost), u, what=ATK, value=gained)
        if gained > 0:
            hint(b, i, HINT.drum, 0)
        return FALSE
    direct_damage(b, i, u, max_hp(b, i, u) // 2, T.damage)
    now = int(stage)
    while now < 6:
        b[0].boosts[u, ATK, i] = now
        now = wp.min(now + 2, 6)
        if old_stat(b, i, u, ATK, False, True, False) >= 999:
            now -= 1
            break
    b[0].boosts[u, ATK, i] = stage
    if now == stage:
        say(b, i, T.boost, u, what=ATK)
    else:
        boost_one(b, i, u, ATK, now - stage, u, FX.move + M.bellydrum)
    return UNDEF


@wp.func
def status_code(b: Batch, i: int, u: int, t: int, row: int) -> int:
    """``onHit`` of moves that change items, types, abilities, HP or stages. UNDEF means it worked or did nothing worth telling."""
    ATK; TRUE; SLP  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if row == M.trick or row == M.switcheroo:
        return swap_items(b, i, u, t)
    if row == M.transform:
        return transform(b, i, u, t, 0)
    if row == M.skillswap:
        return swap_abilities(b, i, u, t)
    if row == M.roleplay:
        if b[0].gen < 5 and held(b, i, u) == I.griseousorb and not ignores_item(b, i, u):
            return FALSE
        if hp(b, i, u) == 0 or (b[0].gen > 4 and b[0].ability_table[b[0].ability[t, i], AC.cantsuppress] != 0):
            return FALSE
        if ability_shielded(b, i, u, t, FX.move + M.roleplay):
            return NULL
        new_ability(b, i, u, b[0].ability[t, i] + 0, t, FX.move + M.roleplay)
        return UNDEF
    if row == M.worryseed:
        given = set_ability(b, i, t, A.insomnia, -1, FX.move + M.worryseed)
        if given != TRUE:
            return given
        if status(b, i, t) == SLP:
            cure_status(b, i, t)
        return UNDEF
    if row == M.mimic:
        return learn(b, i, u, t, M.mimic, C.failmimic)
    if row == M.sketch and b[0].gen < 3:
        write(b, i, T.nothing, -1, 0, -1, 0, 0)
        return UNDEF
    if row == M.sketch:
        return learn(b, i, u, t, M.sketch, C.nosketch)
    if row == M.camouflage and b[0].gen == 5:
        return change_type(b, i, u, b[0].ground)
    if row == M.camouflage:
        natural = b[0].normal + 0
        if b[0].terrain[i] != 0:
            natural = terrain_type(b, b[0].terrain[i])
        if only_type(b, i, u, natural) or b[0].gen < 5 and has_type(b, i, u, natural):
            return FALSE
        return change_type(b, i, u, natural)
    if row == M.autotomize and b[0].gen > 5:
        if b[0].weight[u, i] > 1:
            lighten(b, i, u)
        return UNDEF
    if row == M.tidyup:
        return tidy_up(b, i, u)
    if row == M.allyswitch:
        say(b, i, T.fail_move, u, what=FX.move + row)
        note(b, i, STILL)
        return NOT_FAIL
    if row == M.conversion:
        return conversion(b, i, u)
    if row == M.conversion2:
        return conversion_two(b, i, u, t)
    if row == M.acupressure:
        return raise_random(b, i, u)
    if row == M.recycle:
        item = b[0].last_item[u, i] + 0
        if held(b, i, u) != 0 or item == 0:
            return FALSE
        b[0].last_item[u, i] = 0
        say(b, i, T.got, u, what=item, cause=FX.move + M.recycle)
        set_item(b, i, u, item)
    elif row == M.refresh:
        if status(b, i, u) == 0 or status(b, i, u) == SLP or status(b, i, u) == FRZ:
            return FALSE
        cure_status(b, i, u)
    elif row == M.spite and b[0].gen < 4:
        drawn = 2 + roll(b, i, 4)
        if b[0].last_move[t, i] < 0:
            return FALSE
        if deduct_pp(b, i, t, b[0].last_move[t, i], drawn) == 0:
            return FALSE
        write(b, i, T.spite, ref(b, i, t), FX.move + row, drawn, b[0].last_move[t, i], 0)
    elif row == M.spite:
        if b[0].last_move[t, i] < 0 or (b[0].last_powered[t, i] & IS_Z) != 0:
            return FALSE
        taken = deduct_pp(b, i, t, b[0].last_move[t, i], 4)
        if taken == 0:
            return FALSE
        write(b, i, T.spite, ref(b, i, t), FX.move + row, taken, b[0].last_move[t, i], 0)
    elif row == M.swallow:
        layers = data(b, i, u, V.stockpile)
        amount = max_hp(b, i, u)
        if layers < 3:
            amount = modify(amount, 1024 * layers)
        if heal_plain(b, i, u, amount, FX.move + M.swallow) <= 0:
            say(b, i, T.fail_heal, u)
            end_stockpile(b, i, u)
            return wp.where(b[0].gen < 8, NULL, NOT_FAIL)
        end_stockpile(b, i, u)
        return TRUE
    elif row == M.clangoroussoul:
        direct_damage(b, i, u, 33 * max_hp(b, i, u) // 100, T.damage)
    elif row == M.filletaway:
        direct_damage(b, i, u, max_hp(b, i, u) // 2, T.damage)
    elif row == M.afteryou or row == M.quash:
        return FALSE
    elif row == M.bellydrum and b[0].gen < 3:
        return old_drum(b, i, u)
    elif row == M.bellydrum:
        if 2 * hp(b, i, u) <= max_hp(b, i, u) or b[0].boosts[u, ATK, i] >= 6 or max_hp(b, i, u) == 1:
            return FALSE
        direct_damage(b, i, u, max_hp(b, i, u) // 2, T.damage)
        boost_one(b, i, u, ATK, 12, u, FX.move + M.bellydrum)
    elif row == M.painsplit:
        plain = plain_hp(b, i, t, hp(b, i, t))
        mean = wp.max((plain + hp(b, i, u)) // 2, 1)
        set_hp(b, i, t, hp(b, i, t) - plain + mean)
        say(b, i, T.split_silent, t)
        set_hp(b, i, u, mean)
        say(b, i, T.split, u)
    elif row == M.psychup:
        for stat in range(7):
            b[0].boosts[u, stat, i] = b[0].boosts[t, stat, i]
        copy_crit_volatiles(b, i, u, t, row)
        say(b, i, T.copyboost, u, by=t, cause=FX.move + row)
    elif row == M.heartswap:
        swap_stages(b, i, u, t, -1, -1)
    elif row == M.guardswap:
        swap_stages(b, i, u, t, DEF, SPD)
    elif row == M.powerswap:
        swap_stages(b, i, u, t, ATK, SPA)
    elif row == M.rest:
        if status(b, i, u) == SLP and b[0].gen < 3:
            say(b, i, T.status, u, cause=FX.move + M.rest)
        else:
            result = set_status(b, i, u, SLP, u, FX.move + M.rest)
            if result != TRUE:
                return wp.where(b[0].gen < 3, UNDEF, result)
        b[0].status_time[u, active(b, i, u), i] = 3
        b[0].sleep_time[u, active(b, i, u), i] = wp.where(b[0].gen == 3, 0, 3)
        heal_plain(b, i, u, max_hp(b, i, u), FX.move + M.rest)
    return UNDEF


@wp.func
def call_code(b: Batch, i: int, u: int, row: int) -> int:
    """``onHit`` of moves that use another move"""
    if row == M.assist:
        return assist(b, i, u)
    if row == M.metronome:
        return metronome(b, i, u)
    if row == M.mirrormove:
        return mirror_move(b, i, u)
    if row == M.naturepower:
        return call_move(b, i, nature_move(b, i), u, M.naturepower, FROM_HIT)
    if row == M.sleeptalk:
        return sleep_talk(b, i, u)
    if row == M.copycat:
        last = b[0].battle_last_move[i]
        if last == -1:
            return wp.where(b[0].gen == 5, FALSE, UNDEF)
        if last < 0 or (b[0].battle_last_powered[i] & IS_Z) != 0:
            return FALSE
        if b[0].move[last, C.failcopycat] != 0 or not usable_here(b, i, u, last):
            return FALSE
        return call_move(b, i, last, u, M.copycat, FROM_HIT)
    return UNDEF


@wp.func
def defog(b: Batch, i: int, u: int, t: int) -> int:
    """Defog from Gen 6, which also clears the hazards of the user's side"""
    worked = bool(False)
    if not has(b, i, t, V.substitute) or mv(b, i, C.infiltrates) != 0:
        worked = boost_one(b, i, t, EVASION, -1, u, FX.move + M.defog) == TRUE
    for turn in range(2):
        s = wp.where(turn == 0, t, u)
        for k in range(10):
            hazard = k > 4
            if has(b, i, s, BLOWN_AWAY[k]) and (hazard or turn == 0):
                end(b, i, s, BLOWN_AWAY[k])
                if hazard:
                    write(b, i, T.side_blown, ref(b, i, s), BLOWN_AWAY[k], ref(b, i, u), 0, FX.move + M.defog)
                    worked = True
    if b[0].gen > 7:
        clear_terrain(b, i)
    return wp.where(worked, UNDEF, FALSE)


@wp.func
def drowse(b: Batch, i: int, u: int, t: int):
    """G-Max Snooze"""
    if status(b, i, t) == 0 and not condition_immune(b, i, t, V.slp):
        if roll(b, i, 2) != 0:
            add_volatile(b, i, t, V.yawn, u, FX.move + M.gmaxsnooze)


@wp.func
def hit_code(b: Batch, i: int, u: int, t: int) -> int:
    """The move's ``onHit``"""
    PAR; FRZ; BRN  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if mv(b, i, C.item) != 0:
        fling_item(b, i, u, t, mv(b, i, C.item))
        return UNDEF
    if row == M.gmaxsnooze:
        drowse(b, i, u, t)
    elif row == M.clearsmog:
        for stat in range(7):
            b[0].boosts[t, stat, i] = 0
        say(b, i, T.clear, t)
    elif row == M.sappyseed:
        if not has_type(b, i, t, b[0].grass):
            add_volatile(b, i, t, V.leechseed, u, FX.move + row)
    elif row == M.freezyfrost:
        write(b, i, T.clear_all, -1, 0, -1, 0, 0)
        for s in range(2):
            if not fainted(b, i, s):
                for stat in range(7):
                    b[0].boosts[s, stat, i] = 0
    elif row == M.shellsidearm:
        hint(b, i, wp.where(mv(b, i, C.category) == 0, HINT.physical, HINT.special), 0)
    elif row == M.steelroller or row == M.splinteredstormshards:
        clear_terrain(b, i)
    elif row == M.coreenforcer:
        suppress(b, i, u, t)
    elif row == M.incinerate:
        item = held(b, i, t)
        if b[0].item_table[item, IC.berry] != 0 or (b[0].item_table[item, IC.gem] != 0 and b[0].gen > 5):
            if take_item(b, i, t, u) > 0:
                say(b, i, T.lost, t, what=item, cause=FX.move + row)
    elif row == M.skydrop:
        if hp(b, i, t) > 0:
            say(b, i, T.sky_drop_end, t)
    elif row == M.thousandwaves:
        if b[0].in_play[u, i] != 0:
            trap(b, i, u, t)
    elif row == M.jawlock:
        trap(b, i, t, u)
        trap(b, i, u, t)
    elif row == M.smellingsalts:
        if status(b, i, t) == PAR:
            cure_status(b, i, t)
    elif row == M.wakeupslap:
        if status(b, i, t) == SLP:
            cure_status(b, i, t)
    elif row == M.bugbite or row == M.pluck:
        item = held(b, i, t)
        if hp(b, i, u) > 0 and b[0].item_table[item, IC.berry] != 0:
            if take_item(b, i, t, u) > 0:
                say(b, i, T.stolen, t, what=item, by=u, value=row)
                if not ignores_item(b, i, u):
                    eat_effect(b, i, u, item, u)
                if b[0].item_table[item, IC.eaten] != 0 or ignores_item(b, i, u):
                    eaten(b, i, u, item, u, True)
                if b[0].item_table[item, IC.eaten] != 0:
                    b[0].ate_berry[u, active(b, i, u), i] = 1
    elif row == M.furycutter and b[0].gen < 4:
        add_volatile(b, i, u, V.furycutter, u, FX.move + row)
    elif row == M.triattack and b[0].gen < 3:
        set_mv(b, i, C.status_roll, wp.vec3i(PAR, FRZ, BRN)[roll(b, i, 3)])
    elif row == M.payday:
        if b[0].gen < 5:
            write(b, i, T.pay_day, -1, 0, -1, 0, 0)
    if mv(b, i, C.category) != 2:
        return UNDEF
    if shields(row):
        add_volatile(b, i, u, V.stall, u, FX.move + row)
    elif row == M.substitute:
        direct_damage(b, i, u, max_hp(b, i, u) // 4, T.damage)
    elif row == M.batonpass:
        if bench_left(b, i, u) == 0:
            fail(b, i, u)
            return NOT_FAIL
    elif row == M.curse:
        if mv(b, i, C.skips_hit) == 0:
            direct_damage(b, i, u, max_hp(b, i, u) // 2, T.damage)
    elif row == M.healbell or row == M.aromatherapy:
        if not cure_team(b, i, u, row == M.healbell):
            return FALSE
    elif row == M.moonlight or row == M.morningsun or row == M.synthesis:
        return sunlight_heal(b, i, u)
    elif row == M.defog and b[0].gen > 5:
        return defog(b, i, u, t)
    elif row == M.defog:
        if not has(b, i, t, V.substitute):
            boost_one(b, i, t, EVASION, -1, u, FX.move + row)
        for k in range(10):
            clear_side(b, i, t, BLOWN_AWAY[k], FX.move + row)
    elif row == M.lockon or row == M.mindreader:
        if hp(b, i, u) > 0:
            condition_immune(b, i, u, V.lockon)
            if not has(b, i, u, V.lockon):
                put(b, i, u, V.lockon, 2)
                b[0].by[u, V.lockon - CB, i] = active(b, i, t)
        say(b, i, T.active, u, what=FX.move + row, by=t)
    elif row == M.block or row == M.meanlook or row == M.spiderweb:
        return trap(b, i, u, t)
    else:
        result = call_code(b, i, u, row)
        if result == UNDEF and b[0].gen > 4:
            result = newer_code(b, i, u, t, row)
        if result != UNDEF:
            return result
        return status_code(b, i, u, t, row)
    return UNDEF


@wp.func
def hit_field_code(b: Batch, i: int, u: int) -> int:
    """``onHitField``: Haze and Perish Song"""
    FALSE; TRUE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if row == M.courtchange:
        moved = bool(False)
        for k in range(16):
            c = SWAPPED[k] - CB
            if b[0].on[0, c, i] != 0 or b[0].on[1, c, i] != 0:
                moved = True
                since = b[0].on[0, c, i] + 0
                turns = b[0].turns[0, c, i] + 0
                layers = b[0].data[0, c, i] + 0
                by = b[0].by[0, c, i] + 0
                b[0].by[0, c, i] = b[0].by[1, c, i]
                b[0].by[1, c, i] = by
                b[0].on[0, c, i] = b[0].on[1, c, i]
                b[0].turns[0, c, i] = b[0].turns[1, c, i]
                b[0].data[0, c, i] = b[0].data[1, c, i]
                b[0].on[1, c, i] = since
                b[0].turns[1, c, i] = turns
                b[0].data[1, c, i] = layers
        if not moved:
            return FALSE
        write(b, i, T.swap_sides, -1, 0, -1, 0, 0)
        say(b, i, T.active, u, what=FX.move + row)
    elif row == M.teatime:
        ready = wp.vec2i(0, 0)
        for s in range(2):
            if fainted(b, i, s):
                continue
            if out_of_reach(b, i, u, s):
                say(b, i, T.miss, u, by=s)
            elif try_hit_event(b, i, u, s) == TRUE:
                ready[s] = b[0].item_table[held(b, i, s), IC.berry]
        write(b, i, T.tea, -1, 0, -1, 0, 0)
        if ready[0] + ready[1] == 0:
            say(b, i, T.fail_move, u, what=FX.move + row)
            note(b, i, STILL)
            return NOT_FAIL
        for s in range(2):
            if ready[s] != 0:
                force_eat(b, i, s, u)
    elif row == M.rototiller:
        ready = wp.vec2i(0, 0)
        airborne = bool(False)
        for s in range(2):
            if fainted(b, i, s):
                continue
            if not grounded(b, i, s, has_item(b, i, s, I.ringtarget)):
                say(b, i, T.immune, s)
                airborne = True
            elif has_type(b, i, s, b[0].grass):
                ready[s] = 1
        if ready[0] + ready[1] == 0 and not airborne:
            return FALSE
        change = Stages()
        change[ATK] = 1
        change[SPA] = 1
        for s in range(2):
            if ready[s] != 0:
                boost(b, i, s, change, u, FX.move + row, False)
    elif row == M.flowershield:
        worked = bool(False)
        guards = has(b, i, 1 - u, V.maxguard) and not fainted(b, i, 1 - u) and has_type(b, i, 1 - u, b[0].grass)
        if guards:
            say(b, i, T.active, 1 - u, what=FX.move + M.maxguard)
        for s in range(2):
            if not fainted(b, i, s) and has_type(b, i, s, b[0].grass) and not (guards and s != u):
                if boost_one(b, i, s, DEF, 1, u, FX.move + row) == TRUE:
                    worked = True
        return wp.where(worked, TRUE, FALSE)
    elif row == M.haze:
        write(b, i, T.clear_all, -1, 0, -1, 0, 0)
        for s in range(2):
            if not fainted(b, i, s):
                for stat in range(7):
                    b[0].boosts[s, stat, i] = 0
                if hp(b, i, s) > 0 and b[0].gen == 4:
                    drop(b, i, s, V.focusenergy)
    elif row == M.perishsong:
        worked = bool(False)
        sung = bool(False)
        for s in range(2):
            if fainted(b, i, s):
                continue
            if out_of_reach(b, i, u, s):
                say(b, i, T.miss, u, by=s)
                worked = True
            elif try_hit_event(b, i, u, s) != TRUE:
                worked = True
            elif not has(b, i, s, V.perishsong):
                add_volatile(b, i, s, V.perishsong, u, FX.move + M.perishsong)
                say(b, i, T.perish_silent, s)
                worked = True
                sung = True
        if not worked:
            return FALSE
        if sung:
            write(b, i, T.perish_song, -1, 0, -1, 0, 0)
    return UNDEF


# What answers a hit


@wp.func
def hit_event(b: Batch, i: int, u: int, t: int):
    """The ``Hit`` event"""
    ATK  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    h = Handlers()
    h = add_pokemon(b, i, h, EV.Hit * PREFIXES + ON, t)
    if h.n == 0:
        return
    if h.n > 1:
        h = sort(b, i, h)
    harmful = mv(b, i, C.category) != 2
    for k in range(h.n):
        effect = effect_of(h, k)
        if skipped(b, i, effect, t):
            continue
        if effect == A.angerpoint:
            if hp(b, i, t) > 0 and mv(b, i, C.crit) != 0:
                boost_one(b, i, t, ATK, 12, t, effect)
        elif effect == I.stickybarb:
            if b[0].absent[i] == 0 and u != t and makes_contact(b, i, u, t, 0):
                if held(b, i, u) == 0:
                    if take_item(b, i, t, t) > 0:
                        set_item(b, i, u, I.stickybarb)
        elif effect == I.enigmaberry:
            if mv(b, i, C.type_mod) > 0:
                if eat_item(b, i, t):
                    heal_from(b, i, t, base_max_hp(b, i, t) // 4, u, I.enigmaberry)
        elif shield_volatile(effect):
            if (mv(b, i, C.powered) & STRONG) != 0 and b[0].absent[i] == 0:
                if makes_contact(b, i, u, t, 0):
                    strike_back(b, i, u, t, effect)
        elif effect == V.focuspunch:
            if harmful:
                set_data(b, i, t, V.focuspunch, 1)
        elif effect == V.beakblast:
            if b[0].absent[i] == 0 and makes_contact(b, i, u, t, 0):
                try_status(b, i, u, BRN, t, effect)
        elif effect == V.shelltrap:
            if u != t and mv(b, i, C.category) == 0:
                set_data(b, i, t, V.shelltrap, 1)
                place = will_move(b, i, t)
                if place >= 0:
                    a = queued(b, i, place)
                    remove_action(b, i, place)
                    a[0] = FIRST_MOVE
                    put_first(b, i, a)
        elif effect == V.rage:
            if harmful and u != t:
                boost_one(b, i, t, ATK, 1, t, effect)
        elif effect == A.owntempo:
            if mv(b, i, C.main_volatile) == V.confusion:
                say(b, i, T.immune_confusion, t, cause=effect)


@wp.func(inline=False)
def recoil_berry(b: Batch, i: int, u: int, t: int, effect: int):
    """Jaboca and Rowap Berry"""
    if b[0].absent[i] != 0:  # eaten, but an attacker that has left takes no damage
        if b[0].gen > 4 or b[0].base_ability[u, b[0].absent[i] - 1, i] != A.magicguard:  # later nobody has an ability on the bench
            eat_item(b, i, t)
        return
    if has_ability(b, i, u, A.magicguard):
        return
    if b[0].gen > 6 and hp(b, i, u) == 0:
        return
    if eat_item(b, i, t):
        damage(b, i, u, base_max_hp(b, i, u) // wp.where(has_ability(b, i, t, A.ripen), 4, 8), t, effect, b[0].gen < 7)


@wp.func(inline=False)
def newer_answer(b: Batch, i: int, u: int, t: int, effect: int, amount: int):
    """The ``DamagingHit`` handlers of abilities that came after Gen 4"""
    PSN; TOX; DEF; SPE; ATK  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    kind = mv(b, i, C.type)
    category = mv(b, i, C.category)
    touches = False
    if b[0].absent[i] == 0 and mv(b, i, C.contact) != 0:
        tells = effect == A.gooey or effect == A.tanglinghair or effect == A.ironbarbs
        if effect == A.lingeringaroma or effect == A.mummy:
            tells = b[0].ability[u, i] != effect and b[0].ability_table[b[0].ability[u, i], AC.cantsuppress] == 0
        touches = makes_contact(b, i, u, t, wp.where(tells, effect, 0))
    if effect == A.illusion:
        drop_disguise(b, i, t)
    elif effect == A.poisontouch or effect == A.toxicchain:  # the attacker's
        if has_ability(b, i, t, A.shielddust) or has_item(b, i, t, I.covertcloak) or (
                effect == A.poisontouch and not makes_contact(b, i, t, u, 0)):  # Showdown asks for the Protective Pads of the target
            return
        if roll(b, i, 10) < 3:
            try_status(b, i, t, wp.where(effect == A.poisontouch, PSN, TOX), u, effect)
    elif effect == A.cottondown:
        if hp(b, i, u) > 0 or not fainted(b, i, u):
            say(b, i, T.ability, t, what=effect)
            slow = Stages()
            slow[SPE] = -1
            boost(b, i, u, slow, t, effect, True)
    elif effect == A.gooey or effect == A.tanglinghair:
        if touches:
            say(b, i, T.ability, t, what=effect)
            slow = Stages()
            slow[SPE] = -1
            boost(b, i, u, slow, t, effect, True)
    elif effect == A.cursedbody:
        if not has(b, i, u, V.disable) and mv(b, i, C.futuremove) == 0 and mv(b, i, C.row) != M.struggle and (mv(b, i, C.powered) & IS_MAX) == 0:
            if roll(b, i, 10) < 3:
                add_volatile(b, i, u, V.disable, t, effect)
    elif effect == A.electromorphosis:
        add_volatile(b, i, t, V.charge, t, effect)
    elif effect == A.windpower:
        if mv(b, i, C.wind) != 0:
            add_volatile(b, i, t, V.charge, t, effect)
    elif effect == A.innardsout:
        if hp(b, i, t) == 0 and b[0].absent[i] == 0:
            damage(b, i, u, plain_hp(b, i, t, amount + mv(b, i, C.total_damage)), t, effect, False)
    elif effect == A.ironbarbs:
        if touches:
            damage(b, i, u, base_max_hp(b, i, u) // 8, t, effect, b[0].gen < 7)
    elif effect == A.justified:
        if kind == b[0].dark:
            boost_one(b, i, t, ATK, 1, u, effect)
    elif effect == A.lingeringaroma or effect == A.mummy:
        old = b[0].ability[u, i] + 0
        if touches and hp(b, i, u) > 0 and old != effect and b[0].ability_table[old, AC.cantsuppress] == 0:
            if not ability_shielded(b, i, u, t, effect):
                leave_ability(b, i, u)
                say(b, i, T.mummified, t, what=effect, by=u, value=old)
                b[0].ability[u, i] = effect
                b[0].ability_data[u, i] = 0
    elif effect == A.perishbody:
        if touches and not has(b, i, u, V.perishsong):
            say(b, i, T.ability, t, what=effect)
            add_volatile(b, i, u, V.perishsong, t, effect)
            add_volatile(b, i, t, V.perishsong, t, effect)
    elif effect == A.rattled:
        if kind == b[0].dark or kind == b[0].bug or kind == b[0].ghost:
            boost_one(b, i, t, SPE, 1, u, effect)
    elif effect == A.sandspit:
        set_weather(b, i, V.sandstorm, t, True)
    elif effect == A.seedsower:
        set_terrain(b, i, V.grassyterrain, t, effect)
    elif effect == A.stamina:
        boost_one(b, i, t, DEF, 1, u, effect)
    elif effect == A.steamengine:
        if kind == b[0].water or kind == b[0].fire:
            boost_one(b, i, t, SPE, 6, u, effect)
    elif effect == A.thermalexchange:
        if kind == b[0].fire:
            boost_one(b, i, t, ATK, 1, u, effect)
    elif effect == A.toxicdebris:
        if category == 0 and (not has(b, i, u, V.toxicspikes) or data(b, i, u, V.toxicspikes) < 2):
            say(b, i, T.active, t, what=effect)
            add_side(b, i, u, V.toxicspikes, t)
    elif effect == A.wanderingspirit:
        if touches:
            swap_abilities(b, i, u, t)
    elif effect == A.watercompaction:
        if kind == b[0].water:
            boost_one(b, i, t, DEF, 2, u, effect)
    elif effect == A.weakarmor:
        if category == 0:
            change = Stages()
            change[DEF] = -1
            change[SPE] = wp.where(b[0].gen < 7, 1, 2)
            boost(b, i, t, change, t, effect, False)


@wp.func
def spit_out(b: Batch, i: int, u: int, t: int):
    """Gulp Missile"""
    PAR; DEF  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if hp(b, i, u) == 0 or b[0].absent[i] != 0 or semi_invulnerable(b, i, t):
        return
    now = b[0].forme[t, i] + 0
    if now != S.cramorantgulping and now != S.cramorantgorging:
        return
    damage(b, i, u, base_max_hp(b, i, u) // 4, t, A.gulpmissile, False)
    if now == S.cramorantgulping:
        change = Stages()
        change[DEF] = -1
        boost(b, i, u, change, t, A.gulpmissile, True)
    else:
        try_status(b, i, u, PAR, t, FX.move + mv(b, i, C.row))
    change_forme(b, i, t, S.cramorant, T.forme, 0)


@wp.func(inline=False)
def answer_item(b: Batch, i: int, u: int, t: int, item: int):
    """The ``DamagingHit`` handlers of items that came after Gen 4"""
    kind = mv(b, i, C.type)
    if item == I.airballoon:
        pop_balloon(b, i, t)
    elif item == I.rockyhelmet:
        if mv(b, i, C.contact) != 0 and (b[0].gen < 7 or makes_contact(b, i, u, t, 0)):
            damage(b, i, u, base_max_hp(b, i, u) // 6, t, item, b[0].gen < 7)
    elif item == I.weaknesspolicy:
        if mv(b, i, C.type_mod) > 0 and mv(b, i, C.fixed_damage) == 0 and not works_out_damage(mv(b, i, C.row)):
            use_item(b, i, t)
    elif (item == I.absorbbulb or item == I.luminousmoss) and kind == b[0].water:
        use_item(b, i, t)
    elif (item == I.cellbattery and kind == b[0].electric) or (item == I.snowball and kind == b[0].ice):
        use_item(b, i, t)


@wp.func
def works_out_damage(row: int) -> bool:
    """Moves with a ``damageCallback``"""
    return row == M.endeavor or row == M.superfang or row == M.counter or row == M.mirrorcoat or row == M.finalgambit or row == M.naturesmadness or (
        row == M.ruination or row == M.metalburst or row == M.comeuppance or row == M.psywave or row == M.guardianofalola)


@wp.func
def contact_draw(b: Batch, i: int, ability: int) -> bool:
    """Whether an ability answers contact: 30%, but a third of the time in Gen 3 and 10% for its Effect Spore"""
    if b[0].gen > 3:
        return roll(b, i, 10) < 3
    return roll(b, i, wp.where(ability == A.effectspore, 10, 3)) < 1


@wp.func
def damaging_hit_event(b: Batch, i: int, u: int, t: int, amount: int):
    """The ``DamagingHit`` event"""
    PAR; PSN; SLP  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    h = Handlers()
    h = add_pokemon(b, i, h, EV.DamagingHit * PREFIXES + ON, t)
    if b[0].absent[i] == 0 and b[0].gen > 4:
        h = add_pokemon(b, i, h, EV.DamagingHit * PREFIXES + SOURCE, u)
    if h.n == 0:
        return
    if h.n > 1:
        h = sort_stable(b, h, False)
    kind = mv(b, i, C.type)
    category = mv(b, i, C.category)
    contact = mv(b, i, C.contact) != 0
    for k in range(h.n):
        effect = effect_of(h, k)
        if effect == V.frz and status(b, i, t) != FRZ:
            continue
        if skipped(b, i, effect, holder_of(h, k)):
            continue
        if effect == A.gulpmissile:
            spit_out(b, i, u, t)
        elif effect < ITEM_BASE and b[0].ability_table[effect, AC.answers] != 0:
            newer_answer(b, i, u, t, effect, amount)
        elif effect == V.frz:
            if b[0].gen == 3 and mv(b, i, C.row) >= 0:
                kind = b[0].move[mv(b, i, C.row), C.type]  # Hidden Power and Weather Ball do not count
            if kind == b[0].fire and category != 2:
                cure_status(b, i, t)
        elif effect == V.counter or effect == V.mirrorcoat:
            if category == wp.where(effect == V.counter, 0, 1) and u != t:
                set_data(b, i, t, effect, 2 * amount)
        elif effect == A.colorchange:
            if amount > 0 and hp(b, i, t) > 0 and category != 2 and kind != b[0].no_type:
                if not has_type(b, i, t, kind):
                    if set_type(b, i, t, kind):
                        say(b, i, T.typechange, t, value=kind, cause=effect)
        elif effect == I.jabocaberry or effect == I.rowapberry:
            if category == int(effect == I.rowapberry) and (b[0].gen < 7 or (b[0].absent[i] == 0 and hp(b, i, u) > 0)):
                recoil_berry(b, i, u, t, effect)
        elif effect >= ITEM_BASE and effect < CB:
            answer_item(b, i, u, t, effect)
        elif contact:
            if effect == A.aftermath and hp(b, i, t) != 0:
                continue
            if not makes_contact(b, i, u, t, wp.where(effect == A.aftermath or effect == A.roughskin, effect, 0)):
                continue
            if effect == A.aftermath:
                if hp(b, i, t) == 0:
                    damage(b, i, u, base_max_hp(b, i, u) // 4, t, effect, b[0].gen < 7)
            elif amount > 0 or b[0].gen > 4:
                if effect == A.roughskin:
                    damage(b, i, u, base_max_hp(b, i, u) // wp.where(b[0].gen == 3, 16, 8), t, effect, b[0].gen == 5 or b[0].gen == 6)
                elif effect == A.effectspore and b[0].gen > 4:
                    if not fainted(b, i, u) and not (b[0].gen > 5 and condition_immune(b, i, u, V.powder)):
                        draw_ = roll(b, i, 100)
                        if draw_ < 11:
                            try_status(b, i, u, SLP, t, effect)
                        elif draw_ < 21:
                            try_status(b, i, u, PAR, t, effect)
                        elif draw_ < 30:
                            try_status(b, i, u, PSN, t, effect)
                elif contact_draw(b, i, effect):
                    if effect == A.cutecharm:
                        add_volatile(b, i, u, V.attract, t, effect)
                    elif effect == A.flamebody:
                        try_status(b, i, u, BRN, t, effect)
                    elif effect == A.poisonpoint:
                        try_status(b, i, u, PSN, t, effect)
                    elif effect == A.static:
                        try_status(b, i, u, PAR, t, effect)
                    elif effect == A.effectspore:
                        pick = roll(b, i, 3)
                        new = SLP
                        if pick == 1:
                            new = PAR
                        elif pick == 2:
                            new = PSN
                        try_status(b, i, u, new, t, effect)


@wp.func
def leave_behind(b: Batch, i: int, u: int, row: int):
    """What moves do to the field once they hit, a Substitute included"""
    if row == M.icespinner:
        clear_terrain(b, i)
    else:
        add_side(b, i, 1 - u, wp.where(row == M.ceaselessedge, V.spikes, V.stealthrock), u)


@wp.func
def after_hit_code(b: Batch, i: int, u: int, t: int):
    """``onAfterHit``: Thief, Covet, Knock Off and Rapid Spin"""
    row = mv(b, i, C.row)
    slot = active(b, i, t)
    if row == M.rapidspin or row == M.mortalspin:
        if mv(b, i, C.sheer) == 0:
            spin(b, i, u)
    elif (row == M.ceaselessedge or row == M.stoneaxe) and mv(b, i, C.sheer) != 0:
        return
    elif row == M.ceaselessedge or row == M.stoneaxe or row == M.icespinner:
        leave_behind(b, i, u, row)
    elif row == M.knockoff and b[0].gen > 4:
        item = take_item(b, i, t, t)
        if item > 0:
            say(b, i, T.lost, t, what=item, by=u, cause=FX.move + row)
    elif row == M.knockoff:
        item = held(b, i, t)
        if item != 0:
            if can_take(b, i, t, u, item):
                b[0].item[t, slot, i] = 0
                b[0].knocked_off[t, slot, i] = 1
                say(b, i, T.lost, t, what=item, by=u, cause=FX.move + row)
                if (b[0].hinted[i] & 1) == 0:
                    b[0].hinted[i] = b[0].hinted[i] | 1
                    hint(b, i, HINT.knockoff, 0)
    elif row == M.thief or row == M.covet:
        if held(b, i, u) == 0 and not has(b, i, u, V.gem):
            item = take_item(b, i, t, u)
            if item > 0:
                if not set_item(b, i, u, item):
                    b[0].item[t, slot, i] = item
                else:
                    if row == M.thief:
                        say(b, i, T.lost_silent, t, what=item, by=u, cause=FX.move + row)
                    say(b, i, T.got, u, what=item, by=t, cause=FX.move + row)


# Substitute


@wp.func
def recoil(b: Batch, i: int, u: int, done: int):
    """``applyRecoilDamage``, which rounds from Gen 5"""
    if b[0].gen > 4:
        before = hp(b, i, u)
        if mv(b, i, C.struggle) != 0:
            direct_damage(b, i, u, (base_max_hp(b, i, u) + 2) // 4, T.struggled)
        elif mv(b, i, C.own_recoil) != 0:
            damage(b, i, u, (max_hp(b, i, u) + 1) // 2, u, wp.where(mv(b, i, C.own_recoil) == 1, move_effect(b, i), FX.recoil), False)
        elif mv(b, i, C.recoil_num) != 0:
            half = mv(b, i, C.recoil_den)
            damage(b, i, u, wp.max((2 * done * mv(b, i, C.recoil_num) + half) // (2 * half), 1), u, FX.recoil, False)
        emergency_exit(b, i, u, before)
        return
    if mv(b, i, C.struggle) != 0:
        direct_damage(b, i, u, base_max_hp(b, i, u) // 4, T.struggled)
    elif mv(b, i, C.recoil_num) != 0:
        damage(b, i, u, wp.max(done * mv(b, i, C.recoil_num) // mv(b, i, C.recoil_den), 1), u, FX.recoil, False)


@wp.func
def hit_substitute_modern(b: Batch, i: int, u: int, t: int) -> int:
    dealt = get_damage(b, i, u, t, True)
    if dealt < 0:
        fail(b, i, u)
        return NULL
    left = data(b, i, t, V.substitute)
    taken = wp.min(100 * dealt + mv(b, i, C.cents), left)
    set_data(b, i, t, V.substitute, left - taken)
    if taken == left:
        if mv(b, i, C.ohko) != 0:
            write(b, i, T.ohko, -1, 0, -1, 0, 0)
        end(b, i, t, V.substitute)
    else:
        say(b, i, T.sub_hit, t)
    if taken > 0:
        recoil(b, i, u, taken // 100)
    if mv(b, i, C.drain_num) != 0:
        den = 100 * mv(b, i, C.drain_den)
        heal(b, i, u, (taken * mv(b, i, C.drain_num) + den - 1) // den, t, FX.drain)
    row = mv(b, i, C.row)
    sheer = mv(b, i, C.sheer) != 0
    if (row == M.rapidspin or row == M.mortalspin) and hp(b, i, u) > 0:
        if not sheer:
            spin(b, i, u)
    elif (row == M.ceaselessedge or row == M.stoneaxe or row == M.icespinner) and hp(b, i, u) > 0:
        if not sheer:
            leave_behind(b, i, u, row)
    elif row == M.steelroller or row == M.splinteredstormshards:
        clear_terrain(b, i)
    elif row == M.coreenforcer:
        suppress(b, i, u, t)
    elif mv(b, i, C.row) == M.shellsidearm:
        hint(b, i, wp.where(mv(b, i, C.category) == 0, HINT.physical, HINT.special), 0)
    pop_balloon(b, i, t)
    return TRUE


@wp.func(inline=False)
def old_substitute(b: Batch, i: int, u: int, t: int) -> int:
    """The Substitute's ``onTryPrimaryHit``: TRUE if the move passes it, NULL if it does nothing, 0 if the Substitute took the hit"""
    TRUE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if shields(row):
        say(b, i, T.fail, u)
        return NULL
    if u == t and b[0].absent[i] == 0:
        return TRUE
    if row == M.twineedle and mv(b, i, C.kingsrock) == 2:
        set_mv(b, i, C.secondaries, mv(b, i, C.secondaries) - 1)
        set_mv(b, i, C.kingsrock, 1)
    if mv(b, i, C.drain_num) != 0:
        say(b, i, T.miss_plain, u)
        hint(b, i, HINT.drain, 0)
        return NULL
    if mv(b, i, C.category) == 2:
        if row == M.swagger:
            set_mv(b, i, C.main_volatile, 0)
        lowers = any_stage(stages_at(b, i, _STAGES)) and row != M.swagger
        if lowers or mv(b, i, C.main_status) != 0 or mv(b, i, C.main_volatile) == V.confusion or row == M.leechseed or row == M.lockon or (
                row == M.mindreader or row == M.nightmare or row == M.painsplit or row == M.sketch):
            say(b, i, T.sub_block, t, what=FX.move + row)
            return NULL
        return TRUE
    amount = mv(b, i, C.fixed_damage) + 0
    if mv(b, i, C.futuremove) == 0:
        amount = get_damage(b, i, u, t, True)
    if amount <= 0:
        return NULL
    left = data(b, i, t, V.substitute) - 100 * amount  # in hundredths
    set_data(b, i, t, V.substitute, left)
    if left <= 0:
        end(b, i, t, V.substitute)
    else:
        say(b, i, T.sub_hit, t)
    if mv(b, i, C.recoil_num) != 0:
        damage(b, i, u, 1, t, FX.recoil, False)
    return 0


@wp.func
def hit_substitute(b: Batch, i: int, u: int, t: int) -> int:
    """The Substitute's ``onTryPrimaryHit``: NULL if the move cannot hurt it, else TRUE. Its HP are in hundredths."""
    if b[0].gen > 4:
        return hit_substitute_modern(b, i, u, t)
    if b[0].gen < 3:
        return wp.where(old_substitute(b, i, u, t) == NULL, NULL, TRUE)
    amount = 0
    if mv(b, i, C.futuremove) != 0:
        amount = mv(b, i, C.fixed_damage)
    else:
        amount = get_damage(b, i, u, t, True)
    if amount < 0:
        fail(b, i, u)
        return NULL
    left = data(b, i, t, V.substitute)
    taken = wp.min(100 * amount + mv(b, i, C.cents), left)
    set_data(b, i, t, V.substitute, left - taken)
    if taken == left:
        end(b, i, t, V.substitute)
        add_volatile(b, i, t, V.substitutebroken, u, 0)
        set_data(b, i, t, V.substitutebroken, mv(b, i, C.row))
    else:
        say(b, i, T.sub_hit, t)
    if mv(b, i, C.ohko) != 0:
        write(b, i, T.ohko, -1, 0, -1, 0, 0)
    if taken > 0:
        recoil(b, i, u, taken // 100)
    if mv(b, i, C.drain_num) != 0:
        den = 100 * mv(b, i, C.drain_den)
        heal(b, i, u, (taken * mv(b, i, C.drain_num) + den - 1) // den, t, FX.drain)
    if has_ability(b, i, t, A.angerpoint) and not suppressed(b, i, t, A.angerpoint) and hp(b, i, t) > 0 and mv(b, i, C.crit) != 0:
        b[0].boosts[t, ATK, i] = 6
        say(b, i, T.setboost, t, value=12, cause=A.angerpoint)
    return TRUE


# One hit


@wp.func
def stages_at(b: Batch, i: int, column: int) -> Stages:
    change = Stages()
    for stat in range(7):
        change[stat] = b[0].mv[column + stat, i]
    return change


@wp.func
def any_stage(change: Stages) -> bool:
    return change[0] != 0 or change[1] != 0 or change[2] != 0 or change[3] != 0 or change[4] != 0 or change[5] != 0 or change[6] != 0


@wp.func
def clear_sides(b: Batch, i: int, u: int):
    """G-Max Wind Rage"""
    for turn in range(2):
        s = wp.where(turn == 0, 1 - u, u)
        for k in range(10):
            if has(b, i, s, BLOWN_AWAY[k]) and (k > 4 or turn == 0):
                end(b, i, s, BLOWN_AWAY[k])
                if k > 4:
                    write(b, i, T.side_blown, ref(b, i, s), BLOWN_AWAY[k], ref(b, i, u), 0, FX.move + M.gmaxwindrage)
    clear_terrain(b, i)


@wp.func(inline=False)
def g_max_effect(b: Batch, i: int, u: int, row: int):
    """The ``self`` part of a G-Max Move"""
    SLP; PAR; PSN; SPE; EVASION  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    t = 1 - u
    effect = FX.move + row
    up = hp(b, i, t) > 0
    if row == M.gmaxcannonade:
        add_side(b, i, t, V.gmaxcannonade, u)
    elif row == M.gmaxvinelash:
        add_side(b, i, t, V.gmaxvinelash, u)
    elif row == M.gmaxvolcalith:
        add_side(b, i, t, V.gmaxvolcalith, u)
    elif row == M.gmaxwildfire:
        add_side(b, i, t, V.gmaxwildfire, u)
    elif row == M.gmaxsteelsurge:
        add_side(b, i, t, V.gmaxsteelsurge, u)
    elif row == M.gmaxstonesurge:
        add_side(b, i, t, V.stealthrock, u)
    elif row == M.gmaxresonance:
        add_side(b, i, u, V.auroraveil, u)
    elif row == M.gmaxwindrage:
        clear_sides(b, i, u)
    elif row == M.gmaxgravitas:
        start_field(b, i, V.gravity, u)
    elif row == M.gmaxchistrike:
        add_volatile(b, i, u, V.gmaxchistrike, u, effect)
    elif row == M.gmaxfinale:
        heal_from(b, i, u, max_hp(b, i, u) // 6, u, effect)
    elif row == M.gmaxreplenish:
        if roll(b, i, 2) != 0:
            berry = b[0].last_item[u, i] + 0
            if held(b, i, u) == 0 and is_berry(b, berry):
                b[0].last_item[u, i] = 0
                say(b, i, T.got, u, what=berry, cause=effect)
                set_item(b, i, u, berry)
    elif row == M.gmaxsweetness:
        for position in range(b[0].size[u, i]):
            slot = b[0].order[u, position, i]
            if b[0].hp[u, slot, i] != 0 and b[0].status[u, slot, i] != 0:
                if position == 0:
                    cure_status(b, i, u)
                else:
                    write(b, i, T.cured, 16 * u + slot, 0, -1, 0, 0)
                    b[0].status[u, slot, i] = 0
    elif up:
        if row == M.gmaxbefuddle:
            pick = roll(b, i, 3)
            try_status(b, i, t, wp.where(pick == 0, SLP, wp.where(pick == 1, PAR, PSN)), u, effect)
        elif row == M.gmaxstunshock:
            try_status(b, i, t, wp.where(roll(b, i, 2) == 0, PAR, PSN), u, effect)
        elif row == M.gmaxmalodor:
            try_status(b, i, t, PSN, u, effect)
        elif row == M.gmaxvoltcrash:
            try_status(b, i, t, PAR, u, effect)
        elif row == M.gmaxcentiferno or row == M.gmaxsandblast:
            add_volatile(b, i, t, V.partiallytrapped, u, effect)
        elif row == M.gmaxcuddle:
            add_volatile(b, i, t, V.attract, u, effect)
        elif row == M.gmaxgoldrush or row == M.gmaxsmite:
            add_volatile(b, i, t, V.confusion, u, effect)
        elif row == M.gmaxmeltdown:
            if not has(b, i, t, V.dynamax):
                add_volatile(b, i, t, V.torment, u, effect)
        elif row == M.gmaxterror:
            trap(b, i, u, t)
        elif row == M.gmaxfoamburst:
            boost_one(b, i, t, SPE, -2, u, effect)
        elif row == M.gmaxtartness:
            boost_one(b, i, t, EVASION, -1, u, effect)
        elif row == M.gmaxdepletion:
            last = b[0].last_move[t, i] + 0
            if last >= 0 and (b[0].last_powered[t, i] & IS_Z) == 0:
                taken = deduct_pp(b, i, t, last, 2)
                if taken != 0:
                    write(b, i, T.spite, ref(b, i, t), effect, taken, last, 0)


@wp.func(inline=False)
def max_effect(b: Batch, i: int, u: int, row: int):
    """The ``self`` part of a Max Move"""
    ATK; DEF; SPA; SPD; SPE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    t = 1 - u
    effect = FX.move + row
    raised = int(-1)
    lowered = int(-1)
    if row == M.maxairstream:
        raised = SPE
    elif row == M.maxknuckle:
        raised = ATK
    elif row == M.maxooze:
        raised = SPA
    elif row == M.maxquake:
        raised = SPD
    elif row == M.maxsteelspike:
        raised = DEF
    elif row == M.maxdarkness:
        lowered = SPD
    elif row == M.maxflutterby:
        lowered = SPA
    elif row == M.maxphantasm:
        lowered = DEF
    elif row == M.maxstrike:
        lowered = SPE
    elif row == M.maxwyrmwind:
        lowered = ATK
    elif row == M.maxflare:
        set_weather(b, i, V.sunnyday, u, False)
    elif row == M.maxgeyser:
        set_weather(b, i, V.raindance, u, False)
    elif row == M.maxhailstorm:
        set_weather(b, i, V.hail, u, False)
    elif row == M.maxrockfall:
        set_weather(b, i, V.sandstorm, u, False)
    elif row == M.maxlightning:
        set_terrain(b, i, V.electricterrain, u, 0)
    elif row == M.maxmindstorm:
        set_terrain(b, i, V.psychicterrain, u, 0)
    elif row == M.maxovergrowth:
        set_terrain(b, i, V.grassyterrain, u, 0)
    elif row == M.maxstarfall:
        set_terrain(b, i, V.mistyterrain, u, 0)
    else:
        g_max_effect(b, i, u, row)
    if raised >= 0:
        boost_one(b, i, u, raised, 1, u, effect)
    if lowered >= 0 and hp(b, i, t) > 0:
        boost_one(b, i, t, lowered, -1, u, effect)


@wp.func
def has_self(b: Batch, i: int) -> bool:
    """Whether the move data has a ``self`` part"""
    row = mv(b, i, C.row)
    spins = row == M.rapidspin and b[0].gen < 5
    return mv(b, i, C.main_self_volatile) != 0 or any_stage(stages_at(b, i, _SELF)) or spins or (
        row == M.psychoshift or row == M.batonpass or row == M.shedtail or row == M.burnup or row == M.doubleshock
        or row == M.baddybad or row == M.glitzyglow or row == M.sparklyswirl) or (
        (mv(b, i, C.powered) & IS_MAX) != 0 and row != M.maxguard and row != M.gmaxsnooze and row != M.gmaxdrumsolo and row != M.gmaxfireball
        and row != M.gmaxhydrosnipe and row != M.gmaxoneblow and row != M.gmaxrapidflow)


@wp.func(inline=False)
def self_part(b: Batch, i: int, u: int, part: int):
    """The ``self`` effect of the move (part 0) or of a secondary (1 and up)"""
    offset = part * EFFECT_SIZE
    change = stages_at(b, i, _SELF + offset)
    if any_stage(change):
        boost(b, i, u, change, u, move_effect(b, i), b[0].gen > 2)
    volatile = mv(b, i, C.main_self_volatile + offset)
    if volatile != 0:
        add_volatile(b, i, u, volatile, u, move_effect(b, i))
    if part == 0:
        row = mv(b, i, C.row)
        if row == M.rapidspin and b[0].gen < 5:
            spin(b, i, u)
        elif row == M.psychoshift:
            cure_status(b, i, u)
        elif row == M.batonpass or row == M.shedtail:
            b[0].skip_switch_out[u, i] = 1
        elif row == M.burnup:
            burn_type(b, i, u, b[0].fire)
        elif row == M.doubleshock:
            burn_type(b, i, u, b[0].electric)
        elif row == M.baddybad:
            add_side(b, i, u, V.reflect, u)
        elif row == M.glitzyglow:
            add_side(b, i, u, V.lightscreen, u)
        elif row == M.sparklyswirl:
            cure_team(b, i, u, False)
        elif (mv(b, i, C.powered) & IS_MAX) != 0:
            max_effect(b, i, u, row)


@wp.func
def secondary_code(b: Batch, i: int, u: int, t: int):
    """``onHit`` of a secondary effect"""
    BRN  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if row == M.triattack and b[0].gen < 3:
        try_status(b, i, t, mv(b, i, C.status_roll), u, move_effect(b, i))
    elif row == M.thief:
        if held(b, i, u) == 0 and not has(b, i, u, V.gem):
            item = take_item(b, i, t, u)
            if item > 0:
                if set_item(b, i, u, item):
                    say(b, i, T.got, u, what=item, by=t, cause=FX.move + row)
                else:
                    b[0].item[t, active(b, i, t), i] = item
    elif row == M.triattack or row == M.direclaw:
        choices = wp.vec3i(BRN, PAR, FRZ)
        if row == M.direclaw:
            choices = wp.vec3i(PSN, PAR, SLP)
        try_status(b, i, t, choices[roll(b, i, 3)], u, move_effect(b, i))
    elif row == M.alluringvoice:
        if b[0].raised_now[t, i] != 0:
            add_volatile(b, i, t, V.confusion, u, move_effect(b, i))
    elif row == M.burningjealousy:
        if b[0].raised_now[t, i] != 0:
            try_status(b, i, t, BRN, u, move_effect(b, i))
    elif row == M.anchorshot or row == M.spiritshackle:
        if b[0].in_play[u, i] != 0:
            trap(b, i, u, t)
    elif row == M.genesissupernova:
        set_terrain(b, i, V.psychicterrain, u, 0)
    elif row == M.throatchop:
        add_volatile(b, i, t, V.throatchop, u, move_effect(b, i))
    elif row == M.eeriespell and hp(b, i, t) > 0:
        last = b[0].last_move[t, i] + 0
        if last >= 0 and (b[0].last_powered[t, i] & IS_Z) == 0:
            taken = deduct_pp(b, i, t, last, 3)
            if taken != 0:
                write(b, i, T.spite, ref(b, i, t), FX.move + row, taken, last, 0)


@wp.func
def secondaries(b: Batch, i: int, u: int, t: int, real: bool):
    """``secondaries``. ``real`` is false when a Substitute took the hit."""
    if real and mv(b, i, C.secondaries) > 0 and b[0].ability[t, i] == A.shielddust and b[0].ability[u, i] == A.parentalbond:
        if b[0].absent[i] == 0 and b[0].speed[u, i] == b[0].speed[t, i]:  # both have a handler for them
            roll(b, i, 2)
    dusted = real and ((has_ability(b, i, t, A.shielddust) and not suppressed(b, i, t, A.shielddust)) or has_item(b, i, t, I.covertcloak))
    for k in range(MAX_SECONDARIES):
        if k >= mv(b, i, C.secondaries):
            break
        offset = (k + 1) * EFFECT_SIZE
        own = any_stage(stages_at(b, i, _SELF + offset)) or mv(b, i, C.main_self_volatile + offset) != 0
        if dusted and not own:
            continue
        change = stages_at(b, i, _STAGES + offset)
        chance = mv(b, i, C.chance_0 + k)
        if (own or any_stage(change)) and b[0].gen < 9:
            chance = chance % 256
        if mv(b, i, C.bond) != 0 and mv(b, i, C.hit) < 2 and mv(b, i, C.row) == M.secretpower and mv(b, i, C.main_volatile + offset) != V.flinch:
            continue
        if roll(b, i, 100) >= chance:
            continue
        if real:
            if any_stage(change) and not fainted(b, i, t):
                boost(b, i, t, change, u, move_effect(b, i), True)
            new = mv(b, i, C.main_status + offset)
            if new != 0:
                try_status(b, i, t, new, u, move_effect(b, i))
            volatile = mv(b, i, C.main_volatile + offset)
            if volatile != 0:
                add_volatile(b, i, t, volatile, u, move_effect(b, i))
            if mv(b, i, C.main_onhit + offset) != 0:
                secondary_code(b, i, u, t)
        if own:
            self_part(b, i, u, k + 1)


@wp.func
def field_like(target: int) -> bool:
    return target >= 2


@wp.func
def switch_out_flag(b: Batch, i: int, u: int):
    b[0].switch_flag[u, i] = mv(b, i, C.row) + 2  # 1 is a flag without a move


@wp.func
def main_effects(b: Batch, i: int, u: int, t: int, dealt: int, real: bool) -> wp.vec2i:
    """``runMoveEffects`` for the move itself: the hit's result, then whether anything happened. The first is CALL if the move uses another one."""
    did = int(UNDEF)
    target = mv(b, i, C.target)
    effect = move_effect(b, i)
    if real:
        change = stages_at(b, i, _STAGES)
        if any_stage(change) and not fainted(b, i, t):
            did = combine(did, boost(b, i, t, change, u, effect, False))
        if mv(b, i, C.heal_num) != 0 and not fainted(b, i, t):
            if hp(b, i, t) >= max_hp(b, i, t):
                say(b, i, T.fail_heal, t)
                note(b, i, STILL)
                return wp.vec2i(combine(dealt, FALSE), combine(dealt, NULL))
            part = base_max_hp(b, i, t) * mv(b, i, C.heal_num)
            if b[0].gen > 4:
                part += mv(b, i, C.heal_den) // 2
            gained = heal_plain(b, i, t, part // mv(b, i, C.heal_den), effect)
            if gained < 0:
                fail(b, i, u)
                return wp.vec2i(combine(dealt, FALSE), combine(dealt, NULL))
            did = TRUE
        new = mv(b, i, C.main_status)
        if new != 0:
            result = try_status(b, i, t, new, u, effect)
            if not truthy(result):
                return wp.vec2i(combine(dealt, FALSE), combine(dealt, NULL))
            did = combine(did, result)
        volatile = mv(b, i, C.main_volatile)
        if volatile != 0:
            added = add_volatile(b, i, t, volatile, u, effect)
            did = combine(did, added)
            if volatile == V.gastroacid and added == TRUE:
                clear_gas(b, i, t)
            if volatile == V.magiccoat:
                b[0].extra[t, V.magiccoat - CB, i] = mv(b, i, C.boosted)
        side = mv(b, i, C.side)
        if side != 0:
            did = combine(did, add_side(b, i, t, side, u))
        slot = mv(b, i, C.slot)
        if slot != 0:
            did = combine(did, add_slot(b, i, t, slot, u))
        sky = mv(b, i, C.weather)
        if sky != 0:
            did = combine(did, set_weather(b, i, sky, u, False))
        terrain = mv(b, i, C.terrain)
        if terrain != 0:
            did = combine(did, set_terrain(b, i, terrain, u, 0))
        field = mv(b, i, C.field)
        if field != 0:
            did = combine(did, start_field(b, i, field, u))
        if mv(b, i, C.force_switch) != 0:
            did = combine(did, wp.where(bench_left(b, i, t) > 0, TRUE, FALSE))
        if target == 2:
            did = combine(did, hit_field_code(b, i, u))
        elif target == 3:
            if mv(b, i, C.row) == M.quickguard or mv(b, i, C.row) == M.wideguard:
                add_volatile(b, i, u, V.stall, u, effect)
            did = combine(did, side_code(b, i, u, mv(b, i, C.row)))
        elif target != 3 and target != 4:
            result = hit_code(b, i, u, t)
            if result == CALL:
                return wp.vec2i(CALL, 0)
            did = combine(did, result)
            hit_event(b, i, u, t)
    if mv(b, i, C.selfdestruct) == 2 and dealt != FALSE:
        faint(b, i, u, u, effect)
    if mv(b, i, C.self_switch) != 0:
        if bench_left(b, i, u) > 0:
            did = TRUE
        else:
            did = combine(did, FALSE)
    if did == UNDEF:
        did = TRUE
    anything = combine(dealt, did)
    if did == NULL:
        did = FALSE
    return wp.vec2i(combine(dealt, did), anything)


@wp.func
def gulp(b: Batch, i: int, s: int):
    """Cramorant catches something."""
    change_forme(b, i, s, wp.where(2 * hp(b, i, s) <= max_hp(b, i, s), S.cramorantgorging, S.cramorantgulping), T.forme, 0)


@wp.func
def break_auras(b: Batch, i: int, u: int, t: int):
    """Aura Break and the user's Gem, in the ``TryPrimaryHit`` event"""
    gem = b[0].item_table[held(b, i, u), IC.gem]
    if b[0].ability[0, i] != A.aurabreak and b[0].ability[1, i] != A.aurabreak and gem == 0 and (b[0].ability[u, i] != A.gulpmissile
            or mv(b, i, C.row) != M.surf):
        return
    h = collect(b, i, EV.TryPrimaryHit, t, u)
    if h.n > 1:
        h = sort(b, i, h)
    for k in range(h.n):
        if effect_of(h, k) == A.aurabreak and u != t and mv(b, i, C.category) != 2:
            if not skipped(b, i, A.aurabreak, holder_of(h, k)):
                set_mv(b, i, C.aura_break, 1)
        elif effect_of(h, k) == A.gulpmissile:
            if mv(b, i, C.row) == M.surf and holder_of(h, k) == u and b[0].forme[u, i] == S.cramorant and not ignores_ability(b, i, u):
                gulp(b, i, u)
        elif effect_of(h, k) == held(b, i, u) and gem == 1 + mv(b, i, C.type) and u != t and mv(b, i, C.category) != 2:
            row = mv(b, i, C.row)
            if row != M.firepledge and row != M.grasspledge and row != M.waterpledge and not skipped(b, i, held(b, i, u), u):
                use_gem(b, i, u)


@wp.func(inline=False)
def spread_hit(b: Batch, i: int, u: int, t: int) -> int:
    """``spreadMoveHit`` for the move itself: an amount of damage, TRUE, NULL (nothing failed, nothing happened), FALSE, or CALL.

    ``mv[whole]`` tells whether the target itself took the hit, rather than nothing or its Substitute."""
    set_mv(b, i, C.whole, 0)
    fieldwide = field_like(mv(b, i, C.target))
    if not fieldwide:
        result = try_hit_code(b, i, u, t)
        if result == CALL:
            return CALL
        if result != TRUE:
            if result == FALSE:
                fail(b, i, u)
            return FALSE
    dealt = int(TRUE)
    real = True
    if not fieldwide:
        break_auras(b, i, u, t)
        if mv(b, i, C.row) == M.bide and u != t and b[0].gen > 4 and move_immune(b, i, t, b[0].normal, 0):
            say(b, i, T.immune, t)
    if not fieldwide and (u != t or b[0].absent[i] != 0) and mv(b, i, C.bypasssub) == 0 and has(b, i, t, V.substitute) and (
            mv(b, i, C.infiltrates) == 0 or b[0].gen < 6):
        if hit_substitute(b, i, u, t) == NULL:
            if mv(b, i, C.self_switch) != 0 and has_self(b, i) and hp(b, i, u) > 0:
                switch_out_flag(b, i, u)
            return NULL
        real = False
        if b[0].gen == 3:
            dealt = 0
    if real:
        if mv(b, i, C.futuremove) != 0 and b[0].gen < 5:
            dealt = mv(b, i, C.fixed_damage)
        else:
            dealt = get_damage(b, i, u, t, True)
        if dealt == NULL:
            dealt = FALSE
        if dealt >= 0:
            if hp(b, i, t) == 0:
                dealt = 0
            else:
                source = u
                dealt = damage(b, i, t, dealt, source, move_effect(b, i), False)
                if dealt > 0 and mv(b, i, C.drain_num) != 0:
                    half = wp.where(b[0].gen > 4, mv(b, i, C.drain_den) // 2, 0)
                    heal(b, i, u, wp.max((dealt * mv(b, i, C.drain_num) + half) // mv(b, i, C.drain_den), 1), t, FX.drain)
        if dealt == FALSE:
            real = False
    failed = dealt == FALSE or dealt == NULL
    anything = int(dealt)
    if not failed:
        outcome = main_effects(b, i, u, t, dealt, real)
        if outcome[0] == CALL:
            return CALL
        dealt = outcome[0]
        anything = outcome[1]
    if truthy(anything) or anything == 0 or has_self(b, i) or mv(b, i, C.selfdestruct) != 0:
        if mv(b, i, C.self_switch) != 0 and hp(b, i, u) > 0:
            switch_out_flag(b, i, u)
    elif anything == FALSE:
        fail(b, i, u)
    if not truthy(dealt) and dealt != 0:
        return dealt
    if has_self(b, i) and mv(b, i, C.self_dropped) == 0:
        if any_stage(stages_at(b, i, _SELF)):
            if roll(b, i, 100) < mv(b, i, C.self_chance):
                self_part(b, i, u, 0)
            if mv(b, i, C.max_hits) == 1:
                set_mv(b, i, C.self_dropped, 1)
        else:
            self_part(b, i, u, 0)
    if mv(b, i, C.secondaries) > 0:
        secondaries(b, i, u, t, real)
    if mv(b, i, C.force_switch) != 0 and real:
        if hp(b, i, t) > 0 and hp(b, i, u) > 0 and bench_left(b, i, t) > 0:
            if drags_out(b, i, t):
                b[0].force_switch[t, i] = 1
    if real:
        set_mv(b, i, C.whole, 1)
        if dealt >= 0 and b[0].gen > 4:
            before = hp(b, i, u)
            damaging_hit_event(b, i, u, t, dealt)
            if hp(b, i, u) > 0:
                after_hit_code(b, i, u, t)
            if hp(b, i, u) > 0 and b[0].absent[i] == 0:
                emergency_exit(b, i, u, before)
        elif dealt >= 0:
            if hp(b, i, u) > 0:
                after_hit_code(b, i, u, t)
            damaging_hit_event(b, i, u, t, dealt)
    return dealt


@wp.func
def drags_out(b: Batch, i: int, s: int) -> bool:
    """The ``DragOut`` event"""
    if has(b, i, s, V.dynamax):
        say(b, i, T.block, s, what=V.dynamax)
        return False
    if sky_dropped(b, i, s):
        return False
    if has_ability(b, i, s, A.guarddog) and not suppressed(b, i, s, A.guarddog):
        say(b, i, T.active, s, what=A.guarddog)
        return False
    if has_ability(b, i, s, A.suctioncups) and not suppressed(b, i, s, A.suctioncups):
        say(b, i, T.active, s, what=A.suctioncups)
        return False
    if has(b, i, s, V.ingrain):
        say(b, i, T.active, s, what=FX.move + M.ingrain)
        return False
    return True


@wp.func
def got_attacked(b: Batch, i: int, s: int, slot: int, dealt: int):
    """``gotAttacked``: remember the attack for Counter, Mirror Move, Revenge and the like"""
    b[0].clock[i] = b[0].clock[i] + 1
    b[0].attack_move[s, slot, i] = mv(b, i, C.row)
    b[0].attack_time[s, slot, i] = b[0].clock[i]
    b[0].attack_now[s, slot, i] = 1
    if dealt >= 0:
        b[0].damage_taken[s, slot, i] = dealt
        b[0].damage_time[s, slot, i] = b[0].clock[i]
        b[0].damaged_this_turn[s, slot, i] = wp.max(b[0].damaged_this_turn[s, slot, i], wp.where(dealt > 0, 2, 1))
