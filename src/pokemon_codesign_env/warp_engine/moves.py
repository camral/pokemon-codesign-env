"""Using a move: ``runMove`` and ``useMove`` with their events, the steps of ``trySpreadMoveHit``, and moves that land without being used (Bide,
Future Sight)."""

import warp as wp

from .damage import *  # noqa: F403
from .effects import *  # noqa: F403
from .events import *  # noqa: F403
from .hits import *  # noqa: F403
from .state import *  # noqa: F403
from .tables import EV

DEPTH = 6  # how many moves can wait for a move they called
FROM_ITEM = -2  # a caller that is not a move


# Before the move


@wp.func
def flinched(b: Batch, i: int, s: int):
    """The ``Flinch`` event: Steadfast"""
    if has_ability(b, i, s, A.steadfast):
        boost_one(b, i, s, SPE, 1, s)


@wp.func
def hurt_itself(b: Batch, i: int, s: int):
    """Confusion: a hit of power 40 without type"""
    row = mv(b, i, C.row) + 0
    load_move(b, i, -1)
    set_mv(b, i, C.power, 40)
    amount = get_damage(b, i, s, s, False)
    damage(b, i, s, amount, s, FX.confused, False)
    load_move(b, i, row)


@wp.func
def release_bide(b: Batch, i: int, s: int):
    stored = data(b, i, s, V.bide)
    if stored == 0 or b[0].extra[s, V.bide - CB, i] == 0:
        return
    t = b[0].extra[s, V.bide - CB, i] - 1
    row = mv(b, i, C.row) + 0
    load_move(b, i, -1)
    set_mv(b, i, C.row, M.bide)
    set_mv(b, i, C.type, b[0].normal)
    set_mv(b, i, C.fixed_damage, 2 * stored)
    set_mv(b, i, C.contact, 1)
    set_mv(b, i, C.protect, 1)
    set_mv(b, i, C.ignores_immunity, 1)
    set_active_move(b, i, s, t)
    if snatched(b, i, s, t) == TRUE:
        spread_hit(b, i, s, t)
    if hp(b, i, s) > 0:
        drop(b, i, s, V.bide)
    load_move(b, i, row)


@wp.func
def before_move(b: Batch, i: int, u: int, t: int) -> int:
    """The ``BeforeMove`` event: TRUE if the Pokemon can move"""
    h = collect(b, i, EV.BeforeMove, u, t)
    if h.n == 0:
        return TRUE
    if h.n > 1:
        h = sort(b, i, h)
    row = mv(b, i, C.row)
    slot = active(b, i, u)
    for k in range(h.n):
        effect = effect_of(h, k)
        s = holder_of(h, k)
        if effect >= CB and effect <= V.frz:
            if status(b, i, u) != effect - CB + 1:
                continue
        elif effect >= V.frz and effect < V.lightscreen:
            if not has(b, i, s, effect):
                continue
        if skipped(b, i, effect, s):
            continue
        if effect == V.rage or effect == V.grudge:
            if hp(b, i, u) > 0:
                drop(b, i, u, effect)
        elif effect == V.mustrecharge:
            drop(b, i, u, V.mustrecharge)
            drop(b, i, u, V.truant)
            return NULL
        elif effect == V.slp:
            b[0].status_time[u, slot, i] = b[0].status_time[u, slot, i] - 1 - int(has_ability(b, i, u, A.earlybird))
            if b[0].status_time[u, slot, i] <= 0:
                cure_status(b, i, u)
            elif mv(b, i, C.sleep_usable) == 0:
                return FALSE
        elif effect == V.frz:
            if roll(b, i, 5) == 0:
                cure_status(b, i, u)
            elif mv(b, i, C.defrost) == 0:
                return FALSE
        elif effect == A.truant:
            if has(b, i, u, V.truant):
                return FALSE
        elif effect == V.flinch:
            flinched(b, i, u)
            return FALSE
        elif effect == V.disable:
            if row == data(b, i, u, V.disable):
                return FALSE
        elif effect == V.gravity:
            if mv(b, i, C.gravity) != 0:
                return FALSE
        elif effect == V.healblock:
            if mv(b, i, C.heal) != 0:
                return FALSE
        elif effect == V.taunt:
            if mv(b, i, C.category) == 2:
                return FALSE
        elif effect == V.imprison:
            if row != M.struggle and row >= 0:
                if known(b, i, s, row):
                    return FALSE
        elif effect == V.confusion:
            set_data(b, i, u, V.confusion, data(b, i, u, V.confusion) - 1)
            if data(b, i, u, V.confusion) == 0:
                drop(b, i, u, V.confusion)
            elif roll(b, i, 2) != 0:
                hurt_itself(b, i, u)
                return FALSE
        elif effect == V.attract:
            if roll(b, i, 2) == 0:
                return FALSE
        elif effect == V.par:
            if not has_ability(b, i, u, A.magicguard):
                if roll(b, i, 4) == 0:
                    return FALSE
        elif effect == V.bide:
            if b[0].turns[u, V.bide - CB, i] == 1:
                release_bide(b, i, u)
                return FALSE
        elif effect == V.destinybond:
            if row != M.destinybond and hp(b, i, u) > 0:
                drop(b, i, u, V.destinybond)
    return TRUE


@wp.func
def move_aborted(b: Batch, i: int, u: int, t: int):
    """The ``MoveAborted`` event"""
    h = collect(b, i, EV.MoveAborted, u, t)
    if h.n == 0:
        return
    if h.n > 1:
        h = sort(b, i, h)
    if hp(b, i, u) == 0:
        return
    for k in range(h.n):
        effect = effect_of(h, k)
        if effect == V.twoturnmove:
            stop_charging(b, i, u)
        elif effect == V.charge:
            if mv(b, i, C.row) != M.charge:
                drop(b, i, u, V.charge)
        else:
            drop(b, i, u, effect)


# What changes a move as it is used


@wp.func
def modify_type(b: Batch, i: int, u: int):
    """The move's ``onModifyType``"""
    row = mv(b, i, C.row)
    if row == M.hiddenpower:
        set_mv(b, i, C.type, b[0].hidden_type_now[u, i])
    elif row == M.weatherball:
        sky = weather(b, i)
        if sky == V.sunnyday:
            set_mv(b, i, C.type, b[0].fire)
        elif sky == V.raindance:
            set_mv(b, i, C.type, b[0].water)
        elif sky == V.sandstorm:
            set_mv(b, i, C.type, b[0].rock)
        elif sky == V.hail:
            set_mv(b, i, C.type, b[0].ice)
    elif row == M.judgment or row == M.naturalgift:
        if not ignores_item(b, i, u):
            item = held(b, i, u)
            if row == M.judgment and b[0].item_table[item, IC.plate] != b[0].no_type and item != 0:
                set_mv(b, i, C.type, b[0].item_table[item, IC.plate])
            elif row == M.naturalgift and b[0].item_table[item, IC.gift_power] != 0:
                set_mv(b, i, C.type, b[0].item_table[item, IC.gift_type])


@wp.func
def magnitude_power(draw: int) -> int:
    if draw < 5:
        return 10
    if draw < 15:
        return 30
    if draw < 35:
        return 50
    if draw < 65:
        return 70
    if draw < 85:
        return 90
    if draw < 95:
        return 110
    return 150


@wp.func
def modify_code(b: Batch, i: int, u: int, t: int):
    """The move's ``onModifyMove``"""
    row = mv(b, i, C.row)
    if row == M.struggle:
        set_mv(b, i, C.type, b[0].no_type)
    elif row == M.beatup:
        add_volatile(b, i, u, V.beatup, u, FX.move + row)
        healthy = int(0)
        count = int(0)
        for slot in range(b[0].size[u, i]):
            if b[0].fainted[u, slot, i] == 0 and b[0].status[u, slot, i] == 0:
                healthy += 1 << slot
                count += 1
        set_mv(b, i, C.type, b[0].no_type)
        set_mv(b, i, C.category, 0)
        set_mv(b, i, C.allies, healthy)
        set_mv(b, i, C.min_hits, wp.max(count, 1))
        set_mv(b, i, C.max_hits, wp.max(count, 1))
    elif row == M.chatter:
        if b[0].forme[u, i] != S.chatot:
            set_mv(b, i, C.chance_0, 0)
    elif row == M.curse:
        if not has_type(b, i, u, b[0].ghost):
            set_mv(b, i, C.main_volatile, 0)
            set_mv(b, i, C.skips_hit, 1)
            set_mv(b, i, C.main_self_atk, 1)
            set_mv(b, i, C.main_self_def, 1)
            set_mv(b, i, C.main_self_spe, -1)
            set_mv(b, i, C.target, 1)
        elif has(b, i, t, V.substitute):
            set_mv(b, i, C.main_volatile, 0)
            set_mv(b, i, C.skips_hit, 1)
    elif row == M.pursuit:
        if b[0].called_back[t, i] != 0 or b[0].switch_flag[t, i] != 0:
            set_mv(b, i, C.accuracy, 0)
    elif row == M.blizzard:
        if weather(b, i) == V.hail:
            set_mv(b, i, C.accuracy, 0)
    elif row == M.thunder:
        if weather(b, i) == V.raindance:
            set_mv(b, i, C.accuracy, 0)
        elif weather(b, i) == V.sunnyday:
            set_mv(b, i, C.accuracy, 50)
    elif row == M.magnitude:
        set_mv(b, i, C.power, magnitude_power(roll(b, i, 100)))
    elif row == M.present:
        draw = roll(b, i, 10)
        if draw < 2:
            set_mv(b, i, C.heal_num, 1)
            set_mv(b, i, C.heal_den, 4)
        elif draw < 6:
            set_mv(b, i, C.power, 40)
        elif draw < 9:
            set_mv(b, i, C.power, 80)
        else:
            set_mv(b, i, C.power, 120)
    elif row == M.rollout or row == M.iceball:
        volatile = wp.where(row == M.rollout, V.rollout, V.iceball)
        if not has(b, i, u, volatile) and status(b, i, u) != SLP:
            add_volatile(b, i, u, volatile, u, FX.move + row)
    elif row == M.weatherball:
        if weather(b, i) != 0:
            set_mv(b, i, C.power, 2 * mv(b, i, C.power))


@wp.func
def modify_event(b: Batch, i: int, u: int) -> bool:
    """The ``ModifyMove`` event: False if the Pokemon cannot use the move after all"""
    ability = b[0].ability[u, i] + 0
    works = not ignores_ability(b, i, u)
    if ability == A.normalize and works and mv(b, i, C.row) != M.struggle:
        set_mv(b, i, C.type, b[0].normal)
    if status(b, i, u) == FRZ and mv(b, i, C.defrost) != 0:
        b[0].status[u, active(b, i, u), i] = 0
    if (has(b, i, u, V.healblock) and mv(b, i, C.heal) != 0) or (has(b, i, 0, V.gravity) and mv(b, i, C.gravity) != 0):
        return False
    if works and ability == A.moldbreaker:
        set_mv(b, i, C.ignore_ability, 1)
    elif works and ability == A.skilllink:
        set_mv(b, i, C.min_hits, mv(b, i, C.max_hits))
        set_mv(b, i, C.multiaccuracy, 0)
    if (held(b, i, u) == I.kingsrock or held(b, i, u) == I.razorfang) and not ignores_item(b, i, u) and mv(b, i, C.kingsrock) != 0:
        add_secondary(b, i, 10, 0, V.flinch)
    if works and ability == A.serenegrace and mv(b, i, C.row) != M.chatter:
        for k in range(mv(b, i, C.secondaries)):
            set_mv(b, i, C.chance_0 + k, 2 * mv(b, i, C.chance_0 + k))
    if works and ability == A.scrappy and mv(b, i, C.ignores_immunity) == 0:
        set_mv(b, i, C.ignores_immunity, 2)
    return True


# Trying the move


@wp.func
def pressure(b: Batch, i: int, u: int, foe: int, caller: int):
    """The ``DeductPP`` event: Pressure takes one more PP."""
    if caller == FROM_ITEM or caller == -3 or not has_ability(b, i, foe, A.pressure):
        return
    target = mv(b, i, C.target)
    alive = not fainted(b, i, foe)
    reached = False
    if mv(b, i, C.mustpressure) != 0:
        reached = alive
    elif target == 0:
        reached = alive or mv(b, i, C.futuremove) != 0
    elif target == 2:
        reached = True
    if reached:
        deduct_pp(b, i, u, wp.where(caller >= 0, caller, mv(b, i, C.row)), 1)


@wp.func
def start_charging(b: Batch, i: int, u: int, t: int, row: int):
    """The Start of ``twoturnmove``"""
    if hp(b, i, u) == 0 or has(b, i, u, V.twoturnmove):
        return
    put(b, i, u, V.twoturnmove, 2)
    set_data(b, i, u, V.twoturnmove, row)
    put(b, i, u, charging(row), b[0].duration[charging(row) - CB])
    snatched(b, i, u, t)


@wp.func
def try_move(b: Batch, i: int, u: int, t: int) -> bool:
    """The move's ``onTryMove`` (two-turn moves) and the ``TryMove`` event (Damp, Metronome)"""
    row = mv(b, i, C.row)
    if mv(b, i, C.charge) != 0:
        waits = True
        if has(b, i, u, charging(row)) and hp(b, i, u) > 0:
            drop(b, i, u, charging(row))
            waits = False
        elif row == M.skullbash:
            boost_one(b, i, u, DEF, 1, u)
        elif row == M.solarbeam and weather(b, i) == V.sunnyday:
            waits = False
        if waits and has_item(b, i, u, I.powerherb):
            if use_item(b, i, u):
                waits = False
        if waits:
            start_charging(b, i, u, t, row)
            return False
    if b[0].ability[u, i] == A.damp and b[0].ability[1 - u, i] == A.damp:  # two equally fast holders are put in a random order
        order = sort(b, i, collect(b, i, EV.TryMove, u, t))
    if row == M.explosion or row == M.selfdestruct:
        for s in range(2):
            if hp(b, i, s) > 0 and has_ability(b, i, s, A.damp) and not suppressed(b, i, s, A.damp):
                return False
    if has(b, i, u, V.metronome):
        if not has_item(b, i, u, I.metronome):
            drop(b, i, u, V.metronome)
        else:
            count = 0
            if b[0].extra[u, V.metronome - CB, i] == row + 1 and truthy(b[0].last_result[u, i]):
                count = data(b, i, u, V.metronome) + 1
            set_data(b, i, u, V.metronome, count)
            b[0].extra[u, V.metronome - CB, i] = row + 1
    return True


@wp.func(inline=False)
def after_secondary(b: Batch, i: int, t: int):
    """The ``AfterMoveSecondary`` event: Focus Sash"""
    if has(b, i, t, V.focussash) and hp(b, i, t) > 0:
        if data(b, i, t, V.focussash) != 0:
            use_item(b, i, t)
        drop(b, i, t, V.focussash)


@wp.func(inline=False)
def after_self(b: Batch, i: int, u: int, total: int):
    """The ``AfterMoveSecondarySelf`` event: Life Orb and Shell Bell"""
    if has(b, i, u, V.lifeorb):
        damage(b, i, u, max_hp(b, i, u) // 10, u, I.lifeorb, False)
        if hp(b, i, u) > 0:
            drop(b, i, u, V.lifeorb)
    if has_item(b, i, u, I.shellbell) and total > 0 and b[0].force_switch[u, i] == 0:
        heal_plain(b, i, u, total // 8, I.shellbell)


@wp.func
def hit_loop(b: Batch, i: int, u: int, t: int) -> int:
    """``hitStepMoveHitLoop``"""
    slot = user_slot(b, i, u)
    count = int(mv(b, i, C.min_hits))
    most = mv(b, i, C.max_hits)
    if count == 2 and most == 5:
        draw = roll(b, i, 8)
        count = 2 + int(draw > 2) + int(draw > 5) + int(draw > 6)
    elif count != most:
        count += roll(b, i, most - count + 1)
    result = int(FALSE)
    worked = int(0)
    total = int(0)
    for hit in range(1, wp.max(count, 1) + 1):
        if hit > 1 and b[0].absent[i] == 0:
            if status(b, i, u) == SLP:
                break
        if hp(b, i, t) == 0:
            break
        set_mv(b, i, C.hit, hit)
        if hit > 1 and mv(b, i, C.multiaccuracy) != 0:
            if not hits(b, i, u, t):
                break
        result = spread_hit(b, i, u, t)
        if result == CALL:
            return CALL
        if result == FALSE:
            break
        worked = 1
        total += wp.max(result, 0)
        set_mv(b, i, C.total_damage, total)
        each_update(b, i)
        if b[0].hp[u, slot, i] == 0:
            break
    if worked == 0:
        return FALSE
    faint_messages(b, i, False, b[0].hp[u, slot, i] == 0)
    if total > 0:
        recoil(b, i, u, total)
    if u != t:
        got_attacked(b, i, t, slot, result)
    each_update(b, i)
    after_secondary(b, i, t)
    return TRUE


@wp.func(inline=False)
def hit_steps(b: Batch, i: int, u: int, t: int) -> int:
    """The steps of ``trySpreadMoveHit`` in Gen 4's order"""
    if out_of_reach(b, i, u, t):
        return FALSE
    if move_immune(b, i, t, mv(b, i, C.type), mv(b, i, C.ignores_immunity)):
        return FALSE
    if not hits(b, i, u, t):
        return FALSE
    if not works_on(b, i, u, t):
        return FALSE
    answer = try_hit_event(b, i, u, t)
    if answer == CALL:
        return CALL
    if answer != TRUE:
        return FALSE
    if mv(b, i, C.breaks_protect) != 0 and hp(b, i, t) > 0:
        drop(b, i, t, V.protect)
    return hit_loop(b, i, u, t)


@wp.func
def try_hit(b: Batch, i: int, u: int, t: int) -> int:
    """``trySpreadMoveHit`` or ``tryMoveHit``"""
    if attempt(b, i, u, t) != TRUE:
        return FALSE
    if prepare(b, i, u) != TRUE:
        return FALSE
    answer = snatched(b, i, u, t)
    if answer != TRUE:
        return answer
    if mv(b, i, C.target) >= 2:
        result = spread_hit(b, i, u, t)
        return wp.where(truthy(result) or result == 0 or result == CALL, result, FALSE)
    return hit_steps(b, i, u, t)


@wp.func
def crash(b: Batch, i: int, u: int, t: int):
    """Jump Kick and High Jump Kick hurt their user when they miss."""
    set_mv(b, i, C.crashing, 1)
    amount = get_damage(b, i, u, t, True)
    if amount <= 0:
        amount = max_hp(b, i, t)
    amount = wp.min(wp.max(amount // 2, 1), max_hp(b, i, t) // 2)
    if amount > 0:  # 0 against a Pokemon with 1 HP
        damage(b, i, u, amount, u, move_effect(b, i), False)


@wp.func
def use_one(b: Batch, i: int, row: int, u: int, caller: int) -> int:
    """``useMoveInner``: TRUE, FALSE or NULL, or CALL if the move uses another one (then ``finish_call`` ends it)"""
    foe = 1 - u
    kicker = b[0].moving[i] != 0 and mv(b, i, C.ignore_ability) != 0 and caller >= 0
    load_move(b, i, row)
    set_mv(b, i, C.caller, caller)
    set_mv(b, i, C.bounced, int(caller == -3))
    set_mv(b, i, C.ignore_ability, int(kicker))
    target = mv(b, i, C.target)
    t = wp.where(target != 0 and target != 4, u, foe)
    set_active_move(b, i, u, t)
    modify_type(b, i, u)
    b[0].last_used[u, i] = row
    modify_code(b, i, u, foe)
    if mv(b, i, C.target) == 1:
        t = u
    allowed = modify_event(b, i, u)
    b[0].last_used_type[u, i] = mv(b, i, C.type)
    if not allowed or fainted(b, i, u):
        return FALSE
    if target < 0:  # Helping Hand has nobody to help
        return FALSE
    pressure(b, i, u, foe, caller)
    if not try_move(b, i, u, t):
        return FALSE
    if mv(b, i, C.target) <= 1:
        if t == foe and fainted(b, i, foe) and mv(b, i, C.futuremove) == 0:
            return FALSE
        if mv(b, i, C.selfdestruct) == 1:
            faint(b, i, u, u, move_effect(b, i))
    result = try_hit(b, i, u, t)
    if result == CALL:
        return CALL
    if hp(b, i, u) == 0:
        faint(b, i, u, u, move_effect(b, i))
    if result == FALSE:
        if mv(b, i, C.crash) != 0:
            crash(b, i, u, t)
        return FALSE
    if mv(b, i, C.futuremove) == 0:
        after_self(b, i, u, mv(b, i, C.total_damage))
    return TRUE


@wp.func
def finish_call(b: Batch, i: int, row: int, u: int):
    """What is left of a move whose ``onHit`` used another move: the end of its hit loop and of ``useMoveInner``"""
    each_update(b, i)
    faint_messages(b, i, False, hp(b, i, u) == 0)
    each_update(b, i)
    after_secondary(b, i, u)
    if hp(b, i, u) == 0:
        faint(b, i, u, u, FX.move + row)
    after_self(b, i, u, 0)


@wp.func(inline=False)
def use_move(b: Batch, i: int, first_row: int, first_user: int, first_caller: int) -> int:
    """``useMove``, with the moves that it calls"""
    row = int(first_row)
    u = int(first_user)
    caller = int(first_caller)
    depth = int(0)
    result = int(CALL)
    while result == CALL:
        b[0].result[u, i] = 0
        result = use_one(b, i, row, u, caller)
        if result == CALL:
            if depth == DEPTH:
                b[0].problem[i] = 3
                result = FALSE
            else:
                b[0].frames[0, depth, i] = row
                b[0].frames[1, depth, i] = u
                b[0].frames[2, depth, i] = b[0].call[3, i]
                depth += 1
                row = b[0].call[0, i] + 0
                u = b[0].call[1, i] + 0
                caller = b[0].call[2, i] + 0
    if b[0].result[u, i] == 0:
        b[0].result[u, i] = result
    while depth > 0:
        depth -= 1
        row = b[0].frames[0, depth, i] + 0
        u = b[0].frames[1, depth, i] + 0
        result = FALSE
        if b[0].frames[2, depth, i] == FROM_HIT:
            finish_call(b, i, row, u)
            result = TRUE
        elif hp(b, i, u) == 0:
            faint(b, i, u, u, FX.move + row)
        if b[0].result[u, i] == 0:
            b[0].result[u, i] = result
    return result


# The whole action


@wp.func
def after_move(b: Batch, i: int, u: int):
    """``AfterMove``: the move's own, then Choice items, White Herb and Charge"""
    row = mv(b, i, C.row)
    if row == M.healingwish or row == M.lunardance:
        b[0].switch_flag[u, i] = 1
    elif row == M.spitup:
        end_stockpile(b, i, u)
    h = collect(b, i, EV.AfterMove, u, 1 - u)
    if h.n == 0:
        return
    if h.n > 1:
        h = sort(b, i, h)
    for k in range(h.n):
        effect = effect_of(h, k)
        s = holder_of(h, k)
        if skipped(b, i, effect, s):
            continue
        if effect == I.whiteherb:
            white_herb(b, i, s, False)
        elif effect == V.charge:
            if row != M.charge and hp(b, i, u) > 0:
                drop(b, i, u, V.charge)
        elif effect < CB:
            add_volatile(b, i, u, V.choicelock, u, effect)


@wp.func(inline=False)
def run_move(b: Batch, i: int, u: int, chosen: int, caller: int):
    """``runMove``"""
    t = 1 - u
    row = int(chosen)
    b[0].move_actions[u, i] = b[0].move_actions[u, i] + 1
    if has(b, i, u, V.encore) and row != M.struggle and row >= 0:
        row = data(b, i, u, V.encore) + 0
    load_move(b, i, row)
    aimed = mv(b, i, C.target)
    if aimed != 0 and aimed != 4:  # at the user, its side or the whole field
        t = u
    set_active_move(b, i, u, t)
    result = before_move(b, i, u, t)
    if result != TRUE:
        move_aborted(b, i, u, t)
        clear_active_move(b, i, True)
        b[0].result[u, i] = result
        return
    if row == M.bide and has(b, i, u, V.bide):
        clear_active_move(b, i, True)
        b[0].result[u, i] = FALSE
        return
    source = int(caller)
    if locked_move(b, i, u) == -1:
        if deduct_pp(b, i, u, row, 1) == 0 and row != M.struggle:
            clear_active_move(b, i, True)
            b[0].result[u, i] = FALSE
            return
    else:
        source = FROM_ITEM
    b[0].last_move[u, i] = row
    use_move(b, i, row, u, source)
    breaks = mv(b, i, C.ignore_ability) + 0
    after_move(b, i, u)
    faint_messages(b, i, False, True)
    check_win(b, i)
    load_move(b, i, row)
    set_mv(b, i, C.ignore_ability, breaks)  # Mold Breaker still counts when the target is dragged out
    b[0].moving[i] = 1


@wp.func
def future_hit(b: Batch, i: int, t: int):
    """The End of ``futuremove``: Future Sight and Doom Desire land, even if their user has left."""
    u = 1 - t
    row = b[0].extra[t, V.futuremove - CB, i] + 0
    amount = data(b, i, t, V.futuremove) + 0
    slot = b[0].by[t, V.futuremove - CB, i] + 0
    drop(b, i, t, V.futuremove)
    if fainted(b, i, t):
        return
    if hp(b, i, t) > 0:
        drop(b, i, t, V.protect)
        drop(b, i, t, V.endure)
    load_move(b, i, -1)
    set_mv(b, i, C.row, row)
    set_mv(b, i, C.category, 1)
    set_mv(b, i, C.accuracy, b[0].move[row, C.accuracy])
    set_mv(b, i, C.fixed_damage, amount)
    set_mv(b, i, C.futuremove, 1)
    set_mv(b, i, C.min_hits, 1)
    set_mv(b, i, C.max_hits, 1)
    set_active_move(b, i, u, t)
    b[0].absent[i] = 0
    if active(b, i, u) != slot or b[0].in_play[u, i] == 0:
        b[0].absent[i] = 1 + slot
    if snatched(b, i, u, t) == TRUE:
        hit_steps(b, i, u, t)
    b[0].absent[i] = 0
    b[0].moving[i] = 0
    check_win(b, i)


@wp.func
def pursue(b: Batch, i: int, u: int) -> bool:
    """Pursuit's ``onFoeBeforeSwitchOut``: strike the Pokemon that is leaving"""
    if status(b, i, u) == FRZ or status(b, i, u) == SLP or hp(b, i, u) == 0:
        return False
    if has_ability(b, i, u, A.truant) and has(b, i, u, V.truant):
        return False
    if has(b, i, u, V.encore) and data(b, i, u, V.encore) != M.pursuit:
        return False
    if not cancel_move(b, i, u):
        return False
    deduct_pp(b, i, u, M.pursuit, 1)
    b[0].last_move[u, i] = M.pursuit
    result = use_move(b, i, M.pursuit, u, FROM_ITEM)
    if result == TRUE and b[0].item_table[held(b, i, u), IC.choice] != 0:
        add_volatile(b, i, u, V.choicelock, u, FX.move + M.pursuit)
    return True
