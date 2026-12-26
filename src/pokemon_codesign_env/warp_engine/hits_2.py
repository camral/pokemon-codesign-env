"""Gen 2's own ``tryMoveHit``, ``moveHit`` and ``AfterMoveSelf``, which differ from every later generation's."""

import warp as wp

from .damage import *  # noqa: F403
from .effects import *  # noqa: F403
from .events import *  # noqa: F403
from .hits import *  # noqa: F403
from .hits import _SELF, _STAGES
from .state import *  # noqa: F403
from .tables import EFFECT_SIZE, MAX_SECONDARIES

NO_HITS = -10  # none of a move's several hits did anything, which still counts as a success


@wp.func
def either(did: int, result: int) -> int:
    """``did || result``"""
    return wp.where(truthy(did), did, result)


@wp.func(inline=False)
def old_secondaries(b: Batch, i: int, u: int, t: int):
    """The secondary effects of a hit on the Pokemon itself"""
    SLP; FRZ; BRN  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    effect = move_effect(b, i)
    many = mv(b, i, C.max_hits) > 1 or (mv(b, i, C.row) == M.beatup and mv(b, i, C.allies) != 0)
    for k in range(MAX_SECONDARIES):
        if k >= mv(b, i, C.secondaries):
            break
        offset = (k + 1) * EFFECT_SIZE
        new = mv(b, i, C.main_status + offset)
        volatile = mv(b, i, C.main_volatile + offset)
        if (new == BRN or new == FRZ) and has_type(b, i, t, mv(b, i, C.type)):  # no draw either
            continue
        by_item = mv(b, i, C.kingsrock) == 2 and k == mv(b, i, C.secondaries) - 1
        if volatile == V.flinch and (status(b, i, t) == SLP or status(b, i, t) == FRZ) and not by_item:
            continue
        if many and mv(b, i, C.hit) != mv(b, i, C.min_hits):
            continue
        odds = mv(b, i, C.chance_0 + k) * 255 // 100
        if roll(b, i, 256) >= odds:
            if odds == 255:
                hint(b, i, HINT.unlucky, 0)
            continue
        change = stages_at(b, i, _STAGES + offset)
        if any_stage(change) and not fainted(b, i, t):
            if locked_on(b, i, u, t) and semi_invulnerable(b, i, t):
                continue
            boost(b, i, t, change, u, effect, False)
        if new != 0:
            try_status(b, i, t, new, u, effect)
        if volatile != 0:
            add_volatile(b, i, t, volatile, u, effect)
        if mv(b, i, C.main_onhit + offset) != 0:
            secondary_code(b, i, u, t)
        if any_stage(stages_at(b, i, _SELF + offset)) or mv(b, i, C.main_self_volatile + offset) != 0:
            self_part(b, i, u, k + 1)


@wp.func(inline=False)
def old_effects(b: Batch, i: int, u: int, t: int, dealt: int) -> int:
    """What a move does besides damage: TRUE, CALL, or FALSE if it failed"""
    TRUE; NULL  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    effect = move_effect(b, i)
    did = int(wp.where(dealt >= 0, TRUE, FALSE))
    change = stages_at(b, i, _STAGES)
    if any_stage(change) and not fainted(b, i, t):
        if locked_on(b, i, u, t) and semi_invulnerable(b, i, t):
            say(b, i, T.fail, t)
            return FALSE
        did = either(did, boost(b, i, t, change, u, effect, False))
    if mv(b, i, C.heal_num) != 0 and not fainted(b, i, t):
        den = mv(b, i, C.heal_den)
        if hp(b, i, t) >= max_hp(b, i, t):
            say(b, i, T.fail, t)
            return FALSE
        lost = max_hp(b, i, t) - hp(b, i, t)
        b[0].hp[t, active(b, i, t), i] = hp(b, i, t) + wp.min((2 * max_hp(b, i, t) * mv(b, i, C.heal_num) + den) // (2 * den), lost)
        say(b, i, T.heal, t, what=effect)
        did = TRUE
    if mv(b, i, C.main_status) != 0:
        given = try_status(b, i, t, mv(b, i, C.main_status), u, effect)
        if not truthy(given):
            return FALSE
        did = TRUE
    if mv(b, i, C.main_volatile) != 0:
        did = either(did, add_volatile(b, i, t, mv(b, i, C.main_volatile), u, effect))
    if mv(b, i, C.side) != 0:
        did = either(did, add_side(b, i, t, mv(b, i, C.side), u))
    if mv(b, i, C.weather) != 0:
        did = either(did, set_weather(b, i, mv(b, i, C.weather), u, False))
    if mv(b, i, C.force_switch) != 0:
        if bench_left(b, i, t) > 0:
            did = TRUE
    if mv(b, i, C.self_switch) != 0:
        if bench_left(b, i, u) > 0:
            did = TRUE
    result = int(NULL)
    if mv(b, i, C.target) == 2:
        if row == M.haze or row == M.perishsong:
            result = hit_field_code(b, i, u)
    elif mv(b, i, C.target) != 3 and mv(b, i, C.target) != 4:
        if mv(b, i, C.on_hit) != 0:
            result = hit_code(b, i, u, t)
        if result == CALL:
            return CALL
        hit_event(b, i, u, t)
    if result == UNDEF:
        result = TRUE
    if not truthy(result) and not truthy(did) and not has_self(b, i) and mv(b, i, C.selfdestruct) == 0:
        if result == FALSE or did == FALSE:
            say(b, i, T.fail, t)
        return FALSE
    return TRUE


@wp.func(inline=False)
def old_move_hit(b: Batch, i: int, u: int, t: int) -> int:
    """``moveHit``: an amount of damage, UNDEF if it did none, FALSE if it failed, or CALL"""
    if mv(b, i, C.target) < 2:
        answer = try_hit_code(b, i, u, t)
        if answer != TRUE:
            if answer == FALSE:
                say(b, i, T.fail, t)
            return FALSE
    real = True
    if has(b, i, t, V.substitute):
        blocked = old_substitute(b, i, u, t)
        if blocked == NULL:
            return FALSE
        real = blocked == TRUE
    dealt = int(UNDEF)
    if real:
        dealt = get_damage(b, i, u, t, True)
        if dealt >= 0 and not fainted(b, i, t):
            dealt = damage(b, i, t, dealt, u, move_effect(b, i), False)
            if dealt < 0:
                return FALSE
            if dealt > 0 and mv(b, i, C.drain_num) != 0:
                heal(b, i, u, wp.max(dealt * mv(b, i, C.drain_num) // mv(b, i, C.drain_den), 1), t, FX.drain)
        if dealt == FALSE or dealt == NULL:
            if dealt == FALSE:
                say(b, i, T.fail, t)
            return FALSE
        done = old_effects(b, i, u, t, dealt)
        if done != TRUE:
            return done
    if has_self(b, i):
        if any_stage(stages_at(b, i, _SELF)):
            roll(b, i, 100)
        self_part(b, i, u, 0)
    if real and hp(b, i, t) > 0 and mv(b, i, C.secondaries) > 0:
        old_secondaries(b, i, u, t)
    if real and mv(b, i, C.force_switch) != 0 and hp(b, i, t) > 0 and hp(b, i, u) > 0 and bench_left(b, i, t) > 0:
        b[0].force_switch[t, i] = 1
    if mv(b, i, C.self_switch) != 0 and hp(b, i, u) > 0:
        switch_out_flag(b, i, u)
    return dealt


@wp.func(inline=False)
def old_hit_loop(b: Batch, i: int, u: int, t: int) -> int:
    """The hits of a move that strikes several times: the last one's damage, or NO_HITS"""
    NO_HITS  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    count = int(mv(b, i, C.min_hits))
    most = mv(b, i, C.max_hits)
    if count == 2 and most == 5:
        draw = roll(b, i, 8)
        count = 2 + int(draw > 2) + int(draw > 5) + int(draw > 6)
    elif count != most:
        count += roll(b, i, most - count + 1)
    set_mv(b, i, C.min_hits, count)
    awake = mv(b, i, C.sleep_usable) != 0
    if mv(b, i, C.caller) >= 0:
        awake = awake or b[0].move[mv(b, i, C.caller), C.sleep_usable] != 0
    landed = int(0)
    total = int(0)
    last = int(0)
    for hit in range(1, count + 1):
        if hp(b, i, t) == 0 or hp(b, i, u) == 0 or (status(b, i, u) == SLP and not awake):
            break
        set_mv(b, i, C.hit, hit)
        result = old_move_hit(b, i, u, t)
        if result == FALSE:
            break
        last = wp.max(result, 0)
        total += last
        landed += 1
        set_mv(b, i, C.total_damage, total)
        each_update(b, i)
    if landed == 0:
        return NO_HITS
    say(b, i, T.hitcount, t, value=landed)
    return last


@wp.func(inline=False)
def old_steps(b: Batch, i: int, u: int, t: int) -> int:
    """``tryMoveHit`` from the ``Invulnerability`` event on: TRUE, FALSE or CALL"""
    BRN; FRZ; TRUE; NO_HITS  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if out_of_reach(b, i, u, t):
        note(b, i, MISSED)
        say(b, i, T.miss_plain, u)
        return FALSE
    if move_immune(b, i, t, mv(b, i, C.type), mv(b, i, C.ignores_immunity)) or not works_on(b, i, u, t):
        say(b, i, T.immune, t)
        return FALSE
    answer = try_hit_event(b, i, u, t)
    if answer != TRUE:
        if answer == FALSE:
            say(b, i, T.fail, t)
        return FALSE
    slot = active(b, i, u)
    if mv(b, i, C.ohko) != 0 and b[0].level[u, slot, i] < b[0].level[t, active(b, i, t), i]:
        say(b, i, T.immune_ohko, t)
        return FALSE
    if not old_hits(b, i, u, t):
        note(b, i, MISSED)
        say(b, i, T.miss_plain, u)
        return FALSE
    result = int(0)
    if mv(b, i, C.max_hits) > 1 or (mv(b, i, C.row) == M.beatup and mv(b, i, C.allies) != 0):
        result = old_hit_loop(b, i, u, t)
        if result == NO_HITS:
            return TRUE
    else:
        set_mv(b, i, C.hit, 1)
        result = old_move_hit(b, i, u, t)
        if result == CALL:
            return CALL
        set_mv(b, i, C.total_damage, wp.max(result, 0))
    if mv(b, i, C.category) != 2:
        got_attacked(b, i, t, slot, result)
    if mv(b, i, C.ohko) != 0:
        write(b, i, T.ohko, -1, 0, -1, 0, 0)
    if status(b, i, t) == FRZ and (mv(b, i, C.sec0_status) == BRN or mv(b, i, C.status_roll) == BRN):
        cure_status(b, i, t)
    if mv(b, i, C.total_damage) > 0:
        recoil(b, i, u, mv(b, i, C.total_damage))
    return wp.where(result == FALSE, FALSE, TRUE)


@wp.func(inline=False)
def suffer(b: Batch, i: int, s: int, amount: int, target: int, effect: int):
    """``damage`` that names the target of the Pokemon's move, a ``ref`` or -1, as its source"""
    if hp(b, i, s) > 0:
        value = damage_event(b, i, s, -1, effect, wp.max(amount, 1))  # a Focus Band draws at any damage
        lose_hp(b, i, s, value, -1, effect)
        b[0].hurt_this_turn[s, i] = hp(b, i, s)
        write(b, i, T.damage, ref(b, i, s), effect, target, 0, 0)


@wp.func(inline=False)
def after_move_self(b: Batch, i: int, s: int, target: int):
    """The ``AfterMoveSelf`` event: what poison, burns, Leech Seed, Nightmare and Curse do once a Pokemon has moved at ``target``"""
    BRN; PSN; TOX  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if hp(b, i, s) == 0:
        return
    full = max_hp(b, i, s)
    ill = status(b, i, s) + 0
    counted = has(b, i, s, V.residualdmg)
    if counted and (ill == BRN or ill == PSN or ill == TOX):
        set_data(b, i, s, V.residualdmg, data(b, i, s, V.residualdmg) + 1)
    times = data(b, i, s, V.residualdmg) + 0
    if ill == TOX:
        damage(b, i, s, wp.max(full // 16, 1) * times, -1, V.tox, False)
    elif ill == BRN or ill == PSN:
        amount = wp.max(full // 8, 1)
        if counted:
            amount = wp.max(full // 16 * times, 1)
        suffer(b, i, s, amount, target, CB + ill - 1)
        if counted:
            hint_once(b, i, 1, HINT.toxic)
    foe = 1 - s
    if has(b, i, s, V.leechseed) and hp(b, i, s) > 0 and hp(b, i, foe) > 0:
        done = damage(b, i, s, wp.max(full // 8, 1), foe, V.leechseed, False)
        if done > 0:
            heal(b, i, foe, done, s, V.leechseed)
    if has(b, i, s, V.nightmare) and hp(b, i, s) > 0 and status(b, i, s) == SLP:
        suffer(b, i, s, full // 4, target, V.nightmare)
    if has(b, i, s, V.curse) and hp(b, i, s) > 0:
        suffer(b, i, s, full // 4, target, V.curse)
