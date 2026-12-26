"""Gen 1's own ``runMove``, ``useMove``, ``tryMoveHit``, ``moveHit``, ``getDamage`` and ``AfterMoveSelf``, which share little with later generations'.

Its volatiles keep in ``data``: the move that Thrash, Rage, a charging or a trapping move is locked into, or that Disable names; Bide's damage;
turns of confusion; hundredths of a Substitute's HP. In ``extra``: turns left of Thrash, Bide and Disable, the damage of a trapping move, and whether
a trapped Pokemon knows that it is. In ``by``: the slot of the Pokemon at the other end of a trapping move, and the move slot that Disable took.
"""

import warp as wp

from .damage import *  # noqa: F403
from .effects import *  # noqa: F403
from .events import *  # noqa: F403
from .hits import *  # noqa: F403
from .hits import _STAGES
from .hits_2 import suffer
from .state import *  # noqa: F403
from .tables import EFFECT_SIZE


@wp.func
def charges(row: int) -> bool:
    return row == M.dig or row == M.fly or row == M.razorwind or row == M.skullbash or row == M.skyattack or row == M.solarbeam


@wp.func
def keeps_damage(row: int) -> bool:
    """Moves that leave the last damage as it is, for Counter and Bide"""
    if row == M.confuseray or row == M.conversion or row == M.counter or row == M.focusenergy or row == M.glare or row == M.haze:
        return True
    if row == M.leechseed or row == M.lightscreen or row == M.mimic or row == M.mist or row == M.poisongas or row == M.poisonpowder or row == M.recover:
        return True
    if row == M.reflect or row == M.rest or row == M.softboiled or row == M.splash or row == M.stunspore or row == M.substitute or row == M.supersonic:
        return True
    return row == M.teleport or row == M.thunderwave or row == M.toxic or row == M.transform


@wp.func
def spend_pp(b: Batch, i: int, u: int, amount: int):
    """``deductPP``: from the slot that was chosen last, whatever move is used, and below 0 too"""
    k = b[0].selected_slot[u, i]
    if b[0].slot_move[u, k, i] < 0:
        return
    left = b[0].slot_pp[u, k, i] - amount
    if left < 0:
        hint(b, i, HINT.underflow, 0)
    b[0].slot_used[u, k, i] = 1
    b[0].slot_pp[u, k, i] = left
    if b[0].slot_virtual[u, k, i] == 0 or b[0].transformed[u, i] == 0:
        b[0].pp[u, active(b, i, u), k, i] = left


@wp.func
def change_action(b: Batch, i: int, s: int, row: int):
    """``changeAction`` of the move that a Pokemon is still to use this turn, if any: only the end of the turn can stand behind it"""
    k = will_move(b, i, s)
    if k >= 0:
        a = queued(b, i, k)
        b[0].speed[s, i] = action_speed(b, i, s)
        a[1] = 0
        a[2] = b[0].speed[s, i]
        a[5] = row
        place_action(b, i, k, a)


# Stages, damage and conditions


@wp.func(inline=False)
def raise_stages(b: Batch, i: int, s: int, change: Stages, source: int, effect: int) -> int:
    """``boost``: TRUE if a stage changed. Players are told of the stages asked for."""
    TRUE; NULL  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if hp(b, i, s) == 0:
        return NULL
    left = change
    if has(b, i, s, V.whitemist) and source != s and mv(b, i, C.category) == 2:
        stopped = bool(False)
        for stat in range(7):
            if left[stat] < 0:
                left[stat] = 0
                stopped = True
        if stopped:
            say(b, i, T.active, s, what=FX.move + M.mist)
    cause = wp.where(is_move(effect), 0, effect)
    result = int(NULL)
    for stat in range(7):
        by = left[stat]
        now = b[0].boosts[s, stat, i] + 0
        if by == 0 or (by > 0 and now >= 6) or (by < 0 and now <= -6):
            continue
        new = wp.clamp(now + by, -6, 6)
        say(b, i, wp.where(by > 0, T.boost, T.unboost), s, what=stat, value=wp.abs(by), cause=cause)
        if stat < 5:
            if b[0].modified[s, stat, i] == wp.where(by > 0, 999, 1):  # the stage goes back by one
                b[0].boosts[s, stat, i] = wp.where(by > 0, new - 1, new + 1)
                say(b, i, wp.where(by > 0, T.unboost, T.boost), s, what=stat, value=1)
                hint_once(b, i, wp.where(by > 0, 512, 1024), wp.where(by > 0, HINT.highest, HINT.lowest))
                continue
            value = b[0].stat[s, stat, i] + 0
            if new >= 0:
                value = value * (2 + new) // 2
            else:
                value = value * wp.where(new == -1, 66, wp.where(new == -2, 50, wp.where(new == -3, 40, wp.where(new == -4, 33,
                    wp.where(new == -5, 28, 25))))) // 100
            value = wp.max(value, 1)
            if by > 0:
                value = wp.min(value, 999)
            b[0].modified[s, stat, i] = value
        b[0].boosts[s, stat, i] = new
        result = TRUE
    return result


@wp.func
def rage_builds(b: Batch, i: int, s: int, source: int):
    change = Stages()
    change[0] = 1
    raise_stages(b, i, s, change, source, V.rage)


@wp.func(inline=False)
def wear_doll(b: Batch, i: int, s: int, amount: int) -> bool:
    """Damage to a Substitute: whether it stands"""
    left = data(b, i, s, V.substitute) - 100 * amount
    set_data(b, i, s, V.substitute, wp.max(left, 0))
    if left > 0:
        say(b, i, T.sub_hit, s)
        return True
    end(b, i, s, V.substitute)
    b[0].doll_broke[s, active(b, i, s), i] = 1
    return False


@wp.func(inline=False)
def harm_itself(b: Batch, i: int, s: int, amount: int, effect: int):
    """``directDamage`` by confusion and crashes, which the foe's Substitute takes if the Pokemon has one too"""
    b[0].last_damage[i] = amount
    if has(b, i, s, V.substitute):
        if has(b, i, 1 - s, V.substitute):
            wear_doll(b, i, 1 - s, amount)
            hint(b, i, HINT.foe_doll, 0)
        else:
            hint(b, i, HINT.own_doll, 0)
        return
    lose_hp(b, i, s, amount, -1, 0)
    say(b, i, T.damage, s, what=effect)


@wp.func(inline=False)
def add_simple(b: Batch, i: int, s: int, volatile: int, source: int, effect: int) -> bool:
    """``addVolatile``"""
    if hp(b, i, s) == 0:
        return False
    c = volatile - CB
    if has(b, i, s, volatile):
        if volatile == V.partiallytrapped:
            b[0].turns[s, c, i] = 2
        return False
    turns = b[0].duration[c]
    if volatile == V.partialtrappinglock:
        chance = roll(b, i, 8)
        turns = 2 + int(chance > 2) + int(chance > 5) + int(chance > 6)
        if hp(b, i, 1 - s) == 0:
            return False
    put(b, i, s, volatile, turns)
    if source >= 0:
        b[0].by[s, c, i] = active(b, i, source)
    if is_move(effect):
        b[0].data[s, c, i] = effect - FX.move
    if volatile == V.partialtrappinglock:
        b[0].lock_length[s, i] = turns
        b[0].extra[s, c, i] = b[0].last_damage[i]
        b[0].by[s, c, i] = active(b, i, 1 - s)
    elif volatile == V.flinch:
        drop(b, i, s, V.mustrecharge)
    elif volatile == V.lockedmove:
        b[0].extra[s, c, i] = 2 + roll(b, i, 2)
        b[0].lock_accuracy[s, i] = 255
    elif volatile == V.rage:
        b[0].lock_accuracy[s, i] = 255
    elif volatile == V.bide:
        b[0].data[s, c, i] = 0
        b[0].extra[s, c, i] = 2 + roll(b, i, 2)
        say(b, i, T.start, s, what=volatile)
    elif volatile == V.confusion:
        b[0].data[s, c, i] = 2 + roll(b, i, 4)
        say(b, i, T.start, s, what=volatile, cause=effect)
    elif volatile == V.substitute:
        b[0].data[s, c, i] = 100 * (max_hp(b, i, s) // 4 + 1)
        say(b, i, T.start, s, what=volatile)
        if has(b, i, s, V.partiallytrapped):
            say(b, i, T.trap_end, s, value=data(b, i, s, V.partiallytrapped))
            drop(b, i, s, V.partiallytrapped)
    elif volatile == V.disable:
        count = int(0)
        for k in range(MOVES):
            count += int(b[0].slot_move[s, k, i] >= 0 and b[0].slot_pp[s, k, i] > 0)
        pick = int(roll(b, i, wp.max(count, 1)))
        for k in range(MOVES):
            if b[0].slot_move[s, k, i] >= 0 and b[0].slot_pp[s, k, i] > 0:
                if pick == 0:
                    b[0].data[s, c, i] = b[0].slot_move[s, k, i]
                    b[0].by[s, c, i] = k
                pick -= 1
        write(b, i, T.start_disable, ref(b, i, s), volatile, -1, b[0].data[s, c, i], 0)
        b[0].extra[s, c, i] = 1 + roll(b, i, 8)
    elif volatile == V.leechseed or volatile == V.focusenergy or volatile == V.whitemist or volatile == V.reflect or volatile == V.lightscreen:
        say(b, i, T.start, s, what=volatile)
    if volatile == V.partialtrappinglock:
        foe = 1 - s
        c = V.partiallytrapped - CB
        if not has(b, i, foe, V.partiallytrapped):
            put(b, i, foe, V.partiallytrapped, 2)
            b[0].by[foe, c, i] = active(b, i, s)
            b[0].data[foe, c, i] = effect - FX.move
        b[0].turns[foe, c, i] = 2
    return True


# A hit


@wp.func(inline=False)
def counter_damage(b: Batch, i: int, u: int, t: int) -> int:
    """Counter's ``damageCallback``: twice the last damage of the battle, whoever took it. The foe's view of the battle decides."""
    FALSE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    chose = b[0].enemy_selected[t, i] != M.counter
    used = b[0].enemy_counterable[t, i] != 0
    own_chose = b[0].selected[t, i] != M.counter
    own_used = b[0].counterable[t, i] != 0
    hurt = b[0].last_damage[i] > 0
    if not (chose and used and hurt):
        if hurt:
            if not chose and own_chose:
                if used:
                    hint(b, i, HINT.desync, 0)
                    hint(b, i, HINT.counter_first, 0)
            elif not used and own_used:
                hint(b, i, HINT.desync, 0)
                hint(b, i, HINT.counter_view, 0)
        say(b, i, T.fail, u)
        return FALSE
    if own_chose and not own_used:
        hint(b, i, HINT.desync, 0)
        hint(b, i, HINT.counter_view, 0)
    return 2 * b[0].last_damage[i]


@wp.func
def critical(b: Batch, i: int, u: int) -> bool:
    """The chance of a critical hit comes from the user's base Speed. Focus Energy lowers it."""
    slot = active(b, i, u)
    chance = b[0].species_stats[b[0].start_species[u, slot, i], SPE] // 2
    if has(b, i, u, V.focusenergy):
        chance = chance // 2
    else:
        chance = wp.clamp(chance * 2, 1, 255)
    if mv(b, i, C.crit_ratio) == 1:
        chance = chance // 2
    else:
        chance = wp.clamp(chance * 4, 1, 255)
    if chance <= 0:
        return False
    return roll(b, i, 256) < chance


@wp.func(inline=False)
def work_out(b: Batch, i: int, u: int, t: int) -> int:
    """``getDamage``: an amount, FALSE if the move cannot hurt this target, or UNDEF if it does no damage"""
    FALSE; UNDEF; ATK; DEF; SPA; SPD  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    kind = mv(b, i, C.type)
    level = b[0].level[u, active(b, i, u), i] + 0
    if move_immune(b, i, t, kind, mv(b, i, C.ignores_immunity)):
        say(b, i, T.immune, t)
        return FALSE
    if mv(b, i, C.ohko) != 0:
        return 65535
    if row == M.counter:
        return counter_damage(b, i, u, t)
    if row == M.psywave:
        if level == 1:
            hint(b, i, HINT.psywave, 0)
            return FALSE
        return 1 + roll(b, i, 3 * level // 2 - 1)
    if row == M.superfang:
        return wp.max(hp(b, i, t) // 2, 1)
    if mv(b, i, C.fixed_damage) == -1:
        return level
    if mv(b, i, C.fixed_damage) > 0:
        return mv(b, i, C.fixed_damage)
    if mv(b, i, C.total_damage) > 0:  # 1 + the damage of the first of several hits
        return mv(b, i, C.total_damage) - 1
    if mv(b, i, C.main_self_volatile) == V.partialtrappinglock and kind == b[0].normal and has_type(b, i, t, b[0].ghost):
        return 0
    if has(b, i, u, V.partialtrappinglock) and u != t:
        if b[0].by[u, V.partialtrappinglock - CB, i] == active(b, i, t):
            return b[0].extra[u, V.partialtrappinglock - CB, i]
    power = mv(b, i, C.power)
    if power == 0:
        return UNDEF
    crit = critical(b, i, u)
    physical = mv(b, i, C.category) == 0
    first = wp.where(physical, ATK, SPA)
    second = wp.where(physical, DEF, SPD)
    attack = b[0].modified[u, first, i] + 0
    defense = b[0].modified[t, second, i] + 0
    if (physical and has(b, i, t, V.reflect)) or (not physical and has(b, i, t, V.lightscreen)):
        defense *= 2
    if crit:
        level *= 2
        say(b, i, T.crit, t)
        attack = spread_stat(b, i, u, active(b, i, u), b[0].species[u, active(b, i, u), i], first)
        defense = spread_stat(b, i, t, active(b, i, t), b[0].species[t, active(b, i, t), i], second)
    if attack >= 256 or defense >= 256:
        if attack >= 1024 or defense >= 1024:
            hint(b, i, HINT.rollover_1, 0)
        attack = wp.max(attack // 4, 1)
        defense = defense // 4
        if defense == 0:
            hint(b, i, HINT.crash, 0)
            defense = 1
    if mv(b, i, C.selfdestruct) != 0 and physical:
        defense = wp.max(defense // 2, 1)
    amount = wp.min((2 * level // 5 + 2) * power * attack // defense // 50, 997) + 2
    if kind < b[0].no_type and has_type(b, i, u, kind):
        amount += amount // 2
    for k in range(2):
        times = b[0].effect[kind, type_of(b, i, t, k)]
        if times > 0:
            amount *= 2
        elif times < 0:
            amount = amount // 2
    total = effectiveness(b, i, t, kind)
    if total > 0:
        say(b, i, T.supereffective, t)
    elif total < 0:
        say(b, i, T.resisted, t)
    if amount > 1:
        amount = amount * (217 + roll(b, i, 39)) // 255
    return amount


@wp.func(inline=False)
def haze(b: Batch, i: int, u: int):
    PSN; TOX; SLP; FRZ; SPE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    say(b, i, T.active, u, what=FX.move + M.haze)
    write(b, i, T.clear_all_silent, -1, 0, -1, 0, 0)
    for s in range(2):
        if fainted(b, i, s):
            continue
        for stat in range(7):
            b[0].boosts[s, stat, i] = 0
        for stat in range(5):
            b[0].modified[s, stat, i] = b[0].stat[s, stat, i]
        if s != u:
            if status(b, i, s) == FRZ or status(b, i, s) == SLP:
                b[0].selected[s, i] = CANNOT_MOVE
                b[0].enemy_selected[s, i] = CANNOT_MOVE
                change_action(b, i, s, CANNOT_MOVE)
            if status(b, i, s) != 0 and hp(b, i, s) > 0:
                say(b, i, T.cured_silent, s)
                b[0].status[s, active(b, i, s), i] = 0
        if status(b, i, s) == TOX:
            b[0].status[s, active(b, i, s), i] = PSN
            say(b, i, T.status, s)
        b[0].speed[s, i] = b[0].modified[s, SPE, i]
        for k in range(8):
            volatile = wp.where(k == 0, V.disable, wp.where(k == 1, V.confusion, wp.where(k == 2, V.whitemist, wp.where(k == 3, V.focusenergy,
                wp.where(k == 4, V.leechseed, wp.where(k == 5, V.lightscreen, wp.where(k == 6, V.reflect, V.residualdmg)))))))
            if has(b, i, s, volatile) and hp(b, i, s) > 0:
                drop(b, i, s, volatile)
                say(b, i, T.hazed, s, what=volatile)


@wp.func(inline=False)
def recovers(b: Batch, i: int, s: int) -> bool:
    """Whether a healing move works"""
    lost = max_hp(b, i, s) - hp(b, i, s)
    if lost == 0:
        return False
    if (lost == 255 or lost == 511) and hp(b, i, s) % 256 != 0:
        hint(b, i, HINT.recovery, 0)
        return False
    return True


@wp.func(inline=False)
def simple_code(b: Batch, i: int, u: int, t: int) -> int:
    """The moves' own ``onHit``: TRUE, FALSE or CALL"""
    TRUE; FALSE; SLP  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if row == M.payday:
        write(b, i, T.pay_day, -1, 0, -1, 0, 0)
    elif row == M.conversion:
        for k in range(2):
            b[0].types[u, k, i] = b[0].types[t, k, i]
        see_types(b, i, u)
        say(b, i, T.types_taken, u, by=t, value=b[0].types[u, 0, i], cause=b[0].types[u, 1, i])
    elif row == M.haze:
        haze(b, i, u)
    elif row == M.metronome:
        called = b[0].metronome_pool[roll(b, i, b[0].metronome_pool.shape[0])]
        return call_move(b, i, called, u, row, 0)
    elif row == M.mirrormove:
        copied = b[0].last_move[1 - u, i] + 0
        if copied == -1 or copied == M.mirrormove:
            return FALSE
        return call_move(b, i, copied, u, row, 0)
    elif row == M.mimic:
        count = int(0)
        for k in range(MOVES):
            count += int(b[0].slot_move[t, k, i] >= 0)
        if count == 0:
            return FALSE
        pick = int(roll(b, i, count))
        place = b[0].selected_slot[u, i]
        for k in range(MOVES):
            learned = b[0].slot_move[t, k, i] + 0
            if learned >= 0:
                if pick == 0:
                    b[0].slot_move[u, place, i] = learned
                    b[0].slot_virtual[u, place, i] = 1
                    b[0].slot_disabled[u, place, i] = 0
                    b[0].slot_used[u, place, i] = 0
                    say(b, i, T.mimic, u, value=learned)
                    break
                pick -= 1
    elif row == M.recover or row == M.softboiled:
        if not recovers(b, i, t):
            return FALSE
        heal_from(b, i, t, max_hp(b, i, t) // 2, u, FX.move + row)
    elif row == M.rest:
        if not recovers(b, i, t):
            return FALSE
        if begin_status(b, i, t, SLP, u, FX.move + row) != TRUE:
            return FALSE
        b[0].status_time[t, active(b, i, t), i] = 2
        heal_from(b, i, t, max_hp(b, i, t), u, FX.move + row)
    elif row == M.substitute:
        if max_hp(b, i, t) > 3 and hp(b, i, t) > 0:
            lose_hp(b, i, t, max_hp(b, i, t) // 4, -1, 0)
            say(b, i, T.damage, t)
    elif row == M.transform:
        return transform(b, i, u, t, 0)
    return TRUE


@wp.func(inline=False)
def give_status(b: Batch, i: int, u: int, t: int, new: int, secondary: bool):
    """A move's ``status``"""
    TRUE; SLP; BRN; PAR  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    effect = move_effect(b, i)
    if new == SLP and has(b, i, t, V.mustrecharge):  # whatever status it has
        if begin_status(b, i, t, new, u, effect) == TRUE:
            drop(b, i, t, V.mustrecharge)
            hint(b, i, HINT.slept, 0)
    elif status(b, i, t) == 0:
        if begin_status(b, i, t, new, u, effect) == TRUE and (new == BRN or new == PAR):
            weaken(b, i, t)
    elif not secondary:
        say(b, i, wp.where(status(b, i, t) == new, T.fail_status, T.fail), t)


@wp.func(inline=False)
def simple_effects(b: Batch, i: int, u: int, t: int) -> int:
    """What a move does besides damage: TRUE, FALSE if it failed, or CALL"""
    TRUE; FALSE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    effect = move_effect(b, i)
    change = stages_at(b, i, _STAGES)
    if any_stage(change) and hp(b, i, t) > 0:
        if raise_stages(b, i, t, change, u, effect) != TRUE:
            say(b, i, T.fail, t)
            return FALSE
        weaken(b, i, 1 - u)  # the loss from paralysis or a burn counts once more
    if mv(b, i, C.main_status) != 0:
        give_status(b, i, u, t, mv(b, i, C.main_status), False)
    if mv(b, i, C.main_volatile) != 0:
        add_simple(b, i, t, mv(b, i, C.main_volatile), u, effect)
    code = simple_code(b, i, u, t)
    if has(b, i, t, V.rage) and mv(b, i, C.category) != 2 and mv(b, i, C.selfdestruct) == 0:
        rage_builds(b, i, t, u)
    if code == FALSE:
        say(b, i, T.fail, t)
    return code


@wp.func(inline=False)
def simple_secondary(b: Batch, i: int, u: int, t: int):
    """The one secondary effect that a move can have"""
    TRUE; PAR; BRN; FRZ  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if mv(b, i, C.max_hits) > 1 and mv(b, i, C.hit) != mv(b, i, C.min_hits):  # only the last hit has it
        return
    new = mv(b, i, C.main_status + EFFECT_SIZE)
    volatile = mv(b, i, C.main_volatile + EFFECT_SIZE)
    if (new == PAR or new == BRN or new == FRZ) and has_type(b, i, t, mv(b, i, C.type)):  # no draw either
        return
    if roll(b, i, 256) >= (mv(b, i, C.chance_0) * 256 + 99) // 100 - int(volatile == V.confusion):
        return
    change = stages_at(b, i, _STAGES + EFFECT_SIZE)
    if any_stage(change):
        if raise_stages(b, i, t, change, u, move_effect(b, i)) != TRUE:
            say(b, i, T.fail, t)
            return
        weaken(b, i, 1 - u)
    if new != 0:
        give_status(b, i, u, t, new, True)
    if volatile != 0:
        add_simple(b, i, t, volatile, u, move_effect(b, i))


@wp.func(inline=False)
def simple_try(b: Batch, i: int, u: int, t: int) -> int:
    """The move's own ``onTryHit``"""
    TRUE; FALSE; NULL  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if row == M.disable:
        for k in range(MOVES):
            if b[0].slot_move[t, k, i] >= 0 and b[0].slot_pp[t, k, i] > 0:
                return TRUE
        return FALSE
    if (row == M.reflect and has(b, i, t, V.reflect)) or (row == M.lightscreen and has(b, i, t, V.lightscreen)):
        return FALSE
    if row == M.substitute:
        if has(b, i, t, V.substitute):
            say(b, i, T.fail_substitute, t)
            return NULL
        if 4 * hp(b, i, t) < max_hp(b, i, t):
            say(b, i, T.fail_weak, t)
            return NULL
    if row == M.splash:
        write(b, i, T.nothing, -1, 0, -1, 0, 0)
    return TRUE


@wp.func(inline=False)
def hit_doll(b: Batch, i: int, u: int, t: int) -> int:
    """A Substitute's ``onTryHit``: TRUE if the move reaches the Pokemon, 0 if the Substitute took it, FALSE or NULL if it failed"""
    TRUE; FALSE; NULL; PSN; TOX  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if mv(b, i, C.category) == 2:
        new = mv(b, i, C.main_status)
        if new == PSN or new == TOX or (any_stage(stages_at(b, i, _STAGES)) and u != t) or mv(b, i, C.main_volatile) == V.confusion:
            return FALSE
        return TRUE
    if mv(b, i, C.main_volatile) != 0 and u == t:
        return TRUE
    amount = int(0)
    if mv(b, i, C.hit) > 1:
        amount = b[0].last_damage[i]
    else:
        amount = work_out(b, i, u, t)
    if amount < 0:
        return NULL
    b[0].last_damage[i] = amount
    if wear_doll(b, i, t, amount):
        if amount > 0:
            recoil(b, i, u, amount)
        if mv(b, i, C.drain_num) != 0:
            drained = wp.max(amount * mv(b, i, C.drain_num) // mv(b, i, C.drain_den), 1)
            b[0].last_damage[i] = drained
            heal(b, i, u, drained, t, FX.drain)
        if mv(b, i, C.sec0_volatile) == V.confusion:
            if roll(b, i, 256) < (mv(b, i, C.chance_0) * 256 + 99) // 100 - 1:
                add_simple(b, i, t, V.confusion, u, move_effect(b, i))
                hint(b, i, HINT.doll_confused, 0)
    return 0


@wp.func(inline=False)
def simple_hit(b: Batch, i: int, u: int, t: int) -> int:
    """``moveHit``: an amount of damage, UNDEF if it did none, FALSE if it failed, or CALL"""
    TRUE; FALSE; NULL; UNDEF  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    set_active_move(b, i, u, t)
    had = has(b, i, t, V.substitute)
    reached = simple_try(b, i, u, t)
    if reached == TRUE and had:
        reached = hit_doll(b, i, u, t)
    if reached == FALSE or reached == NULL:
        if reached == FALSE:
            say(b, i, T.fail, t)
        return FALSE
    real = reached == TRUE
    dealt = int(0)
    if real:
        dealt = work_out(b, i, u, t)
        if dealt >= 0 and hp(b, i, t) > 0:
            dealt = wp.min(dealt, hp(b, i, t))
            b[0].last_damage[i] = dealt
            damage(b, i, t, dealt, u, move_effect(b, i), False)
            if dealt > 0:
                if mv(b, i, C.drain_num) != 0:
                    drained = wp.max(dealt * mv(b, i, C.drain_num) // mv(b, i, C.drain_den), 1)
                    b[0].last_damage[i] = drained
                    heal(b, i, u, drained, t, FX.drain)
                recoil(b, i, u, dealt)
        if dealt == FALSE:
            return FALSE
        done = simple_effects(b, i, u, t)
        if done != TRUE:
            return done
    volatile = mv(b, i, C.main_self_volatile)
    if volatile != 0 and volatile != V.lockedmove and (not had or has(b, i, t, V.substitute) or volatile == V.partialtrappinglock):
        add_simple(b, i, u, volatile, u, move_effect(b, i))
    if real and hp(b, i, t) > 0 and mv(b, i, C.secondaries) > 0:
        simple_secondary(b, i, u, t)
    return dealt


@wp.func(inline=False)
def simple_accuracy(b: Batch, i: int, u: int, t: int) -> bool:
    """Whether the move hits: a number of 256ths, which Thrash and Rage keep and lower again and again"""
    SLP; ACCURACY; EVASION  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if mv(b, i, C.accuracy) == 0 or (mv(b, i, C.main_status) == SLP and has(b, i, t, V.mustrecharge)):
        return True
    chance = int(mv(b, i, C.accuracy) * 255 // 100)
    if row == M.fissure and mv(b, i, C.ohko) == 0:  # NO_MOVE has 31.64%
        chance = 80
    kept = has(b, i, u, V.lockedmove) or has(b, i, u, V.rage)
    if kept:
        chance = b[0].lock_accuracy[u, i]
    for k in range(2):
        stage = wp.where(k == 0, b[0].boosts[u, ACCURACY, i], -b[0].boosts[t, EVASION, i])
        if stage >= 0:
            chance = chance * (2 + stage) // 2
        else:
            chance = chance * wp.where(stage == -1, 66, wp.where(stage == -2, 50, wp.where(stage == -3, 40, wp.where(stage == -4, 33,
                wp.where(stage == -5, 28, 25))))) // 100
    chance = wp.clamp(chance, 1, 255)
    if kept:
        b[0].lock_accuracy[u, i] = chance
    if u != t and has(b, i, t, V.partiallytrapped) and b[0].by[t, V.partiallytrapped - CB, i] == active(b, i, u):
        return True
    if roll(b, i, 256) < chance + int(u == t):
        return True
    note(b, i, MISSED)
    say(b, i, T.miss_plain, u)
    if chance == 255:
        hint(b, i, HINT.unlucky_1, 0)
    return False


@wp.func(inline=False)
def try_simple(b: Batch, i: int, u: int, t: int) -> int:
    """``tryMoveHit``: FALSE if the move failed, CALL, or TRUE"""
    TRUE; FALSE; SPE; BRN; FRZ  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    explodes = mv(b, i, C.selfdestruct) != 0
    if mv(b, i, C.main_self_volatile) == V.lockedmove:
        if has(b, i, u, V.lockedmove):
            left = b[0].extra[u, V.lockedmove - CB, i] - 1
            b[0].extra[u, V.lockedmove - CB, i] = left
            if left == 0:
                drop(b, i, u, V.confusion)
                add_simple(b, i, u, V.confusion, u, V.lockedmove)
        else:
            add_simple(b, i, u, V.lockedmove, u, move_effect(b, i))
    if has(b, i, t, V.invulnerability) and u != t and row != M.swift and row != M.transform:
        write(b, i, T.invulnerable, -1, 0, ref(b, i, t), 0, 0)
        note(b, i, MISSED)
        say(b, i, T.miss_plain, u)
        if explodes:
            faint(b, i, u, u, FX.move + row)
        return FALSE
    if move_immune(b, i, t, mv(b, i, C.type), mv(b, i, C.ignores_immunity)):
        say(b, i, T.immune, t)
        if explodes:
            faint(b, i, u, u, FX.move + row)
        return FALSE
    if not works_on(b, i, u, t):
        say(b, i, T.immune, t)
        return FALSE
    if mv(b, i, C.ohko) != 0 and b[0].modified[t, SPE, i] > b[0].modified[u, SPE, i]:
        say(b, i, T.immune_ohko, t)
        return FALSE
    result = int(FALSE)
    if not simple_accuracy(b, i, u, t):
        b[0].last_damage[i] = 0
    elif mv(b, i, C.max_hits) > 1:
        count = int(mv(b, i, C.min_hits))
        if mv(b, i, C.max_hits) == 5:
            chance = roll(b, i, 8)
            count = 2 + int(chance > 2) + int(chance > 5) + int(chance > 6)
        set_mv(b, i, C.min_hits, count)
        landed = int(0)
        for hit in range(1, count + 1):
            if hp(b, i, t) == 0 or hp(b, i, u) == 0:
                break
            set_mv(b, i, C.hit, hit)
            done = simple_hit(b, i, u, t)
            if done == FALSE:
                break
            landed += 1
            result = TRUE
            if hit == 1:
                set_mv(b, i, C.total_damage, 1 + wp.max(done, 0))
            if b[0].doll_broke[t, active(b, i, t), i] != 0:
                break
        if landed == 0:
            return TRUE
        say(b, i, T.hitcount, t, value=landed)
    else:
        result = simple_hit(b, i, u, t)
        if result == CALL:
            return CALL
    if explodes:
        if b[0].doll_broke[t, active(b, i, t), i] == 0:
            faint(b, i, u, u, FX.move + row)
        else:
            hint(b, i, HINT.doll_saved, FX.move + row)
    if result == FALSE:
        drop(b, i, u, V.partialtrappinglock)
        return FALSE
    if mv(b, i, C.ohko) != 0:
        write(b, i, T.ohko, -1, 0, -1, 0, 0)
    if status(b, i, t) == FRZ and mv(b, i, C.sec0_status) == BRN:
        cure_status(b, i, t)
    return TRUE


# Using a move


@wp.func(inline=False)
def use_simple(b: Batch, i: int, u: int, t: int, cause: int) -> int:
    """``useMoveInner``: CALL if the move calls another one"""
    TRUE; FALSE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    set_active_move(b, i, u, t)
    write_move(b, i, T.move, u, row, ref(b, i, t), cause)
    if row == M.teleport:
        return TRUE
    if mv(b, i, C.main_self_volatile) == V.partialtrappinglock and has(b, i, t, V.mustrecharge):
        drop(b, i, t, V.mustrecharge)
        hint_once(b, i, 32, HINT.no_recharge)
    if charges(row):
        if has(b, i, u, V.twoturnmove):
            drop(b, i, u, V.twoturnmove)
            drop(b, i, u, V.invulnerability)
        else:
            say(b, i, T.prepare, u, what=FX.move + row)
            add_simple(b, i, u, V.twoturnmove, t, FX.move + row)
            note(b, i, STILL)
            if row == M.dig or row == M.fly:
                add_simple(b, i, u, V.invulnerability, t, FX.move + row)
            return TRUE
    if not keeps_damage(row):
        b[0].last_damage[i] = 0
    result = try_simple(b, i, u, t)
    if result == CALL:
        return CALL
    if (mv(b, i, C.selfdestruct) != 0 or row == M.disable) and has(b, i, t, V.rage) and b[0].boosts[t, 0, i] < 6:
        rage_builds(b, i, t, u)
        once = wp.where(row == M.disable, 64, wp.where(row == M.explosion, 128, 256))
        if (b[0].hinted[i] & once) == 0:
            b[0].hinted[i] = b[0].hinted[i] | once
            hint(b, i, HINT.raged, FX.move + row)
    if result == FALSE and mv(b, i, C.crash) != 0:
        harm_itself(b, i, u, 1, 0)
    return TRUE


@wp.func
def pretend_trapped(b: Batch, i: int, s: int):
    """``fakepartiallytrapped``: the players do not know that a trapping move is over"""
    c = V.fakepartiallytrapped - CB
    if not has(b, i, s, V.fakepartiallytrapped):
        put(b, i, s, V.fakepartiallytrapped, 2)
    b[0].by[s, c, i] = active(b, i, 1 - s)


@wp.func(inline=False)
def simple_after_move(b: Batch, i: int, u: int, t: int):
    """The ``AfterMove`` event"""
    if has(b, i, u, V.lockedmove):
        if b[0].extra[u, V.lockedmove - CB, i] <= 0 and hp(b, i, u) > 0:
            drop(b, i, u, V.lockedmove)
    if has(b, i, u, V.mustrecharge):
        if hp(b, i, t) == 0:
            drop(b, i, u, V.mustrecharge)
        else:
            say(b, i, T.start, u, what=V.mustrecharge)
    if has(b, i, u, V.partialtrappinglock):
        turns = b[0].turns[u, V.partialtrappinglock - CB, i] + 0
        if hp(b, i, t) == 0:
            drop(b, i, u, V.partialtrappinglock)
        elif turns == 1:
            if b[0].lock_length[u, i] != 5:
                pretend_trapped(b, i, u)
                pretend_trapped(b, i, t)
        else:
            add_simple(b, i, t, V.partiallytrapped, u, move_effect(b, i))
            if b[0].lock_length[u, i] - turns > 0:
                b[0].extra[t, V.partiallytrapped - CB, i] = 1


@wp.func(inline=False)
def simple_after_self(b: Batch, i: int, s: int, target: int):
    """The ``AfterMoveSelf`` event: waking up, then what poison, burns and Leech Seed do to a Pokemon that moved at ``target``, a ``ref`` or -1. A
    user that has just felled itself still feeds the foe."""
    BRN; PSN; TOX; SLP; CB  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    each = wp.max(max_hp(b, i, s) // 16, 1)
    ill = status(b, i, s) + 0
    counted = has(b, i, s, V.residualdmg)
    hurts = ill == BRN or ill == PSN or ill == TOX
    if counted and hurts:
        set_data(b, i, s, V.residualdmg, data(b, i, s, V.residualdmg) + 1)
    times = int(1)
    if counted:
        times = data(b, i, s, V.residualdmg) + 0
    if ill == SLP and b[0].status_time[s, active(b, i, s), i] <= 0:
        cure_status(b, i, s)
    if ill == TOX:
        damage(b, i, s, each * times, -1, V.tox, False)
    elif hurts:
        suffer(b, i, s, each * times, target, CB + ill - 1)
        if counted:
            hint_once(b, i, 1, HINT.toxic_1)
    foe = 1 - s
    if has(b, i, s, V.leechseed) and hp(b, i, foe) > 0:
        times = 1
        if counted:
            times = data(b, i, s, V.residualdmg) + 1
            set_data(b, i, s, V.residualdmg, times)
        done = int(0)
        if hp(b, i, s) > 0:
            done = damage(b, i, s, each * times, foe, V.leechseed, False)
        if counted:
            hint_once(b, i, 4, HINT.seed_toxic)
        if each * times > done:
            hint_once(b, i, 8, HINT.seed_full)
        heal(b, i, foe, each * times, s, V.leechseed)


@wp.func(inline=False)
def use_moves(b: Batch, i: int, chosen: int, u: int, first_cause: int):
    """``useMove``. A move that Metronome or Mirror Move calls is the last thing either does."""
    CALL  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = int(chosen)
    cause = int(first_cause)
    t = int(1 - u)
    while True:
        if row == NO_MOVE:
            load_move(b, i, M.fissure)
            set_mv(b, i, C.power, 102)
            set_mv(b, i, C.ohko, 0)
            set_mv(b, i, C.type, b[0].no_type)
            set_mv(b, i, C.category, 1)
        else:
            load_move(b, i, row)
        t = 1 - u
        if mv(b, i, C.target) == 1:
            t = u
        if cause == FX.move + M.metronome or cause == FX.move + M.mirrormove:
            if charges(row):
                spend_pp(b, i, u, -1)
            k = b[0].selected_slot[u, i]
            slot = active(b, i, u)
            if b[0].transformed[u, i] != 0 and b[0].moves[u, slot, k, i] >= 0:
                b[0].pp[u, slot, k, i] = (b[0].pp[u, slot, k, i] + 1) % 64
        counterable = int((mv(b, i, C.type) == b[0].normal or mv(b, i, C.type) == b[0].fighting) and mv(b, i, C.power) > 0)
        b[0].counterable[u, i] = counterable
        b[0].enemy_counterable[u, i] = counterable
        if not charges(row) or has(b, i, u, V.twoturnmove):
            b[0].last_move[u, i] = mv(b, i, C.row)
        if use_simple(b, i, u, t, cause) != CALL:
            break
        cause = FX.move + row
        row = b[0].call[0, i] + 0
        b[0].selected[u, i] = row
        b[0].enemy_selected[u, i] = row
    simple_after_move(b, i, u, t)
    if hp(b, i, t) > 0:
        simple_after_self(b, i, u, wp.where(t == u, -1, ref(b, i, t)))


@wp.func(inline=False)
def release_simple(b: Batch, i: int, s: int):
    """Bide strikes back with twice the damage done since it began, by either side"""
    foe = 1 - s
    say(b, i, T.end, s, what=V.bide)
    stored = data(b, i, s, V.bide) + 0
    if stored == 0:
        say(b, i, T.fail, s)
    else:
        load_move(b, i, M.bide)
        set_active_move(b, i, s, foe)
        if has(b, i, foe, V.substitute):
            b[0].last_damage[i] = 2 * stored
            wear_doll(b, i, foe, 2 * stored)
        elif hp(b, i, foe) > 0:
            amount = wp.min(2 * stored, hp(b, i, foe))
            b[0].last_damage[i] = amount
            damage(b, i, foe, amount, s, FX.move + M.bide, False)
            if has(b, i, foe, V.rage):
                rage_builds(b, i, foe, s)
    drop(b, i, s, V.bide)


@wp.func
def let_go_of_locks(b: Batch, i: int, s: int):
    if hp(b, i, s) > 0:
        drop(b, i, s, V.bide)
        drop(b, i, s, V.twoturnmove)
        drop(b, i, s, V.partialtrappinglock)
        drop(b, i, s, V.lockedmove)


@wp.func(inline=False)
def may_move(b: Batch, i: int, u: int, t: int) -> bool:
    """The ``BeforeMove`` event"""
    FRZ; SLP; PAR; ATK; DEF  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    slot = active(b, i, u)
    if status(b, i, u) == FRZ:
        say(b, i, T.cant, u, what=V.frz)
        b[0].last_move[u, i] = -1
        return False
    if status(b, i, u) == SLP:
        b[0].status_time[u, slot, i] = b[0].status_time[u, slot, i] - 1
        if b[0].status_time[u, slot, i] > 0:
            say(b, i, T.cant, u, what=V.slp)
        b[0].last_move[u, i] = -1
        return False
    if has(b, i, u, V.partiallytrapped):
        say(b, i, T.cant, u, what=V.partiallytrapped)
        return False
    if has(b, i, u, V.flinch):
        say(b, i, T.cant, u, what=V.flinch)
        return False
    if has(b, i, u, V.mustrecharge):
        say(b, i, T.cant, u, what=V.mustrecharge)
        drop(b, i, u, V.mustrecharge)
        return False
    if has(b, i, u, V.disable):
        left = b[0].extra[u, V.disable - CB, i] - 1
        b[0].extra[u, V.disable - CB, i] = left
        if left == 0:
            end(b, i, u, V.disable)
        else:
            row = mv(b, i, C.row) + 0
            if has(b, i, u, V.bide):
                row = M.bide
            if row == data(b, i, u, V.disable):
                say(b, i, T.cant, u, what=V.disable, value=row)
                drop(b, i, u, V.twoturnmove)
                return False
    if has(b, i, u, V.confusion):
        set_data(b, i, u, V.confusion, data(b, i, u, V.confusion) - 1)
        if data(b, i, u, V.confusion) == 0:
            end(b, i, u, V.confusion)
        else:
            say(b, i, T.active, u, what=V.confusion)
            if roll(b, i, 256) >= 128:
                power = (2 * b[0].level[u, slot, i] // 5 + 2) * b[0].modified[u, ATK, i] * 40
                harm_itself(b, i, u, power // b[0].modified[u, DEF, i] // 50 + 2, FX.confused)
                let_go_of_locks(b, i, u)
                if hp(b, i, u) > 0:
                    drop(b, i, u, V.invulnerability)
                return False
    if status(b, i, u) == PAR:
        if roll(b, i, 256) < 63:
            say(b, i, T.cant, u, what=V.par)
            if has(b, i, u, V.twoturnmove) and has(b, i, u, V.invulnerability):
                hint_once(b, i, 16, HINT.still_away)
            let_go_of_locks(b, i, u)
            return False
    if has(b, i, u, V.partialtrappinglock):
        if t == u or b[0].by[u, V.partialtrappinglock - CB, i] != active(b, i, t):
            drop(b, i, u, V.partialtrappinglock)
    if has(b, i, u, V.bide):
        set_data(b, i, u, V.bide, data(b, i, u, V.bide) + b[0].last_damage[i])
        left = b[0].extra[u, V.bide - CB, i] - 1
        b[0].extra[u, V.bide - CB, i] = left
        if left == 0:
            release_simple(b, i, u)
        else:
            say(b, i, T.bides, u)
        return False
    return True


@wp.func(inline=False)
def run_move_1(b: Batch, i: int, u: int, chosen: int):
    """``runMove``"""
    SLP  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = int(chosen)
    t = 1 - u
    load_move(b, i, row)
    if row == CANNOT_MOVE:
        if status(b, i, u) == SLP:
            hint(b, i, HINT.sleep_waits, 0)
        elif locked_move(b, i, u) != -1:
            hint(b, i, HINT.soft_locked, 0)
        elif only_move(b, i, u) != -1:
            hint(b, i, HINT.bide_locked, 0)
        clear_active_move(b, i, True)
        simple_after_self(b, i, u, ref(b, i, t))
        return
    if mv(b, i, C.target) == 1:
        t = u
    target = wp.where(t == u, -1, ref(b, i, t))
    b[0].doll_broke[t, active(b, i, t), i] = 0
    set_active_move(b, i, u, t)
    if not may_move(b, i, u, t):
        clear_active_move(b, i, True)
        simple_after_self(b, i, u, target)
        return
    cause = int(0)
    if row != M.struggle:
        locked = only_move(b, i, u) != -1
        if locked:
            cause = FX.move + row
        if (not locked and not charges(row)) or has(b, i, u, V.twoturnmove):
            spend_pp(b, i, u, 1)
        if not locked and row != b[0].enemy_selected[u, i]:
            hint(b, i, HINT.desync, 0)
            hint(b, i, HINT.desync_shown, 0)
    if row == NO_MOVE:
        hint(b, i, HINT.no_move, 0)
    use_moves(b, i, row, u, cause)
