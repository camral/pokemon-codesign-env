"""Gen 4 singles battles in Warp: turn order, damage, switching, status, stat stages and table-driven moves.

Each function follows the Showdown function named in its docstring, including every random draw it takes and their order,
so a battle with the same seed, teams and choices stays equal to the real simulator. Pokemon have no ability or item yet.
Warp evaluates both sides of ``and`` and ``or``, so ``roll`` must never sit inside one,
and unpacking array reads into a tuple keeps references to the arrays, so kernels assign one variable per line.

Arrays are indexed [side, ..., lane]. A Pokemon is named by its team-sheet slot; ``order`` maps the current position in
the party (what a switch choice names) to the slot, and position 0 is the active one.
"""

import numpy as np
import warp as wp

from .rng import Seed, below, draw, next_seed
from .tables import BOOSTS, COLUMN, EFFECT_SIZE, STATS, STATUS, Tables

TEAM, MOVES, QUEUE = 6, 4, 6
WAIT, MOVE, SWITCH = 0, 1, 2  # what a side is asked for
NO_ACTION = -1  # 0-3 use a move, 4-9 switch to that party position
BRN, PSN, TOX, PAR, SLP, FRZ = (STATUS[name] for name in ("brn", "psn", "tox", "par", "slp", "frz"))
SPE, ACCURACY, EVASION = BOOSTS.index("spe"), BOOSTS.index("accuracy"), BOOSTS.index("evasion")
MAX_TURNS = 1000

# Showdown's action orders. They also say what a queued action is.
INSTASWITCH, RUN_SWITCH, SWITCH_OUT, USE_MOVE, RESIDUAL = 3, 101, 103, 200, 300

C = type("C", (), COLUMN)  # C.power is the column of a move's power: kernels can read class attributes, not dicts
wp.set_module_options({"enable_backward": False})


@wp.struct
class Battles:
    # Rules
    move: wp.array2d(dtype=int)
    effect: wp.array2d(dtype=int)
    immune: wp.array2d(dtype=int)
    status_immune: wp.array2d(dtype=int)
    struggle: int
    fire: int
    # Teams
    size: wp.array2d(dtype=int)
    level: wp.array3d(dtype=int)
    max_hp: wp.array3d(dtype=int)
    stats: wp.array4d(dtype=int)
    types: wp.array4d(dtype=int)
    moves: wp.array4d(dtype=int)
    # Pokemon
    hp: wp.array3d(dtype=int)
    status: wp.array3d(dtype=int)
    status_time: wp.array3d(dtype=int)
    fainted: wp.array3d(dtype=int)
    pp: wp.array4d(dtype=int)
    # Sides
    order: wp.array3d(dtype=int)
    boosts: wp.array3d(dtype=int)
    confusion: wp.array2d(dtype=int)
    flinch: wp.array2d(dtype=int)
    speed: wp.array2d(dtype=int)
    left: wp.array2d(dtype=int)
    request: wp.array2d(dtype=int)
    # Battle
    seed: wp.array(dtype=Seed)
    turn: wp.array(dtype=int)
    mid_turn: wp.array(dtype=int)
    ended: wp.array(dtype=int)
    winner: wp.array(dtype=int)
    # Queued actions: order, priority, speed, side, slot, argument
    queue: wp.array3d(dtype=int)
    queue_length: wp.array(dtype=int)


Action = wp.types.vector(length=6, dtype=int)
CritOdds = wp.types.vector(length=5, dtype=int)


@wp.func
def roll(b: Battles, i: int, n: int) -> int:
    """``random(n)``"""
    seed = next_seed(b.seed[i])
    b.seed[i] = seed
    return below(draw(seed), n)


@wp.func
def active(b: Battles, i: int, s: int) -> int:
    return b.order[s, 0, i]


@wp.func
def modify(value: int, numerator: int, denominator: int) -> int:
    """``modify``: multiply by a fraction in 4096ths, rounding half down."""
    return int((wp.int64(value) * wp.int64(numerator * 4096 // denominator) + wp.int64(2047)) // wp.int64(4096))


@wp.func
def boosted(stat: int, stage: int) -> int:
    if stage >= 0:
        return stat * (2 + stage) // 2
    return stat * 2 // (2 - stage)


# Turn order


@wp.func
def action_speed(b: Battles, i: int, s: int) -> int:
    """``getActionSpeed``"""
    slot = active(b, i, s)
    speed = boosted(b.stats[s, slot, SPE, i], b.boosts[s, SPE, i])
    if b.status[s, slot, i] == PAR:
        speed = modify(speed, 1, 4)
    return speed


@wp.func
def update_speed(b: Battles, i: int):
    for s in range(2):
        if b.fainted[s, active(b, i, s), i] == 0:
            b.speed[s, i] = action_speed(b, i, s)


@wp.func
def each_event(b: Battles, i: int):
    """``eachEvent`` with no handlers: sorting the active Pokemon still draws when their speeds tie."""
    if b.fainted[0, active(b, i, 0), i] == 0 and b.fainted[1, active(b, i, 1), i] == 0 and b.speed[0, i] == b.speed[1, i]:
        roll(b, i, 2)


@wp.func
def queued(b: Battles, i: int, k: int) -> Action:
    return Action(b.queue[0, k, i], b.queue[1, k, i], b.queue[2, k, i], b.queue[3, k, i], b.queue[4, k, i], b.queue[5, k, i])


@wp.func
def put(b: Battles, i: int, k: int, a: Action):
    for field in range(6):
        b.queue[field, k, i] = a[field]


@wp.func
def compare(a: Action, c: Action) -> int:
    """``comparePriority``: negative if ``a`` goes first."""
    if a[0] != c[0]:
        return a[0] - c[0]
    if a[1] != c[1]:
        return c[1] - a[1]
    return c[2] - a[2]


@wp.func
def shift_queue(b: Battles, i: int) -> Action:
    first = queued(b, i, 0)
    for k in range(1, b.queue_length[i]):
        put(b, i, k - 1, queued(b, i, k))
    b.queue_length[i] = b.queue_length[i] - 1
    return first


@wp.func
def insert_action(b: Battles, i: int, a: Action):
    """``insertChoice``: before the first action that is slower, at a random place among those that tie."""
    n = b.queue_length[i]
    first = int(-1)
    last = int(n)
    for k in range(n):
        order = compare(a, queued(b, i, k))
        if order <= 0 and first < 0:
            first = k
        if order < 0:
            last = k
            break
    if first < 0:
        first = n
    elif first != last:
        first += roll(b, i, last + 1 - first)
    for k in range(n, first, -1):
        put(b, i, k, queued(b, i, k - 1))
    put(b, i, first, a)
    b.queue_length[i] = n + 1


# Fainting and switching


@wp.func
def clear_volatiles(b: Battles, i: int, s: int):
    for stat in range(7):
        b.boosts[s, stat, i] = 0
    b.confusion[s, i] = 0
    b.flinch[s, i] = 0


@wp.func
def check_win(b: Battles, i: int):
    if b.ended[i] != 0:
        return
    if b.left[0, i] == 0 or b.left[1, i] == 0:
        b.ended[i] = 1
        b.winner[i] = -1
        if b.left[0, i] > 0:
            b.winner[i] = 0
        if b.left[1, i] > 0:
            b.winner[i] = 1


@wp.func
def faint_messages(b: Battles, i: int, check: bool):
    """``faintMessages``"""
    if b.ended[i] != 0:
        return
    any_fainted = False
    for s in range(2):
        slot = active(b, i, s)
        if b.hp[s, slot, i] == 0 and b.fainted[s, slot, i] == 0:
            b.fainted[s, slot, i] = 1
            b.status[s, slot, i] = 0
            b.left[s, i] = b.left[s, i] - 1
            clear_volatiles(b, i, s)
            any_fainted = True
    if any_fainted and check:
        check_win(b, i)


@wp.func
def enter(b: Battles, i: int, s: int):
    """The end of ``switchIn``: the new active Pokemon queues its arrival."""
    b.speed[s, i] = action_speed(b, i, s)
    insert_action(b, i, Action(RUN_SWITCH, 0, b.speed[s, i], s, active(b, i, s), 0))


@wp.func
def switch_in(b: Battles, i: int, s: int, slot: int):
    """``switchIn``"""
    clear_volatiles(b, i, s)
    for position in range(1, TEAM):
        if b.order[s, position, i] == slot:
            b.order[s, position, i] = active(b, i, s)
    b.order[s, 0, i] = slot
    enter(b, i, s)


# Damage and effects


@wp.func
def calculate_damage(b: Battles, i: int, s: int, t: int, power: int, move_type: int, category: int, crit: bool, halve_defense: bool) -> int:
    """The formula in ``getDamage`` and Gen 4's ``modifyDamage``. ``t`` equals ``s`` when a Pokemon hits itself in confusion."""
    user = active(b, i, s)
    target = active(b, i, t)
    stat = 2 * category  # atk and def, or spa and spd
    attack_stage = b.boosts[s, stat, i]
    defense_stage = b.boosts[t, stat + 1, i]
    if crit:
        attack_stage = wp.max(attack_stage, 0)
        defense_stage = wp.min(defense_stage, 0)
    attack = boosted(b.stats[s, user, stat, i], attack_stage)
    defense = boosted(b.stats[t, target, stat + 1, i], defense_stage)
    if halve_defense and category == 0:
        defense = wp.max(defense // 2, 1)
    damage = (2 * b.level[s, user, i] // 5 + 2) * power * attack // defense // 50
    if b.status[s, user, i] == BRN and category == 0:
        damage = modify(damage, 1, 2)
    damage += 2
    if crit:
        damage = modify(damage, 2, 1)
    damage = damage * (100 - roll(b, i, 16)) // 100
    if move_type != b.effect.shape[0] - 1 and (b.types[s, user, 0, i] == move_type or b.types[s, user, 1, i] == move_type):
        damage = modify(damage, 3, 2)
    doublings = b.effect[move_type, b.types[t, target, 0, i]] + b.effect[move_type, b.types[t, target, 1, i]]
    for _ in range(doublings):
        damage *= 2
    for _ in range(-doublings):
        damage = damage // 2
    return wp.max(damage, 1)


@wp.func
def hurt(b: Battles, i: int, s: int, amount: int) -> int:
    """``damage``: at least 1, at most the HP left. Returns the damage done."""
    slot = active(b, i, s)
    done = wp.min(wp.max(amount, 1), b.hp[s, slot, i])
    b.hp[s, slot, i] = b.hp[s, slot, i] - done
    return done


@wp.func
def heal(b: Battles, i: int, s: int, amount: int):
    slot = active(b, i, s)
    if b.hp[s, slot, i] > 0:
        b.hp[s, slot, i] = wp.min(b.hp[s, slot, i] + wp.max(amount, 1), b.max_hp[s, slot, i])


@wp.func
def set_status(b: Battles, i: int, s: int, status: int) -> bool:
    """``trySetStatus``"""
    slot = active(b, i, s)
    if b.hp[s, slot, i] == 0 or b.status[s, slot, i] != 0:
        return False
    if b.status_immune[status, b.types[s, slot, 0, i]] + b.status_immune[status, b.types[s, slot, 1, i]] > 0:
        return False
    b.status[s, slot, i] = status
    b.status_time[s, slot, i] = 0
    if status == SLP:
        b.status_time[s, slot, i] = 2 + roll(b, i, 4)
    return True


@wp.func
def boost(b: Battles, i: int, s: int, row: int, column: int) -> bool:
    """``boost`` with the seven stages stored from ``column`` of a move's row. Returns whether any stage changed."""
    if b.hp[s, active(b, i, s), i] == 0:
        return False
    changed = False
    for stat in range(7):
        old = b.boosts[s, stat, i]
        new = wp.clamp(old + b.move[row, column + stat], -6, 6)
        b.boosts[s, stat, i] = new
        changed = changed or new != old
    return changed


@wp.func
def add_volatile(b: Battles, i: int, s: int, volatile: int) -> bool:
    """``addVolatile``"""
    if b.hp[s, active(b, i, s), i] == 0:
        return False
    if volatile == 1:
        if b.flinch[s, i] != 0:
            return False
        b.flinch[s, i] = 1
        return True
    if b.confusion[s, i] != 0:
        return False
    b.confusion[s, i] = 2 + roll(b, i, 4)
    return True


@wp.func
def has_boosts(b: Battles, row: int, column: int) -> bool:
    for stat in range(7):
        if b.move[row, column + stat] != 0:
            return True
    return False


@wp.func
def main_effects(b: Battles, i: int, t: int, row: int) -> bool:
    """``runMoveEffects`` for a status move. False means the move failed."""
    column = C.main_status
    status = b.move[row, column]
    volatile = b.move[row, column + 1]
    tried = False
    worked = False
    if has_boosts(b, row, column + 2):
        tried = True
        worked = boost(b, i, t, row, column + 2)
    if b.move[row, C.heal_num] != 0:
        slot = active(b, i, t)
        if b.hp[t, slot, i] >= b.max_hp[t, slot, i]:
            return False
        heal(b, i, t, b.max_hp[t, slot, i] * b.move[row, C.heal_num] // b.move[row, C.heal_den])
        tried = True
        worked = True
    if status != 0:
        if not set_status(b, i, t, status):
            return False
        tried = True
        worked = True
    if volatile != 0:
        added = add_volatile(b, i, t, volatile)
        tried = True
        worked = worked or added
    return worked or not tried


@wp.func
def hit_once(b: Battles, i: int, s: int, t: int, row: int) -> int:
    """``spreadMoveHit``: one hit. Returns the damage done, or -1 if the move failed."""
    user = active(b, i, s)
    target = active(b, i, t)
    move_type = b.move[row, C.type]
    category = b.move[row, C.category]
    fixed = b.move[row, C.fixed_damage]
    done = 0
    if category != 2:
        if b.move[row, C.ohko] != 0:
            damage = b.max_hp[t, target, i]
        elif fixed < 0:
            damage = b.level[s, user, i]
        elif fixed > 0:
            damage = fixed
        else:
            ratio = b.move[row, C.crit_ratio]
            crit = False
            if ratio > 0:
                odds = CritOdds(16, 8, 4, 3, 2)
                crit = roll(b, i, odds[wp.min(ratio, 5) - 1]) == 0
            halve = b.move[row, C.self_destructs] != 0
            damage = calculate_damage(b, i, s, t, b.move[row, C.power], move_type, category, crit, halve)
        done = hurt(b, i, t, damage)
        if b.move[row, C.drain_num] != 0:
            heal(b, i, s, done * b.move[row, C.drain_num] // b.move[row, C.drain_den])
    elif not main_effects(b, i, t, row):
        return -1

    if b.move[row, C.has_self_boosts] != 0:
        roll(b, i, 100)
        boost(b, i, s, row, C.main_self_atk)
    for k in range(b.move[row, C.secondaries]):
        if roll(b, i, 100) < b.move[row, C.chance_0 + k]:
            column = C.sec0_status + k * EFFECT_SIZE
            boost(b, i, t, row, column + 2)
            if b.move[row, column] != 0:
                set_status(b, i, t, b.move[row, column])
            if b.move[row, column + 1] != 0:
                add_volatile(b, i, t, b.move[row, column + 1])
            boost(b, i, s, row, column + 9)
    if category != 2 and move_type == b.fire and b.status[t, target, i] == FRZ and b.hp[t, target, i] > 0:
        b.status[t, target, i] = 0
    return done


@wp.func
def hits_target(b: Battles, i: int, s: int, t: int, row: int) -> bool:
    """``hitStepTypeImmunity`` and Gen 4's ``hitStepAccuracy``"""
    user = active(b, i, s)
    target = active(b, i, t)
    move_type = b.move[row, C.type]
    if b.move[row, C.ignores_immunity] == 0:
        if b.immune[move_type, b.types[t, target, 0, i]] + b.immune[move_type, b.types[t, target, 1, i]] > 0:
            return False
    if b.move[row, C.ohko] != 0:
        lead = b.level[s, user, i] - b.level[t, target, i]
        if lead < 0:
            return False
        return roll(b, i, 100) < 30 + lead
    if b.move[row, C.accuracy] == 0:
        return True
    # Doubles, one factor at a time, because Showdown compares the draw with an unrounded float.
    accuracy = wp.float64(b.move[row, C.accuracy])
    accuracy_stage = b.boosts[s, ACCURACY, i]
    evasion_stage = b.boosts[t, EVASION, i]
    three = wp.float64(3.0)
    if accuracy_stage > 0:
        accuracy *= wp.float64(3 + accuracy_stage) / three
    else:
        accuracy /= wp.float64(3 - accuracy_stage) / three
    if evasion_stage > 0:
        accuracy /= wp.float64(3 + evasion_stage) / three
    elif evasion_stage < 0:
        accuracy *= wp.float64(3 - evasion_stage) / three
    return wp.float64(roll(b, i, 100)) < accuracy


@wp.func
def can_move(b: Battles, i: int, s: int, slot: int, row: int) -> bool:
    """The ``BeforeMove`` event: sleep and freeze, then flinching, confusion and paralysis."""
    if b.status[s, slot, i] == SLP:
        b.status_time[s, slot, i] = b.status_time[s, slot, i] - 1
        if b.status_time[s, slot, i] > 0:
            return False
        b.status[s, slot, i] = 0
    elif b.status[s, slot, i] == FRZ:
        if roll(b, i, 5) == 0:
            b.status[s, slot, i] = 0
        elif b.move[row, C.defrosts] == 0:
            return False
    if b.flinch[s, i] != 0:
        return False
    if b.confusion[s, i] != 0:
        b.confusion[s, i] = b.confusion[s, i] - 1
        if b.confusion[s, i] != 0:
            if roll(b, i, 2) != 0:
                hurt(b, i, s, calculate_damage(b, i, s, s, 40, b.effect.shape[0] - 1, 0, False, False))
                return False
    if b.status[s, slot, i] == PAR:
        return roll(b, i, 4) != 0
    return True


@wp.func
def hit_loop(b: Battles, i: int, s: int, t: int, row: int):
    """``hitStepMoveHitLoop``"""
    hits = b.move[row, C.min_hits]
    if b.move[row, C.max_hits] != hits:
        k = roll(b, i, 8)
        hits = 2 + int(k > 2) + int(k > 5) + int(k > 6)
    total = int(0)
    for _ in range(hits):
        if b.hp[t, active(b, i, t), i] == 0:
            break
        done = hit_once(b, i, s, t, row)
        if done < 0:
            return
        total += done
        each_event(b, i)
        if b.hp[s, active(b, i, s), i] == 0:
            break
    faint_messages(b, i, b.hp[s, active(b, i, s), i] == 0)
    if total > 0 and b.hp[s, active(b, i, s), i] > 0:
        if b.move[row, C.struggle] != 0:
            hurt(b, i, s, b.max_hp[s, active(b, i, s), i] // 4)
        elif b.move[row, C.recoil_num] != 0:
            hurt(b, i, s, total * b.move[row, C.recoil_num] // b.move[row, C.recoil_den])
    each_event(b, i)


@wp.func
def run_move(b: Battles, i: int, s: int, slot: int, k: int):
    """``runMove`` and ``useMove``. ``k`` is the move slot, or 4 for Struggle."""
    row = b.struggle
    if k < MOVES:
        row = b.moves[s, slot, k, i]
    if not can_move(b, i, s, slot, row):
        return
    if k < MOVES:
        b.pp[s, slot, k, i] = b.pp[s, slot, k, i] - 1
    if b.status[s, slot, i] == FRZ:
        b.status[s, slot, i] = 0  # only a defrosting move gets here
    t = 1 - s
    if b.move[row, C.targets_self] != 0:
        t = s
    if b.fainted[t, active(b, i, t), i] == 0:
        if b.move[row, C.self_destructs] != 0:
            b.hp[s, slot, i] = 0
        if hits_target(b, i, s, t, row):
            hit_loop(b, i, s, t, row)
    faint_messages(b, i, True)
    check_win(b, i)


# The turn


@wp.func
def residual_one(b: Battles, i: int, s: int):
    slot = active(b, i, s)
    status = b.status[s, slot, i]
    max_hp = b.max_hp[s, slot, i]
    if b.fainted[s, slot, i] != 0:
        return
    if status == BRN or status == PSN:
        hurt(b, i, s, max_hp // 8)
    elif status == TOX:
        b.status_time[s, slot, i] = wp.min(b.status_time[s, slot, i] + 1, 15)
        hurt(b, i, s, wp.max(max_hp // 16, 1) * b.status_time[s, slot, i])
    faint_messages(b, i, True)


@wp.func
def has_residual(b: Battles, i: int, s: int) -> bool:
    slot = active(b, i, s)
    status = b.status[s, slot, i]
    return b.fainted[s, slot, i] == 0 and (status == BRN or status == PSN or status == TOX)


@wp.func
def residual(b: Battles, i: int):
    """The ``Residual`` field event. Status damage and expiring flinches are each sorted by speed, drawing on a tie."""
    update_speed(b, i)
    first = 0
    if b.speed[1, i] > b.speed[0, i]:
        first = 1
    tie = b.speed[0, i] == b.speed[1, i]
    if tie and has_residual(b, i, 0) and has_residual(b, i, 1):
        first = roll(b, i, 2)
    if tie and b.flinch[0, i] != 0 and b.flinch[1, i] != 0:
        roll(b, i, 2)
    residual_one(b, i, first)
    if b.ended[i] == 0:
        residual_one(b, i, 1 - first)
    b.flinch[0, i] = 0
    b.flinch[1, i] = 0


@wp.func
def run_action(b: Battles, i: int, a: Action):
    """``runAction``"""
    kind = a[0]
    s = a[3]
    slot = a[4]
    if kind == USE_MOVE:
        if active(b, i, s) != slot or b.fainted[s, slot, i] != 0:
            return
        run_move(b, i, s, slot, a[5])
    elif kind == INSTASWITCH or kind == SWITCH_OUT:
        switch_in(b, i, s, a[5])
    elif kind == RUN_SWITCH:
        if b.status[s, slot, i] == TOX:
            b.status_time[s, slot, i] = 0
    else:
        residual(b, i)
    faint_messages(b, i, True)
    if b.ended[i] != 0:
        return
    if b.queue_length[i] == 0:
        asked = False
        for side in range(2):
            if b.fainted[side, active(b, i, side), i] != 0:
                b.request[side, i] = SWITCH
                asked = True
        if asked:
            return
    elif b.queue[0, 0, i] == INSTASWITCH:
        return
    each_event(b, i)


@wp.func
def turn_loop(b: Battles, i: int):
    """``turnLoop``, up to the next request or the end of the battle"""
    if b.mid_turn[i] == 0:
        b.mid_turn[i] = 1
        put(b, i, b.queue_length[i], Action(RESIDUAL, 0, 1, 0, 0, 0))
        b.queue_length[i] = b.queue_length[i] + 1
        each_event(b, i)  # BeforeTurn
        each_event(b, i)  # and the Update after it
    while b.queue_length[i] > 0:
        run_action(b, i, shift_queue(b, i))
        if b.ended[i] != 0 or b.request[0, i] != WAIT or b.request[1, i] != WAIT:
            return
    b.turn[i] = b.turn[i] + 1
    b.mid_turn[i] = 0
    if b.turn[i] > MAX_TURNS:
        b.ended[i] = 1
        return
    b.request[0, i] = MOVE
    b.request[1, i] = MOVE


@wp.func
def has_pp(b: Battles, i: int, s: int, slot: int) -> bool:
    return b.pp[s, slot, 0, i] + b.pp[s, slot, 1, i] + b.pp[s, slot, 2, i] + b.pp[s, slot, 3, i] > 0


@wp.func
def legal(b: Battles, i: int, s: int, action: int) -> bool:
    """Whether a side may choose this action now. Without PP, action 0 is Struggle."""
    request = b.request[s, i]
    if request == WAIT:
        return False
    slot = active(b, i, s)
    if action < MOVES:
        if request != MOVE:
            return False
        return b.pp[s, slot, action, i] > 0 or (action == 0 and not has_pp(b, i, s, slot))
    position = action - MOVES
    return position > 0 and position < b.size[s, i] and b.hp[s, b.order[s, position, i], i] > 0


@wp.func
def start_battle(b: Battles, i: int):
    """``start``: full health, then both leads enter."""
    for s in range(2):
        for slot in range(TEAM):
            b.hp[s, slot, i] = b.max_hp[s, slot, i]
            b.status[s, slot, i] = 0
            b.status_time[s, slot, i] = 0
            b.fainted[s, slot, i] = 0
            b.order[s, slot, i] = slot
            for k in range(MOVES):
                b.pp[s, slot, k, i] = 0
                if b.moves[s, slot, k, i] >= 0:
                    b.pp[s, slot, k, i] = b.move[b.moves[s, slot, k, i], C.pp]
        b.left[s, i] = b.size[s, i]
        b.request[s, i] = WAIT
        clear_volatiles(b, i, s)
    b.queue_length[i] = 0
    b.turn[i] = 0
    b.mid_turn[i] = 1
    b.ended[i] = 0
    b.winner[i] = -1
    enter(b, i, 0)
    enter(b, i, 1)
    each_event(b, i)
    turn_loop(b, i)


@wp.func
def choose(b: Battles, i: int, first: int, second: int):
    """``commitChoices``: queue both sides' choices, sort them and play until the next request."""
    if b.ended[i] != 0:
        return
    update_speed(b, i)
    choices = wp.vec2i(first, second)
    b.queue_length[i] = 0
    for s in range(2):
        request = b.request[s, i]
        choice = choices[s]
        slot = active(b, i, s)
        b.request[s, i] = WAIT
        if request == WAIT:
            continue
        a = Action(SWITCH_OUT, 0, action_speed(b, i, s), s, slot, 0)
        if choice >= MOVES:
            a[5] = b.order[s, choice - MOVES, i]
            if request == SWITCH:
                a[0] = INSTASWITCH
        else:
            a[0] = USE_MOVE
            a[5] = MOVES
            if has_pp(b, i, s, slot):
                a[5] = choice
                a[1] = b.move[b.moves[s, slot, choice, i], C.priority]
        n = b.queue_length[i]
        put(b, i, n, a)
        b.queue_length[i] = n + 1
    if b.queue_length[i] == 2:
        a = queued(b, i, 0)
        c = queued(b, i, 1)
        order = compare(a, c)
        if order == 0:
            order = roll(b, i, 2)
        if order > 0:
            put(b, i, 0, c)
            put(b, i, 1, a)
    turn_loop(b, i)


@wp.kernel
def _start(b: Battles, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        start_battle(b, i)


@wp.kernel
def _step(b: Battles, actions: wp.array2d(dtype=int)):
    i = wp.tid()
    choose(b, i, actions[0, i], actions[1, i])


@wp.func
def random_legal(b: Battles, i: int, s: int, state: wp.uint32) -> int:
    count = int(0)
    for action in range(MOVES + TEAM):
        count += int(legal(b, i, s, action))
    if count == 0:
        return NO_ACTION
    pick = wp.randi(state, 0, count)
    for action in range(MOVES + TEAM):
        if legal(b, i, s, action):
            if pick == 0:
                return action
            pick -= 1
    return NO_ACTION


@wp.kernel
def _random_actions(b: Battles, key: int, actions: wp.array2d(dtype=int)):
    s, i = wp.tid()
    actions[s, i] = random_legal(b, i, s, wp.rand_init(key, 2 * i + s))


@wp.kernel
def _restart_ended(b: Battles, count: wp.array(dtype=int)):
    i = wp.tid()
    if b.ended[i] != 0:
        wp.atomic_add(count, 0, 1)
        start_battle(b, i)


class Engine:
    """A batch of battles. ``teams[lane][side]`` lists dicts of species, level, nature, ivs, evs and moves (Showdown ids)."""

    def __init__(self, teams: list, seeds: np.ndarray, gen: int = 4, device=None):
        self.tables, self.device, self.lanes = Tables(gen), wp.get_device(device), len(teams)
        t, b = self.tables, Battles()
        b.move, b.effect, b.immune, b.status_immune = (self._array(x) for x in (t.moves, t.effect, t.immune, t.status_immune))
        b.struggle, b.fire = t.struggle, t.type_id["Fire"]
        for name, value in self._team_arrays(teams).items():
            setattr(b, name, self._array(value))
        for name, shape in dict(hp=(2, TEAM), status=(2, TEAM), status_time=(2, TEAM), fainted=(2, TEAM), pp=(2, TEAM, MOVES), order=(2, TEAM), boosts=(2, 7),
                                confusion=(2,), flinch=(2,), speed=(2,), left=(2,), request=(2,), turn=(), mid_turn=(), ended=(), winner=(),
                                queue=(6, QUEUE), queue_length=()).items():
            setattr(b, name, wp.zeros((*shape, self.lanes), dtype=int, device=self.device))
        b.seed = wp.array(np.asarray(seeds, dtype=np.uint32), dtype=Seed, device=self.device)
        self.battles = b
        self.reset()

    def _array(self, value):
        return wp.array(np.ascontiguousarray(value), dtype=int, device=self.device)

    def _team_arrays(self, teams) -> dict[str, np.ndarray]:
        t, no_type, shape = self.tables, len(self.tables.type_id), (self.lanes, 2, TEAM)
        out = dict(size=np.zeros((self.lanes, 2), np.int32), level=np.ones(shape, np.int32), max_hp=np.zeros(shape, np.int32),
                   stats=np.ones((*shape, len(STATS)), np.int32), types=np.full((*shape, 2), no_type, np.int32), moves=np.full((*shape, MOVES), -1, np.int32))
        for lane, sides in enumerate(teams):
            for s, team in enumerate(sides):
                out["size"][lane, s] = len(team)
                for slot, mon in enumerate(team):
                    at = lane, s, slot
                    out["level"][at] = mon["level"]
                    out["max_hp"][at], out["stats"][at] = t.stats(mon)
                    for k, name in enumerate(t.species[mon["species"]]["types"]):
                        out["types"][at][k] = t.type_id[name]
                    for k, name in enumerate(mon["moves"]):
                        if name not in t.move_id:
                            raise ValueError(f"the Warp engine cannot run {name} yet: {t.unsupported.get(name, 'unknown move')}")
                        out["moves"][at][k] = t.move_id[name]
        return {name: np.moveaxis(value, 0, -1) for name, value in out.items()}

    def reset(self, mask=None):
        mask = np.ones(self.lanes, dtype=bool) if mask is None else mask
        wp.launch(_start, dim=self.lanes, inputs=[self.battles, wp.array(mask, dtype=bool, device=self.device)], device=self.device)

    def step(self, actions: wp.array):
        """Play ``actions[side, lane]`` until each battle asks for another choice or ends."""
        wp.launch(_step, dim=self.lanes, inputs=[self.battles, actions], device=self.device)
