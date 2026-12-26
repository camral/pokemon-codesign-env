"""The move in use, whether it hits, and how much damage it does: ``getDamage``, ``modifyDamage`` and ``hitStepAccuracy``.

Gen 4 has its own order of factors; the functions named ``modern`` are those of Gens 5 to 9.

``b.mv`` holds a copy of the move's row that the move can change while it is used, as Showdown's ActiveMove. ``u`` is the user's side, ``t`` the
target's.
"""

import warp as wp

from .effects import *  # noqa: F403
from .events import *  # noqa: F403
from .state import *  # noqa: F403
from .tables import EV, PREFIXES

COLUMNS, OWN_COLUMNS = len(COLUMN), COLUMN["hit"]


# The move in use


@wp.func
def load_move(b: Batch, i: int, row: int):
    """``getActiveMove``. A negative row is a move without data: -1 for hitting oneself, -2 for recharging."""
    for column in range(COLUMNS):
        b[0].mv[column, i] = 0
    if row >= 0:
        for column in range(OWN_COLUMNS):
            b[0].mv[column, i] = b[0].move[row, column]
    else:
        b[0].mv[C.row, i] = row
        b[0].mv[C.type, i] = b[0].no_type
    b[0].mv[C.caller, i] = -1


@wp.func
def set_active_move(b: Batch, i: int, u: int, t: int):
    b[0].moving[i] = 1
    b[0].user[i] = u
    b[0].aim[i] = t


@wp.func
def clear_active_move(b: Batch, i: int, failed: bool):
    """``clearActiveMove``"""
    if b[0].moving[i] != 0:
        if not failed:
            b[0].battle_last_move[i] = wp.where(b[0].mv[C.max_of, i] != 0, b[0].mv[C.max_of, i] - 1, b[0].mv[C.row, i])
            b[0].battle_last_powered[i] = b[0].mv[C.powered, i]
        b[0].moving[i] = 0
        b[0].user[i] = -1
        b[0].aim[i] = -1


@wp.func
def user_slot(b: Batch, i: int, u: int) -> int:
    if b[0].absent[i] != 0:
        return b[0].absent[i] - 1
    return active(b, i, u)


@wp.func
def missed(b: Batch, i: int, u: int, t: int):
    note(b, i, MISSED)
    who = ref(b, i, u)
    if b[0].absent[i] != 0:
        who = 16 * u + b[0].absent[i] - 1
    write(b, i, T.miss, who, 0, ref(b, i, t), 0, 0)


# Accuracy


@wp.func
def locked_on(b: Batch, i: int, u: int, t: int) -> bool:
    """Whether Lock-On makes the user's move hit"""
    if b[0].absent[i] == 0 and has(b, i, u, V.toxic):  # a Poison type's Toxic in Gens 6 and 7
        return True
    return b[0].absent[i] == 0 and u != t and has(b, i, u, V.lockon) and b[0].by[u, V.lockon - CB, i] == active(b, i, t)


@wp.func
def no_guard(b: Batch, i: int, u: int, t: int) -> bool:
    if hp(b, i, t) > 0 and has_ability(b, i, t, A.noguard):
        return True
    return b[0].absent[i] == 0 and hp(b, i, u) > 0 and has_ability(b, i, u, A.noguard)


@wp.func
def old_out_of_reach(b: Batch, i: int, u: int, t: int) -> bool:
    """The same for Gen 2, where Lock-On does not help every move"""
    row = mv(b, i, C.row)
    quakes = row == M.earthquake or row == M.magnitude or row == M.fissure
    if has(b, i, t, V.dig):
        if quakes:
            return False
    elif row == M.gust or row == M.twister or row == M.thunder or row == M.whirlwind:
        return False
    elif quakes:
        return True
    if row == M.attract or row == M.curse or row == M.foresight or row == M.meanlook or row == M.mimic or row == M.nightmare or (
            row == M.spiderweb or row == M.transform):
        return True
    return not locked_on(b, i, u, t)


@wp.func(inline=False)
def out_of_reach(b: Batch, i: int, u: int, t: int) -> bool:
    """The ``Invulnerability`` event"""
    if not semi_invulnerable(b, i, t):
        return False
    if b[0].gen < 3:
        return old_out_of_reach(b, i, u, t)
    if no_guard(b, i, u, t) or locked_on(b, i, u, t):
        return False
    row = mv(b, i, C.row)
    if b[0].absent[i] == 0 and has(b, i, u, V.skydrop) and u != t and b[0].by[u, V.skydrop - CB, i] == active(b, i, t):
        return False
    if has(b, i, t, V.fly) or has(b, i, t, V.bounce) or sky_dropped(b, i, t):
        return not (row == M.gust or row == M.twister or row == M.skyuppercut or row == M.thunder or row == M.hurricane
                    or row == M.smackdown or row == M.thousandarrows)
    if has(b, i, t, V.dig):
        return not (row == M.earthquake or row == M.magnitude)
    if has(b, i, t, V.dive):
        return not (row == M.surf or row == M.whirlpool)
    return True


@wp.func
def tenths(value: wp.float64, numerator: int) -> wp.float64:
    """``value * 0.9`` and the like in doubles: Warp would round the constant to a float"""
    return value * (wp.float64(numerator) / wp.float64(10.0))


@wp.func
def scaled_accuracy(accuracy: wp.float64, stage: int) -> wp.float64:
    three = wp.float64(3.0)
    if stage > 0:
        return accuracy * (wp.float64(3 + stage) / three)
    return accuracy / (wp.float64(3 - stage) / three)


@wp.func
def stage_accuracy(b: Batch, i: int, u: int, t: int) -> wp.float64:
    """The move's accuracy with both Pokemon's stages, in doubles because Showdown compares the draw with an unrounded number"""
    accuracy = wp.float64(mv(b, i, C.accuracy))
    stage = int(0)
    if b[0].absent[i] == 0:
        stage = wp.clamp(boost_event(b, i, u, ACCURACY, b[0].boosts[u, ACCURACY, i]), -6, 6)
    accuracy = scaled_accuracy(accuracy, stage)
    stage = wp.clamp(boost_event(b, i, t, EVASION, b[0].boosts[t, EVASION, i]), -6, 6)
    three = wp.float64(3.0)
    if stage > 0:
        accuracy = accuracy / (wp.float64(3 + stage) / three)
    elif stage < 0:
        accuracy = accuracy * (wp.float64(3 - stage) / three)
    return accuracy


@wp.func
def accuracy_factor(b: Batch, i: int, u: int, t: int, effect: int, holder: int) -> int:
    """The ``ModifyAccuracy`` handlers from Gen 5: the factor in 4096ths, 0 for none"""
    if effect == A.compoundeyes:
        return 5325
    if effect == A.hustle:
        return wp.where(mv(b, i, C.category) == 0, 3277, 0)
    if effect == A.sandveil:
        return wp.where(weather(b, i) == V.sandstorm, 3277, 0)
    if effect == A.snowcloak:
        return wp.where(weather(b, i) == V.hail or weather(b, i) == V.snowscape, 3277, 0)
    if effect == A.tangledfeet:
        return wp.where(has(b, i, t, V.confusion), 2048, 0)
    if effect == I.brightpowder or effect == I.laxincense:
        return 3686
    if effect == I.widelens:
        return 4505
    if effect == I.zoomlens:
        return wp.where(will_move(b, i, t) < 0, 4915, 0)
    if effect == V.gravity:
        return 6840
    if effect == A.victorystar:
        return wp.where(holder == u, 4506, 0)
    return 0


@wp.func
def special_type(b: Batch, i: int, kind: int) -> int:
    """Whether moves of a type are special before Gen 4: 0 physical, 1 special, 2 no type at all"""
    if kind == b[0].no_type:
        return 2
    if kind == b[0].fire or kind == b[0].water or kind == b[0].grass or kind == b[0].ice or kind == b[0].electric or kind == b[0].dark:
        return 1
    return wp.where(kind == b[0].psychic or kind == b[0].dragon, 1, 0)


@wp.func
def modify_accuracy(b: Batch, i: int, u: int, t: int, accuracy: wp.float64, sure: bool) -> wp.float64:
    """The ``ModifyAccuracy`` event. With ``sure`` the accuracy is ``true``, which no handler changes."""
    h = collect(b, i, EV.ModifyAccuracy, t, u)
    if b[0].absent[i] != 0 and b[0].gen < 5:
        slot = b[0].absent[i] - 1
        ability = b[0].base_ability[u, slot, i]
        item = b[0].item[u, slot, i]
        callback = EV.ModifyAccuracy * PREFIXES + SOURCE
        h = add_handler(b, i, h, callback, ability, 2, 0)
        if ability != A.klutz or b[0].item_table[item, IC.ignores_klutz] != 0:
            h = add_handler(b, i, h, callback, item, 2, 0)
    if h.n == 0:
        return accuracy
    h = sort(b, i, h)
    modifier = int(4096)
    value = wp.float64(accuracy)
    for k in range(h.n):
        effect = effect_of(h, k)
        holder = holder_of(h, k)
        if holder < 2:
            if skipped(b, i, effect, holder):
                continue
        if effect == V.micleberry:
            say(b, i, T.used, u, what=I.micleberry)
            remove(b, i, u, V.micleberry)
        if sure:
            continue
        if effect == A.wonderskin:
            if mv(b, i, C.category) == 2:
                value = wp.float64(50.0)
            continue
        if b[0].gen > 4:
            factor = accuracy_factor(b, i, u, t, effect, holder)
            if factor != 0:
                modifier = chain(modifier, factor)
            continue
        if effect == V.micleberry:
            value = tenths(value, 12)
        elif effect == A.compoundeyes:
            modifier = chain(modifier, 5324)
        elif effect == A.hustle:
            if b[0].gen == 3 and special_type(b, i, mv(b, i, C.type)) == 0:
                modifier = chain(modifier, 3277)
            elif b[0].gen > 3 and mv(b, i, C.category) == 0:
                modifier = chain(modifier, 3276)
        elif effect == A.sandveil:
            if weather(b, i) == V.sandstorm:
                modifier = chain(modifier, 3276)
        elif effect == A.snowcloak:
            if weather(b, i) == V.hail:
                modifier = chain(modifier, 3276)
        elif effect == A.tangledfeet:
            if has(b, i, t, V.confusion):
                modifier = chain(modifier, 2048)
        elif effect == I.laxincense and b[0].gen == 3:
            value = value * wp.float64(0.95)
        elif effect == I.brightpowder and b[0].gen < 3:
            value = value - wp.float64(20.0)
        elif effect == I.brightpowder or effect == I.laxincense:
            value = tenths(value, 9)
        elif effect == I.widelens:
            value = tenths(value, 11)
        elif effect == I.zoomlens:
            if will_move(b, i, t) < 0:
                value = tenths(value, 12)
        elif effect == V.gravity:
            modifier = chain(modifier, 6840)
    if value == wp.floor(value):  # Showdown applies the modifier only to whole numbers
        return wp.float64(modify(int(value), modifier))
    return value


@wp.func
def accuracy_event(b: Batch, i: int, u: int, t: int) -> int:
    """The ``Accuracy`` event: 0 if No Guard or Lock-On makes the move hit, else a factor in 4096ths"""
    h = collect(b, i, EV.Accuracy, t, u)
    if h.n == 0:
        return 4096
    h = sort(b, i, h)
    sure = int(0)
    factor = int(4096)
    for k in range(h.n):
        effect = effect_of(h, k)
        holder = holder_of(h, k)
        if skipped(b, i, effect, holder):
            continue
        if effect == A.noguard:
            sure += int(b[0].absent[i] == 0 or holder == t)
        elif effect == V.toxic or effect == V.glaiverush:
            sure += 1
        elif effect == V.telekinesis:
            sure += int(mv(b, i, C.ohko) == 0)
        elif effect == V.lockon:
            sure += int(locked_on(b, i, u, t))
        elif effect == V.minimize:
            sure += int(mv(b, i, C.minimize) != 0)
        elif effect == V.micleberry and mv(b, i, C.ohko) == 0:  # still there if the user fainted by using the move
            say(b, i, T.used, u, what=I.micleberry)
            remove(b, i, u, V.micleberry)
            factor = 4915
    return wp.where(sure > 0, 0, factor)


@wp.func(inline=False)
def hits_modern(b: Batch, i: int, u: int, t: int) -> bool:
    """``hitStepAccuracy`` from Gen 5, where the stages of both Pokemon count together. It also tells of a miss."""
    row = mv(b, i, C.row)
    sure = mv(b, i, C.accuracy) == 0
    accuracy = int(mv(b, i, C.accuracy))
    hidden = semi_invulnerable(b, i, t)
    if mv(b, i, C.ohko) != 0:
        if not hidden:
            icy = mv(b, i, C.ohko) == 2 and b[0].gen > 6
            lead = b[0].level[u, user_slot(b, i, u), i] - b[0].level[t, active(b, i, t), i]
            if lead < 0 or has(b, i, t, V.dynamax) or (icy and has_type(b, i, t, b[0].ice)):
                say(b, i, T.immune_ohko, t)
                return False
            accuracy = wp.where(icy and not has_type(b, i, u, b[0].ice), 20, 30) + lead
    else:
        accuracy = int(modify_accuracy(b, i, u, t, wp.float64(accuracy), sure))
        if not sure:
            stage = int(0)
            if b[0].absent[i] == 0:
                stage = wp.clamp(boost_event(b, i, u, ACCURACY, b[0].boosts[u, ACCURACY, i]), -6, 6)
            if mv(b, i, C.ignore_evasion) == 0:
                stage = wp.clamp(stage - boost_event(b, i, t, EVASION, b[0].boosts[t, EVASION, i]), -6, 6)
            if stage > 0:
                accuracy = accuracy * (3 + stage) // 3
            elif stage < 0:
                accuracy = accuracy * 3 // (3 - stage)
    if (row == M.toxic and b[0].gen > 7 and has_type(b, i, u, b[0].poison)) or (mv(b, i, C.personal) != 0 and mv(b, i, C.category) == 2
            and not hidden):
        return True
    factor = accuracy_event(b, i, u, t)
    if factor == 0 or sure:
        return True
    if roll(b, i, 100) < modify(accuracy, factor):
        return True
    missed(b, i, u, t)
    if mv(b, i, C.ohko) == 0 and b[0].absent[i] == 0:
        if has_item(b, i, u, I.blunderpolicy):
            if use_item(b, i, u):
                boost_one(b, i, u, SPE, 2, u, FX.move + mv(b, i, C.row))
    return False


@wp.func(inline=False)
def hits_again(b: Batch, i: int, u: int, t: int) -> bool:
    """The check before each further hit of Triple Kick and the like, in doubles as in Showdown"""
    sure = mv(b, i, C.accuracy) == 0
    accuracy = wp.float64(mv(b, i, C.accuracy))
    three = wp.float64(3.0)
    if not sure:
        stage = wp.clamp(boost_event(b, i, u, ACCURACY, b[0].boosts[u, ACCURACY, i]), -6, 6)
        if stage > 0:
            accuracy = accuracy * (wp.float64(3 + stage) / three)
        else:
            accuracy = accuracy / (wp.float64(3 - stage) / three)
        if mv(b, i, C.ignore_evasion) == 0:
            stage = wp.clamp(boost_event(b, i, t, EVASION, b[0].boosts[t, EVASION, i]), -6, 6)
            if stage > 0:
                accuracy = accuracy / (wp.float64(3 + stage) / three)
            elif stage < 0:
                accuracy = accuracy * (wp.float64(3 - stage) / three)
    accuracy = modify_accuracy(b, i, u, t, accuracy, sure)
    factor = accuracy_event(b, i, u, t)
    if factor == 0 or sure:
        return True
    if factor != 4096 and accuracy == wp.floor(accuracy):
        accuracy = wp.float64(modify(int(accuracy), factor))
    return wp.float64(roll(b, i, 100)) < accuracy


@wp.func
def old_share(stage: int) -> wp.float64:
    """What a stage of accuracy, or one of the target's evasion with its sign turned, multiplies the accuracy with in Gen 2"""
    k = wp.abs(stage)
    up = wp.where(k == 0, 100, wp.where(k == 1, 133, wp.where(k == 2, 166, wp.where(k == 3, 200, wp.where(k == 4, 233, wp.where(k == 5, 266, 300))))))
    down = wp.where(k == 1, 75, wp.where(k == 2, 60, wp.where(k == 3, 50, wp.where(k == 4, 43, wp.where(k == 5, 36, 33)))))
    return wp.float64(wp.where(stage >= 0, up, down)) / wp.float64(100.0)


@wp.func
def old_hits(b: Batch, i: int, u: int, t: int) -> bool:
    """The accuracy part of Gen 2's ``tryMoveHit``"""
    if mv(b, i, C.accuracy) == 0 or locked_on(b, i, u, t):
        return True
    odds = mv(b, i, C.accuracy) * 255 // 100
    if mv(b, i, C.ohko) != 0:
        odds = wp.min(odds + 2 * (b[0].level[u, user_slot(b, i, u), i] - b[0].level[t, active(b, i, t), i]), 255)
    exact = wp.float64(odds)
    if b[0].absent[i] == 0:
        exact = exact * old_share(wp.clamp(b[0].boosts[u, ACCURACY, i], -6, 6))
    if mv(b, i, C.ignore_evasion) == 0:
        exact = exact * old_share(-wp.clamp(b[0].boosts[t, EVASION, i], -6, 6))
    odds = wp.clamp(int(wp.floor(exact)), 1, 255)
    if has_item(b, i, t, I.brightpowder):
        odds = wp.max(odds - 20, 0)
    if odds == 255:
        return True
    return roll(b, i, 256) < odds


@wp.func(inline=False)
def hits(b: Batch, i: int, u: int, t: int) -> bool:
    """``hitStepAccuracy`` and the check that Triple Kick repeats"""
    if b[0].gen < 3 and mv(b, i, C.futuremove) == 0:
        return old_hits(b, i, u, t)
    sure = mv(b, i, C.accuracy) == 0
    accuracy = wp.float64(mv(b, i, C.accuracy))
    if mv(b, i, C.ohko) != 0:
        if not semi_invulnerable(b, i, t):
            lead = b[0].level[u, user_slot(b, i, u), i] - b[0].level[t, active(b, i, t), i]
            if lead < 0:
                return False
            accuracy = wp.float64(30 + lead)
        elif b[0].gen == 3:
            accuracy = stage_accuracy(b, i, u, t)
    else:
        if not sure:
            accuracy = stage_accuracy(b, i, u, t)
        accuracy = modify_accuracy(b, i, u, t, accuracy, sure)
    factor = accuracy_event(b, i, u, t)
    if factor == 0 or sure:
        return True
    if factor != 4096 and accuracy == wp.floor(accuracy):
        accuracy = wp.float64(modify(int(accuracy), factor))
    return wp.float64(roll(b, i, 100)) < accuracy


# Base power


@wp.func
def weight_of(b: Batch, i: int, s: int) -> int:
    """``getWeight``, in hectograms"""
    weight = b[0].weight[s, i] + 0
    if b[0].gen == 5 and has(b, i, s, V.autotomize):  # Autotomize outlasts Transform
        weight = wp.max(weight - 1000 * data(b, i, s, V.autotomize), 1)
    if has_ability(b, i, s, A.heavymetal) and not suppressed(b, i, s, A.heavymetal):
        weight *= 2
    elif has_ability(b, i, s, A.lightmetal) and not suppressed(b, i, s, A.lightmetal):
        weight = weight // 2
    if has_item(b, i, s, I.floatstone):
        weight = weight // 2
    return wp.max(weight, 1)


@wp.func
def weight_power(b: Batch, i: int, t: int) -> int:
    weight = weight_of(b, i, t)
    return 20 + 20 * (int(weight >= 100) + int(weight >= 250) + int(weight >= 500) + int(weight >= 1000) + int(weight >= 2000))


@wp.func
def flail_power(ratio: int) -> int:
    if ratio < 2:
        return 200
    if ratio < 6:
        return 150
    if ratio < 13:
        return 100
    if ratio < 22:
        return 80
    if ratio < 43:
        return 40
    return 20


@wp.func
def flail_modern(ratio: int) -> int:
    if ratio < 2:
        return 200
    if ratio < 5:
        return 150
    if ratio < 10:
        return 100
    if ratio < 17:
        return 80
    if ratio < 33:
        return 40
    return 20


@wp.func
def rolling_power(b: Batch, i: int, u: int, volatile: int, power: int) -> int:
    """Rollout and Ice Ball double with every hit in a row."""
    value = power
    c = volatile - CB
    if b[0].on[u, c, i] != 0:
        if b[0].data[u, c, i] == 0:
            b[0].extra[u, c, i] = 0
        value = power << (b[0].data[u, c, i] - b[0].extra[u, c, i])  # hits on a Disguise do not count
        if status(b, i, u) != SLP:
            b[0].data[u, c, i] = b[0].data[u, c, i] + 1
            if b[0].data[u, c, i] < 5:
                b[0].turns[u, c, i] = 2
    if has(b, i, u, V.defensecurl):
        value *= 2
    return value


@wp.func
def trump_power(b: Batch, i: int, u: int) -> int:
    row = mv(b, i, C.row)
    if mv(b, i, C.caller) != -1:
        row = mv(b, i, C.caller)
    if row < 0:
        return 40
    k = find_move(b, i, u, row)
    if k < 0:
        return 40
    left = b[0].slot_pp[u, k, i]
    if left == 0:
        return 200
    if left == 1:
        return 80
    if left == 2:
        return 60
    if left == 3:
        return 50
    return 40


@wp.func
def positive_stages(b: Batch, i: int, s: int) -> int:
    ups = int(0)
    for stat in range(7):
        ups += wp.max(b[0].boosts[s, stat, i], 0)
    return ups


@wp.func(inline=False)
def newer_power(b: Batch, i: int, u: int, t: int, row: int, power: int) -> int:
    """``move_power`` for moves that came after Gen 4"""
    if row == M.acrobatics:
        return wp.where(held(b, i, u) == 0, 2 * power, power)
    if row == M.pikapapow or row == M.veeveevolley:
        return wp.max(b[0].happiness[u, active(b, i, u), i] * 10 // 25, 1)
    if row == M.terablast:
        return wp.where(is_stellar(b, i, u), 100, power)
    if row == M.boltbeak or row == M.fishiousrend:
        return wp.where(b[0].newly_switched[t, i] != 0 or will_move(b, i, t) >= 0, 2 * power, power)
    if row == M.dragonenergy:
        return wp.max(power * hp(b, i, u) // max_hp(b, i, u), 1)
    if row == M.electroball:
        own = speed_stat(b, i, u)
        theirs = speed_stat(b, i, t)
        ratio = own // wp.max(theirs, 1)
        if theirs == 0 and b[0].gen > 5:
            ratio = 0
        if ratio >= 4:
            return 150
        if ratio == 3:
            return 120
        if ratio == 2:
            return 80
        return wp.where(ratio == 1, 60, 40)
    if row == M.risingvoltage:
        if b[0].terrain[i] == V.electricterrain and grounded(b, i, t, False):
            hint(b, i, HINT.doubled, FX.move + row)
            return 2 * power
        return power
    if row == M.hardpress:
        return wp.max((100 * (100 * (hp(b, i, t) * 4096 // max_hp(b, i, t))) + 2047) // 4096 // 100, 1)
    if row == M.heatcrash or row == M.heavyslam:
        theirs = weight_of(b, i, t)
        ratio = weight_of(b, i, u) // theirs
        return 40 + 20 * wp.clamp(ratio - 1, 0, 4)
    if row == M.hex or row == M.infernalparade:
        return wp.where(status(b, i, t) != 0 or has_ability(b, i, t, A.comatose), 2 * power, power)
    if row == M.lastrespects:
        return 50 + 50 * b[0].total_fainted[u, i]
    if row == M.ragefist:
        return wp.min(350, 50 + 50 * b[0].times_attacked[u, active(b, i, u), i])
    if row == M.storedpower or row == M.powertrip:
        return power + 20 * positive_stages(b, i, u)
    if row == M.stompingtantrum or row == M.temperflare:
        return wp.where(b[0].last_result[u, i] == FALSE, 2 * power, power)
    if row == M.tripleaxel:
        return 20 * mv(b, i, C.hit)
    if row == M.echoedvoice:
        return wp.where(has(b, i, 0, V.echoedvoice), power * data(b, i, 0, V.echoedvoice), power)
    if row == M.round:
        return wp.where(mv(b, i, C.caller) == M.round, 2 * power, power)
    if row == M.firepledge or row == M.grasspledge or row == M.waterpledge:
        return wp.where(b[0].gen == 5, 50, power)
    if row == M.watershuriken and b[0].forme[u, i] == S.greninjaash and has_ability(b, i, u, A.battlebond):
        return wp.where(b[0].transformed[u, i] == 0, power + 5, power)
    return power


@wp.func
def move_power(b: Batch, i: int, u: int, t: int) -> int:
    """``basePowerCallback``, or the move's own power"""
    row = mv(b, i, C.row)
    power = mv(b, i, C.power)
    if mv(b, i, C.newer) != 0:
        return newer_power(b, i, u, t, row, power)
    if row == M.beatup and b[0].gen > 4:
        return 5 + beat_up_attack(b, i, u) // 10
    if (row == M.crushgrip or row == M.wringout) and b[0].gen > 4:
        return wp.max((120 * (100 * (hp(b, i, t) * 4096 // max_hp(b, i, t))) + 2047) // 4096 // 100, 1)
    if (row == M.flail or row == M.reversal) and b[0].gen != 4:
        return flail_modern(wp.max(hp(b, i, u) * 48 // max_hp(b, i, u), 1))
    if row == M.beatup:
        return wp.where(mv(b, i, C.allies) == 0, NULL, 10)
    if row == M.crushgrip or row == M.wringout:
        return hp(b, i, t) * 120 // max_hp(b, i, t) + 1
    if row == M.flail or row == M.reversal:
        return flail_power(wp.max(hp(b, i, u) * 64 // max_hp(b, i, u), 1))
    if row == M.furycutter:
        if not has(b, i, u, V.furycutter) or (mv(b, i, C.hit) == 1 and b[0].gen > 3):
            add_volatile(b, i, u, V.furycutter, u, FX.move + M.furycutter)
        return wp.clamp(power * data(b, i, u, V.furycutter), 1, 160)
    if row == M.payback and b[0].gen > 4:
        return wp.where(will_move(b, i, t) >= 0 or b[0].newly_switched[t, i] != 0, power, 2 * power)
    if row == M.payback:
        return wp.where(will_move(b, i, t) >= 0, 50, 100)
    if row == M.pursuit:
        return wp.where(b[0].called_back[t, i] != 0 or b[0].switch_flag[t, i] != 0, 2 * power, power)
    if row == M.assurance:
        return wp.where(b[0].hurt_this_turn[t, i] != 0, 2 * power, power)
    if row == M.gyroball:
        theirs = speed_stat(b, i, t)
        own = speed_stat(b, i, u)
        if own == 0 and b[0].gen > 5:
            return 1
        return wp.min(25 * theirs // wp.max(own, 1) + 1, 150)
    if row == M.smellingsalts:
        return wp.where(status(b, i, t) == PAR, 2 * power, power)
    if row == M.wakeupslap:
        return wp.where(status(b, i, t) == SLP or has_ability(b, i, t, A.comatose), 2 * power, power)
    if (row == M.frustration or row == M.return_) and b[0].gen < 3:
        fond = b[0].happiness[u, active(b, i, u), i] + 0
        amount = wp.where(row == M.return_, fond, 255 - fond) * 10 // 25
        return wp.where(amount == 0, NULL, amount)
    if row == M.frustration:
        return wp.max((255 - b[0].happiness[u, active(b, i, u), i]) * 10 // 25, 1)
    if row == M.return_:
        return wp.max(b[0].happiness[u, active(b, i, u), i] * 10 // 25, 1)
    if (row == M.grassknot or row == M.lowkick) and b[0].gen > 2:
        return weight_power(b, i, t)
    if row == M.iceball:
        return rolling_power(b, i, u, V.iceball, power)
    if row == M.rollout:
        return rolling_power(b, i, u, V.rollout, power)
    if row == M.punishment:
        return wp.min(60 + 20 * positive_stages(b, i, t), 200)
    if row == M.trumpcard:
        return trump_power(b, i, u)
    if row == M.revenge or row == M.avalanche:
        return wp.where(b[0].damaged_this_turn[u, active(b, i, t), i] == 2, 2 * power, power)
    if row == M.eruption or row == M.waterspout:
        return wp.max(power * hp(b, i, u) // max_hp(b, i, u), 1)
    if row == M.spitup:
        if not has(b, i, u, V.stockpile):
            return FALSE
        return 100 * data(b, i, u, V.stockpile)
    if row == M.triplekick:
        return 10 * mv(b, i, C.hit)
    if row == M.hiddenpower:
        if b[0].gen > 5:
            return power
        return wp.where(b[0].hidden_power_now[u, i] == 0, 70, b[0].hidden_power_now[u, i])
    return power


@wp.func
def last_damager(b: Batch, i: int, s: int) -> int:
    """``getLastDamagedBy``: the slot of the opponent that last did damage, or -1"""
    slot = int(-1)
    latest = int(0)
    for k in range(TEAM):
        if b[0].damage_time[s, k, i] > latest:
            latest = b[0].damage_time[s, k, i]
            slot = k
    return slot


@wp.func
def old_counter(b: Batch, i: int, u: int, t: int, special: bool) -> int:
    """Counter and Mirror Coat of Gen 2: twice the damage of the last attack, if it came this turn from the foe's last move"""
    slot = active(b, i, t)
    latest = int(0)
    for k in range(TEAM):
        latest = wp.max(latest, b[0].attack_time[u, k, i])
    if latest == 0 or b[0].attack_time[u, slot, i] != latest or b[0].attack_now[u, slot, i] == 0:
        return FALSE
    row = b[0].attack_move[u, slot, i] + 0
    if b[0].last_move[t, i] < 0 or b[0].last_move[t, i] != row:
        return FALSE
    if b[0].move[row, C.category] != wp.where(special, 1, 0):  # Hidden Power counts as physical
        return FALSE
    if b[0].damage_time[u, slot, i] != latest:
        return 0
    return 2 * b[0].damage_taken[u, slot, i]


@wp.func
def callback_damage(b: Batch, i: int, u: int, t: int) -> int:
    """``damageCallback``, UNDEF without one. ``cents`` takes the hundredths that only a Substitute notices."""
    row = mv(b, i, C.row)
    if row == M.endeavor:
        gap = plain_hp(b, i, t, hp(b, i, t)) - hp(b, i, u)
        return wp.where(gap < 0, 1, gap)
    if row == M.superfang:
        return wp.max(plain_hp(b, i, t, hp(b, i, t)) // 2, 1)
    if (row == M.counter or row == M.mirrorcoat) and b[0].gen < 3:
        return old_counter(b, i, u, t, row == M.mirrorcoat)
    if row == M.psywave and b[0].gen < 3:
        level = b[0].level[u, active(b, i, u), i] + 0
        return 1 + roll(b, i, level + level // 2 - 1)
    if row == M.counter or row == M.mirrorcoat:
        volatile = wp.where(row == M.counter, V.counter, V.mirrorcoat)
        if not has(b, i, u, volatile):
            return 0
        return wp.max(data(b, i, u, volatile), 1)
    if row == M.finalgambit:
        left = hp(b, i, u)
        faint(b, i, u, -1, 0)
        return left
    if row == M.guardianofalola:
        most = plain_hp(b, i, t, hp(b, i, t)) * 3 // 4
        if has(b, i, t, V.protect) or has(b, i, t, V.banefulbunker) or has(b, i, t, V.kingsshield) or has(b, i, t, V.spikyshield) or has(b, i, t,
                V.matblock):
            say(b, i, T.zbroken, t)
            return wp.max((most + 1) // 4, 1)
        return wp.max(most, 1)
    if row == M.naturesmadness or row == M.ruination:
        return wp.max(plain_hp(b, i, t, hp(b, i, t)) // 2, 1)
    if row == M.metalburst or row == M.comeuppance:
        slot = last_damager(b, i, u)
        if slot < 0:
            return 0
        taken = b[0].damage_taken[u, slot, i]
        if taken == 0:
            return 1
        set_mv(b, i, C.cents, 50 * (taken % 2))
        return taken * 3 // 2
    if row == M.psywave:
        amount = (50 + roll(b, i, 101)) * b[0].level[u, active(b, i, u), i]
        set_mv(b, i, C.cents, amount % 100)
        return amount // 100
    return UNDEF


# Damage


@wp.func
def crit(b: Batch, i: int, u: int, t: int) -> bool:
    """The ``ModifyCritRatio`` event, the draw and the ``CriticalHit`` event"""
    ratio = mv(b, i, C.crit_ratio) + 0
    here = b[0].absent[i] == 0
    if here and has(b, i, u, V.focusenergy):
        ratio += 2
    if here:  # handlers of the same rank: Showdown shuffles them
        equals = int(has(b, i, u, V.focusenergy)) + int(has(b, i, u, V.laserfocus)) + int(has(b, i, u, V.gmaxchistrike))
        for k in range(equals - 1):
            roll(b, i, equals - k)
    if here and has(b, i, u, V.gmaxchistrike):
        ratio += data(b, i, u, V.gmaxchistrike)
    if here and has(b, i, u, V.laserfocus):
        ratio = 5
    if here and has_ability(b, i, u, A.superluck):
        ratio += 1
    elif here and has_ability(b, i, u, A.merciless) and (status(b, i, t) == PSN or status(b, i, t) == TOX):
        ratio = 5
    item = held(b, i, u)
    if here and not ignores_item(b, i, u):
        number = b[0].species_table[b[0].forme[u, i], 0]
        if b[0].gen > 4:
            number = base_number(b, i, u)
        if item == I.scopelens or item == I.razorclaw:
            ratio += 1
        elif (item == I.luckypunch and number == 113) or ((item == I.stick or item == I.leek) and number == 83) or (item == I.leek and number == 865):
            ratio += 2
    if mv(b, i, C.will_crit) < 0:
        return False
    if mv(b, i, C.will_crit) == 0:
        odds = wp.where(b[0].gen < 7, 16, 24)
        if ratio == 2:
            odds = 8
        elif ratio == 3:
            odds = wp.where(b[0].gen < 6, 4, 2)
        elif ratio == 4:
            odds = wp.where(b[0].gen < 6, 3, 1)
        elif ratio >= 5:
            odds = wp.where(b[0].gen < 6, 2, 1)
        if roll(b, i, odds) != 0:
            return False
    if has(b, i, t, V.luckychant):
        return False
    ability = b[0].ability[t, i]
    if ability == A.battlearmor or ability == A.shellarmor:
        return skipped(b, i, ability, t)
    if ability == A.disguise or ability == A.iceface:
        return not spares_face(b, i, t)
    return True


@wp.func
def old_crit(b: Batch, i: int, u: int) -> bool:
    """Whether a move of Gen 2 lands a critical hit"""
    if mv(b, i, C.will_crit) != 0:
        return mv(b, i, C.will_crit) > 0
    ratio = mv(b, i, C.crit_ratio) + int(has(b, i, u, V.focusenergy)) + int(has_item(b, i, u, I.scopelens))
    if (has_item(b, i, u, I.luckypunch) and b[0].forme[u, i] == S.chansey) or (has_item(b, i, u, I.stick) and b[0].forme[u, i] == S.farfetchd):
        ratio = 3
    if ratio <= 0:
        return False
    odds = wp.where(ratio == 1, 17, wp.where(ratio == 2, 32, wp.where(ratio == 3, 64, wp.where(ratio == 4, 85, 128))))
    return roll(b, i, 256) < odds


@wp.func
def glitched(b: Batch, i: int, s: int) -> int:
    """The number of a Pokemon's last type, which Gen 2's Present takes for a stat"""
    kind = type_of(b, i, s, 1)
    if kind == b[0].no_type:
        kind = type_of(b, i, s, 0)
    if kind == b[0].flying:
        return 2
    if kind == b[0].poison:
        return 3
    if kind == b[0].ground:
        return 4
    if kind == b[0].rock:
        return 5
    if kind == b[0].bug:
        return 7
    if kind == b[0].ghost:
        return 8
    if kind == b[0].steel:
        return 9
    if kind == b[0].fire:
        return 20
    if kind == b[0].water:
        return 21
    if kind == b[0].grass:
        return 22
    if kind == b[0].electric:
        return 23
    if kind == b[0].psychic:
        return 24
    if kind == b[0].ice:
        return 25
    if kind == b[0].dragon:
        return 26
    if kind == b[0].dark:
        return 27
    return 1


@wp.func
def hint_once(b: Batch, i: int, bit: int, number: int):
    if (b[0].hinted[i] & bit) == 0:
        b[0].hinted[i] = b[0].hinted[i] | bit
        hint(b, i, number, 0)


@wp.func(inline=False)
def old_formula(b: Batch, i: int, u: int, t: int, power: int, confused: bool, critical: bool) -> int:
    """The end of Gen 2's ``getDamage``. A ``confused`` Pokemon hits itself with a move that has no type."""
    ATK; DEF; SPA; SPD  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = wp.where(confused, -1, mv(b, i, C.row))
    kind = wp.where(confused, b[0].no_type, mv(b, i, C.type))
    physical = confused or mv(b, i, C.category) == 0
    level = b[0].level[u, active(b, i, u), i] + 0
    member = -1
    if row == M.beatup:
        member = beat_up_member(b, i, u)
        write(b, i, T.beat_up, ref(b, i, u), 0, 16 * u + member, 0, 0)
        level = b[0].level[u, member, i] + 0
    quiet = mv(b, i, C.crashing) != 0
    if critical and not quiet:
        say(b, i, T.crit, t)
    attack_stat = wp.where(physical, ATK, SPA)
    defense_stat = wp.where(physical, DEF, SPD)
    plain = critical and b[0].boosts[u, attack_stat, i] <= b[0].boosts[t, defense_stat, i]
    attack = old_stat(b, i, u, attack_stat, plain, plain, False)
    defense = old_stat(b, i, t, defense_stat, plain, False, False)
    if member >= 0:
        shape = wp.where(member == active(b, i, u), b[0].forme[u, i], b[0].start_species[u, member, i])  # Transform counts
        attack = b[0].species_table[shape, 4] + 0
        defense = b[0].species_table[b[0].forme[t, i], 5] + 0
    if row == M.present:
        attack = 10
        defense = glitched(b, i, u)
        level = glitched(b, i, t)
        hint_once(b, i, 2, HINT.present)
    if attack >= 256 or defense >= 256:
        if attack >= 1024 or defense >= 1024:
            hint(b, i, HINT.rollover, 0)
        attack = wp.max(attack // 4, 1)  # which stay whole: the formats behind the environments do not cut numbers to 8 bits
        defense = wp.max(defense // 4, 1)
    if mv(b, i, C.selfdestruct) != 0 and physical:
        defense = wp.max(defense // 2, 1)
    value = (level * 2 // 5 + 2) * power * attack // defense // 50
    if critical:
        value *= 2
    whole = True
    if not confused and held(b, i, u) != 0:
        item = held(b, i, u)
        if b[0].item_table[item, IC.boosts_type] == kind and kind != b[0].no_type and b[0].hook[EV.ModifyDamage * PREFIXES + ON, item] != 0:
            exact = tenths(wp.float64(value), 11)
            value = int(wp.floor(exact))
            whole = exact == wp.floor(exact)
    if not confused and whole and mv(b, i, C.minimize) != 0 and has(b, i, t, V.minimize):
        value *= 2
    value = wp.clamp(value, 1, 997) + 2
    sky = weather(b, i)
    if (kind == b[0].water and sky == V.raindance) or (kind == b[0].fire and sky == V.sunnyday):
        value = value * 3 // 2
    elif ((kind == b[0].fire or row == M.solarbeam) and sky == V.raindance) or (kind == b[0].water and sky == V.sunnyday):
        value = value // 2
    if kind != b[0].no_type and has_type(b, i, u, kind):
        value += value // 2
    strong = effectiveness(b, i, t, kind)
    if strong != 0 and not quiet:
        say(b, i, wp.where(strong > 0, T.supereffective, T.resisted), t)
    if strong > 0:
        value = value * wp.where(strong > 1, 4, 2)
    elif strong < 0:
        value = value // wp.where(strong < -1, 4, 2)
    if value > 1 and not confused and mv(b, i, C.steady) == 0:
        value = value * (217 + roll(b, i, 39)) // 255
    return wp.max(value, 1)


@wp.func
def second_phase(b: Batch, i: int, u: int, t: int, value: int) -> int:
    """The ``ModifyDamagePhase2`` event: Life Orb, Metronome and Me First multiply in doubles, floored at the end."""
    h = collect(b, i, EV.ModifyDamagePhase2, u, t)
    if h.n == 0:
        return value
    if h.n > 1:
        h = sort(b, i, h)
    total = wp.float64(value)
    for k in range(h.n):
        effect = effect_of(h, k)
        if skipped(b, i, effect, holder_of(h, k)):
            continue
        if effect == I.lifeorb:
            if mv(b, i, C.futuremove) == 0:
                total = tenths(total, 13)
        elif effect == V.mefirst:
            total = tenths(total, 15)
        elif effect == V.metronome:
            total = total * (wp.float64(1.0) + wp.float64(data(b, i, u, V.metronome)) / wp.float64(10.0))
    return int(wp.floor(total))


@wp.func
def final_phase(b: Batch, i: int, u: int, t: int, value: int) -> int:
    """The ``ModifyDamage`` event"""
    h = collect(b, i, EV.ModifyDamage, u, t)
    if h.n == 0:
        return value
    if h.n > 1:
        h = sort(b, i, h)
    modifier = int(4096)
    row = mv(b, i, C.row)
    strong = mv(b, i, C.type_mod)
    for k in range(h.n):
        effect = effect_of(h, k)
        s = holder_of(h, k)
        if skipped(b, i, effect, s):
            continue
        factor = int(0)
        if effect == A.filter or effect == A.solidrock or effect == A.prismarmor:
            factor = wp.where(strong > 0, 3072, 0)
        elif effect == A.neuroforce:
            factor = wp.where(strong > 0, 5120, 0)
        elif effect == A.multiscale or effect == A.shadowshield:
            factor = wp.where(hp(b, i, t) >= max_hp(b, i, t), 2048, 0)
        elif effect == A.icescales:
            factor = wp.where(mv(b, i, C.category) == 1, 2048, 0)
        elif effect == A.punkrock:
            factor = wp.where(mv(b, i, C.sound) != 0, 2048, 0)
        elif effect == A.fluffy:
            factor = wp.where(mv(b, i, C.type) == b[0].fire, 8192, 4096) // wp.where(mv(b, i, C.contact) != 0, 2, 1)
        elif effect == A.ripen:  # it ate a Berry against this very hit
            factor = wp.where(b[0].ability_data[s, i] != 0, 2048, 0)
            b[0].ability_data[s, i] = 0
        elif effect == A.sniper:
            factor = wp.where(mv(b, i, C.crit) != 0, 6144, 0)
        elif effect == A.tintedlens:
            factor = wp.where(strong < 0, 8192, 0)
        elif effect == I.expertbelt:
            factor = wp.where(strong > 0, 4915, 0)
        elif effect == V.dig:
            factor = wp.where(row == M.earthquake or row == M.magnitude, 8192, 0)
        elif effect == V.dive:
            factor = wp.where(row == M.surf or row == M.whirlpool, 8192, 0)
        elif effect == V.dynamax:
            factor = wp.where(row == M.behemothbash or row == M.behemothblade or row == M.dynamaxcannon, 8192, 0)
        elif effect == V.minimize:
            factor = wp.where(mv(b, i, C.minimize) != 0, 8192, 0)
        elif effect == I.lifeorb:
            factor = 5324
        elif effect == V.metronome:
            factor = 4096 + 819 * wp.min(data(b, i, s, V.metronome), 5) + int(data(b, i, s, V.metronome) > 4)
        elif effect == V.glaiverush:
            factor = 8192
        elif effect == V.auroraveil:
            screen = wp.where(mv(b, i, C.category) == 0, V.reflect, V.lightscreen)
            factor = wp.where(t == s and u != t and not has(b, i, s, screen) and mv(b, i, C.crit) == 0 and mv(b, i, C.infiltrates) == 0, 2048, 0)
        elif effect == V.reflect or effect == V.lightscreen:
            shields = wp.where(effect == V.reflect, 0, 1)
            factor = wp.where(t == s and u != t and mv(b, i, C.category) == shields and mv(b, i, C.crit) == 0
                              and mv(b, i, C.infiltrates) == 0, 2048, 0)
        elif effect == V.fly or (effect == V.bounce and b[0].gen > 4):
            factor = wp.where(row == M.gust or row == M.twister, 8192, 0)
        elif effect < CB:  # a Berry that weakens one type
            if b[0].gen < 5 and effect == I.chopleberry and mv(b, i, C.crashing) != 0:
                continue
            kind = b[0].item_table[effect, IC.resists]
            reached = not has(b, i, t, V.substitute) or mv(b, i, C.bypasssub) != 0 or (mv(b, i, C.infiltrates) != 0 and b[0].gen > 5)
            if kind == mv(b, i, C.type) and kind != b[0].no_type and (strong > 0 or effect == I.chilanberry) and reached:
                if eat_item(b, i, t, u):
                    say(b, i, T.weakened, t, what=effect)
                    factor = 2048
        if factor != 0:
            modifier = chain(modifier, factor)
    return modify(value, modifier)


@wp.func
def halved(value: int, times: int) -> int:
    """Damage doubled ``times`` times, or halved and floored if negative"""
    if times >= 0:
        return value << times
    return value >> (-times)


@wp.func
def formula(b: Batch, i: int, u: int, t: int, power: int) -> int:
    """The end of ``getDamage`` and Gen 4's ``modifyDamage``"""
    row = mv(b, i, C.row)
    physical = mv(b, i, C.category) == 0
    kind = mv(b, i, C.type)
    critical = mv(b, i, C.crit) != 0
    attack_stat = wp.where(physical, ATK, SPA)
    defense_stat = wp.where(physical, DEF, SPD)
    up = b[0].boosts[u, attack_stat, i] + 0
    down = b[0].boosts[t, defense_stat, i] + 0
    if critical:
        up = wp.max(up, 0)
        down = wp.min(down, 0)
    attack = staged(b[0].stat[u, attack_stat, i], boost_event(b, i, u, attack_stat, up))
    # Showdown asks for the user's boosts first, then for the target's
    defense = staged(b[0].stat[t, defense_stat, i], boost_event(b, i, t, defense_stat, down))
    attack = power_event(b, i, wp.where(physical, EV.ModifyAtk, EV.ModifySpA), u, t, attack)
    defense = power_event(b, i, wp.where(physical, EV.ModifyDef, EV.ModifySpD), t, u, defense)
    if physical and (row == M.explosion or row == M.selfdestruct):
        defense = wp.max(defense // 2, 1)
    level = b[0].level[u, active(b, i, u), i]
    value = int(wp.int64(2 * level // 5 + 2) * wp.int64(power) * wp.int64(attack) // wp.int64(wp.max(defense, 1)) // wp.int64(50))
    if status(b, i, u) == BRN and value != 0 and physical and not has_ability(b, i, u, A.guts):
        value = modify(value, 2048)
    value = power_event(b, i, EV.ModifyDamagePhase1, u, t, value)
    value = power_event(b, i, EV.WeatherModifyDamage, u, t, value)
    if b[0].gen == 3 and physical:
        value = wp.max(value, 1)
    value += 2
    if critical:
        value *= 2
    value = second_phase(b, i, u, t, value)
    if b[0].gen > 3:
        value = value * (100 - roll(b, i, 16)) // 100
    if kind != b[0].no_type:
        stab = 4096
        if has_type(b, i, u, kind):
            stab = wp.where(has_ability(b, i, u, A.adaptability), 8192, 6144)
        value = modify(value, stab)
    strong = effectiveness(b, i, t, kind)
    set_mv(b, i, C.type_mod, strong)
    if mv(b, i, C.crashing) == 0:
        if strong != 0:
            say(b, i, wp.where(strong > 0, T.supereffective, T.resisted), t)
        if critical:
            say(b, i, T.crit, t)
    value = final_phase(b, i, u, t, halved(value, strong))
    if b[0].gen == 3:
        value = value * (100 - roll(b, i, 16)) // 100
    return wp.max(value, 1)


@wp.func
def tera_stab(b: Batch, i: int, u: int, slot: int, kind: int) -> int:
    """The bonus for a move of a type that a Terastallized user has now or had before, in 4096ths"""
    tera = tera_at(b, i, u, slot) - 1
    species = b[0].species[u, slot, i] + 0
    own = b[0].species_table[species, 1] == kind or b[0].species_table[species, 2] == kind
    if b[0].absent[i] == 0:
        species = b[0].forme[u, i] + 0
        own = own_type(b, i, u, 0) == kind or own_type(b, i, u, 1) == kind or own_type(b, i, u, 2) == kind
    if tera == b[0].stellar:
        if ((b[0].stellar_used[u, i] >> kind) & 1) != 0 and mv(b, i, C.stellar) == 0:
            return wp.where(own, 6144, 4096)
        set_mv(b, i, C.stellar, 1)
        if species != S.terapagosstellar:
            b[0].stellar_used[u, i] = b[0].stellar_used[u, i] | (1 << kind)
        return wp.where(own, 8192, 4915)
    if tera == kind:
        if b[0].absent[i] == 0 and has_ability(b, i, u, A.adaptability):
            return wp.where(own, 9216, 8192)
        return wp.where(own, 8192, 6144)
    return wp.where(own, 6144, 4096)


@wp.func
def tera_power(b: Batch, i: int, u: int, power: int) -> int:
    """Weak moves of a Terastallized user's type have at least 60 power."""
    tera = tera_at(b, i, u, user_slot(b, i, u))
    if tera == 0 or power >= 60:
        return power
    row = mv(b, i, C.row)
    kind = mv(b, i, C.type)
    fits = tera - 1 == kind
    if tera - 1 == b[0].stellar:
        fits = kind == b[0].no_type or ((b[0].stellar_used[u, i] >> kind) & 1) == 0
    if not fits or b[0].move[row, C.priority] > 0 or b[0].move[row, C.max_hits] > 1:
        return power
    if mv(b, i, C.callback) != 0 and (mv(b, i, C.power) == 0 or mv(b, i, C.power) == 150):
        return power
    return 60


@wp.func
def formula_modern(b: Batch, i: int, u: int, t: int, power: int) -> int:
    """The end of ``getDamage`` and ``modifyDamage`` from Gen 5"""
    physical = mv(b, i, C.category) == 0
    kind = mv(b, i, C.type)
    critical = mv(b, i, C.crit) != 0
    attack_stat = wp.where(physical, ATK, SPA)
    defense_stat = wp.where(physical, DEF, SPD)
    if mv(b, i, C.attack_stat) != 0:
        attack_stat = mv(b, i, C.attack_stat) - 1
    if mv(b, i, C.defense_stat) != 0:
        defense_stat = mv(b, i, C.defense_stat) - 1
    attacker = wp.where(mv(b, i, C.foe_attacks) != 0, t, u)
    up = b[0].boosts[attacker, attack_stat, i] + 0
    down = b[0].boosts[t, defense_stat, i] + 0
    if critical:
        up = wp.max(up, 0)
        down = wp.min(down, 0)
    if mv(b, i, C.ignore_defense) != 0:
        down = 0
    slot = user_slot(b, i, u)
    here = b[0].absent[i] == 0
    strength = room_stat(b, i, attacker, attack_stat)
    if not here:
        up = 0
        strength = spread_stat(b, i, u, slot, b[0].species[u, slot, i], attack_stat)
    if here:
        up = boost_event(b, i, u, attack_stat, up)
    attack = staged(strength, up)
    defense = staged(room_stat(b, i, t, defense_stat), boost_event(b, i, t, defense_stat, down))
    attack = power_event(b, i, wp.where(physical, EV.ModifyAtk, EV.ModifySpA), u, t, attack)
    defense = power_event(b, i, wp.where(defense_stat == DEF, EV.ModifyDef, EV.ModifySpD), t, u, defense)
    level = b[0].level[u, slot, i]
    value = int(wp.int64(2 * level // 5 + 2) * wp.int64(power) * wp.int64(attack) // wp.int64(wp.max(defense, 1)) // wp.int64(50)) + 2
    if mv(b, i, C.bond) != 0 and mv(b, i, C.hit) > 1:
        value = modify(value, wp.where(b[0].gen > 6, 1024, 2048))
    value = power_event(b, i, EV.WeatherModifyDamage, u, t, value)
    if critical:
        value = wp.where(b[0].gen < 6, 2 * value, value * 3 // 2)
    value = value * (100 - roll(b, i, 16)) // 100
    if kind != b[0].no_type:
        stab = 4096
        if here:
            if has_type(b, i, u, kind):
                stab = wp.where(has_ability(b, i, u, A.adaptability), 8192, 6144)
        elif b[0].species_table[b[0].species[u, slot, i], 1] == kind or b[0].species_table[b[0].species[u, slot, i], 2] == kind:
            stab = 6144
        if tera_at(b, i, u, slot) != 0:
            stab = tera_stab(b, i, u, slot, kind)
        value = modify(value, stab)
    strong = wp.clamp(effectiveness_now(b, i, t, kind), -6, 6)
    set_mv(b, i, C.type_mod, strong)
    if mv(b, i, C.crashing) == 0:
        if strong != 0:
            say(b, i, wp.where(strong > 0, T.supereffective, T.resisted), t)
        if critical:
            say(b, i, T.crit, t)
    value = halved(value, strong)
    if status(b, i, u) == BRN and physical and here and not has_ability(b, i, u, A.guts) and (b[0].gen < 6 or mv(b, i, C.row) != M.facade):
        value = modify(value, 2048)
    if b[0].gen == 5:
        return final_phase(b, i, u, t, wp.max(value, 1))
    value = final_phase(b, i, u, t, value)
    if mv(b, i, C.pierced) != 0:
        value = modify(value, 1024)
        say(b, i, T.zbroken, t)
    return wp.max(value, 1)


@wp.func(inline=False)
def confusion_damage(b: Batch, i: int, s: int) -> int:
    """``getConfusionDamage`` with 40 power: no events but those of the stages"""
    if b[0].gen < 3:
        power = int(40)
        if has(b, i, s, V.rolloutstorage):
            power = 40 << data(b, i, s, V.rolloutstorage)
            if has(b, i, s, V.defensecurl):
                power *= 2
            drop(b, i, s, V.rolloutstorage)
        return old_formula(b, i, s, s, power, True, False)
    slot = active(b, i, s)
    attack = staged(b[0].stat[s, ATK, i], boost_event(b, i, s, ATK, b[0].boosts[s, ATK, i]))
    defense = staged(room_stat(b, i, s, DEF), boost_event(b, i, s, DEF, b[0].boosts[s, DEF, i]))
    value = (2 * b[0].level[s, slot, i] // 5 + 2) * 40 * attack // wp.max(defense, 1) // 50 + 2
    return wp.max(value * (100 - roll(b, i, 16)) // 100, 1)


@wp.func(inline=False)
def get_damage(b: Batch, i: int, u: int, t: int, may_crit: bool) -> int:
    """``getDamage``: an amount, UNDEF for a move that does none, or FALSE or NULL if it cannot"""
    set_mv(b, i, C.cents, 0)
    if move_immune(b, i, t, mv(b, i, C.type), mv(b, i, C.ignores_immunity)):
        if b[0].gen < 3:
            say(b, i, T.immune, t)
        return FALSE
    if mv(b, i, C.ohko) != 0:
        return wp.where(b[0].gen != 3, max_hp(b, i, t), hp(b, i, t))
    fixed = mv(b, i, C.fixed_damage)
    if fixed == 0:
        amount = callback_damage(b, i, u, t)
        if amount != UNDEF:
            return amount
    elif fixed < 0:
        return b[0].level[u, active(b, i, u), i]
    else:
        return fixed
    power = move_power(b, i, u, t)
    if power == 0:
        return UNDEF
    if power < 0:
        return power
    set_mv(b, i, C.crit, 0)
    if may_crit and b[0].gen < 3:
        set_mv(b, i, C.crit, int(old_crit(b, i, u)))
    elif may_crit:
        set_mv(b, i, C.crit, int(crit(b, i, u, t)))
    power = power_event(b, i, EV.BasePower, u, t, power)
    if power == 0:
        return 0
    if b[0].gen > 4:
        return formula_modern(b, i, u, t, tera_power(b, i, u, power))
    if b[0].gen < 3:
        return old_formula(b, i, u, t, power, False, mv(b, i, C.crit) != 0)
    return formula(b, i, u, t, power)
