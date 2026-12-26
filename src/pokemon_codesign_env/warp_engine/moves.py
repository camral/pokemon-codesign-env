"""Using a move: ``runMove`` and ``useMove`` with their events, the steps of ``trySpreadMoveHit``, and moves that land without being used (Bide,
Future Sight)."""

import warp as wp

from .damage import *  # noqa: F403
from .effects import *  # noqa: F403
from .events import *  # noqa: F403
from .hits import *  # noqa: F403
from .hits_2 import *  # noqa: F403
from .moves_1 import *  # noqa: F403
from .state import *  # noqa: F403
from .tables import EV

GUARDS = wp.types.vector(length=7, dtype=int)(V.banefulbunker, V.burningbulwark, V.kingsshield, V.obstruct, V.protect, V.silktrap, V.spikyshield)
DEPTH = 6  # how many moves can wait for a move they called


# Before the move


@wp.func
def flinched(b: Batch, i: int, s: int):
    """The ``Flinch`` event: Steadfast"""
    if has_ability(b, i, s, A.steadfast):
        boost_one(b, i, s, SPE, 1, s, A.steadfast)


@wp.func
def hurt_itself(b: Batch, i: int, s: int):
    """Confusion: a hit of power 40 without type"""
    if b[0].gen > 4:
        if b[0].gen > 6:
            b[0].aim[i] = s
        damage(b, i, s, confusion_damage(b, i, s), s, FX.confused, False)
        return
    if b[0].gen < 3:
        lose_hp(b, i, s, wp.max(confusion_damage(b, i, s), 1), s, FX.confused)
        say(b, i, T.damage, s, what=FX.confused)
        return
    row = mv(b, i, C.row) + 0
    load_move(b, i, -1)
    set_mv(b, i, C.power, 40)
    amount = get_damage(b, i, s, s, False)
    damage(b, i, s, amount, s, FX.confused, False)
    load_move(b, i, row)


@wp.func
def release_bide(b: Batch, i: int, s: int):
    stored = data(b, i, s, V.bide)
    say(b, i, T.bide_end, s)
    if stored == 0 or b[0].extra[s, V.bide - CB, i] == 0:
        if b[0].gen > 4:
            note(b, i, STILL)
        say(b, i, T.fail, s)
        return
    t = b[0].extra[s, V.bide - CB, i] - 1
    row = mv(b, i, C.row) + 0
    load_move(b, i, -1)
    set_mv(b, i, C.row, M.bide)
    set_mv(b, i, C.type, b[0].normal)
    set_mv(b, i, C.priority, 1)
    set_mv(b, i, C.fixed_damage, 2 * stored)
    set_mv(b, i, C.contact, 1)
    set_mv(b, i, C.protect, 1)
    set_mv(b, i, C.ignores_immunity, int(b[0].gen == 4))
    if b[0].gen < 4:
        set_mv(b, i, C.priority, 0)
        set_mv(b, i, C.accuracy, 100)
    set_active_move(b, i, s, t)
    if snatched(b, i, s, t) == TRUE:
        if b[0].gen < 3:
            old_steps(b, i, s, t)
        elif b[0].gen == 3:
            hit_steps_old(b, i, s, t)
        else:
            spread_hit(b, i, s, t)
    remove(b, i, s, V.bide)
    load_move(b, i, row)


@wp.func
def change_stance(b: Batch, i: int, s: int):
    """Stance Change"""
    if b[0].species_table[b[0].forme[s, i], 0] != 681 or b[0].transformed[s, i] != 0:
        return
    if mv(b, i, C.category) == 2 and mv(b, i, C.row) != M.kingsshield:
        return
    forme = wp.where(mv(b, i, C.row) == M.kingsshield, S.aegislash, S.aegislashblade)
    if b[0].forme[s, i] != forme:
        change_forme(b, i, s, forme, T.forme_by, A.stancechange)


@wp.func
def before_move(b: Batch, i: int, u: int, t: int) -> int:
    """The ``BeforeMove`` event: TRUE if the Pokemon can move"""
    FALSE; NULL  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    h = collect(b, i, EV.BeforeMove, u, t)
    if h.n == 0:
        return TRUE
    if h.n > 1:
        h = sort(b, i, h)
    row = mv(b, i, C.row)
    is_z = (mv(b, i, C.powered) & IS_Z) != 0
    is_max = (mv(b, i, C.powered) & IS_MAX) != 0
    strong = (mv(b, i, C.powered) & STRONG) != 0
    slot = active(b, i, u)
    for k in range(h.n):
        effect = effect_of(h, k)
        s = holder_of(h, k)
        if effect >= CB and effect <= V.frz:
            if status(b, i, u) != effect - CB + 1:
                continue
        elif effect >= V.frz and effect < FIRST_SIDE:
            if not has(b, i, s, effect):
                continue
        if skipped(b, i, effect, s):
            continue
        if effect == V.skydrop:
            if s != u and b[0].by[s, V.skydrop - CB, i] == slot:
                b[0].move_actions[u, i] = b[0].move_actions[u, i] - 1
                return NULL
        elif effect == V.glaiverush:
            remove(b, i, u, V.glaiverush)
        elif effect == V.chillyreception:
            if row == M.chillyreception:
                say(b, i, T.prepare_early, u, what=FX.move + row)
        elif effect == V.throatchop:
            if mv(b, i, C.sound) != 0 and not strong:
                say(b, i, T.cant, u, what=effect)
                return FALSE
        elif effect == V.rage or effect == V.grudge:
            if hp(b, i, u) > 0:
                drop(b, i, u, effect)
        elif effect == V.mustrecharge:
            say(b, i, T.cant, u, what=effect)
            drop(b, i, u, V.mustrecharge)
            drop(b, i, u, V.truant)
            return NULL
        elif effect == V.slp:
            b[0].status_time[u, slot, i] = b[0].status_time[u, slot, i] - 1 - int(has_ability(b, i, u, A.earlybird))
            if b[0].status_time[u, slot, i] <= 0:
                cure_status(b, i, u)
            else:
                say(b, i, T.cant, u, what=effect)
                if b[0].gen == 3:  # the turns slept with Sleep Talk and Snore, which switching out undoes
                    b[0].sleep_time[u, slot, i] = wp.where(mv(b, i, C.sleep_usable) == 0, 0, b[0].sleep_time[u, slot, i] + 1)
                if mv(b, i, C.sleep_usable) == 0:
                    return FALSE
        elif effect == V.frz:
            melts = mv(b, i, C.defrost) != 0 and (row != M.burnup or has_type(b, i, u, b[0].fire))
            if (b[0].gen > 4 or b[0].gen < 3) and melts:
                continue
            if b[0].gen < 3:
                say(b, i, T.cant, u, what=effect)
                return FALSE
            if roll(b, i, 5) == 0:
                cure_status(b, i, u)
            elif not melts:
                say(b, i, T.cant, u, what=effect)
                return FALSE
        elif effect == A.stancechange:
            change_stance(b, i, u)
        elif effect == A.truant:
            if has(b, i, u, V.truant):
                if b[0].gen > 4:
                    drop(b, i, u, V.truant)
                say(b, i, T.cant, u, what=effect)
                return FALSE
            if b[0].gen > 4:
                add_volatile(b, i, u, V.truant, u, effect)
        elif effect == A.gorillatactics:
            locked = b[0].ability_data[u, i] - 1
            if locked >= 0 and row != locked and row != M.struggle and not strong:
                write_move(b, i, T.move, u, row, -1, 0)
                fail(b, i, u)
                return FALSE
        elif effect == V.choicelock:
            if b[0].item_table[held(b, i, u), IC.choice] == 0:
                drop(b, i, u, V.choicelock)
            elif not ignores_item(b, i, u) and row != data(b, i, u, V.choicelock) and row != M.struggle and not has(b, i, u, V.dynamax):
                write_move(b, i, T.move, u, row, -1, 0)
                fail(b, i, u)
                return FALSE
        elif effect == V.flinch:
            say(b, i, T.cant, u, what=effect)
            flinched(b, i, u)
            return FALSE
        elif effect == V.disable:
            if row == data(b, i, u, V.disable) and not (is_z and strong):
                say(b, i, T.cant, u, what=effect, value=row)
                return FALSE
        elif effect == V.gravity:
            touch(b, i, effect)
            if mv(b, i, C.gravity) != 0 and not is_z:
                say(b, i, T.cant, u, what=effect, value=row)
                return FALSE
        elif effect == V.healblock:
            if mv(b, i, C.heal) != 0 and not is_z and not is_max:
                say(b, i, T.cant, u, what=effect, value=row)
                return FALSE
        elif effect == V.taunt:
            if mv(b, i, C.category) == 2 and (row != M.mefirst or b[0].gen < 5) and not (is_z and strong):
                say(b, i, T.cant, u, what=effect, value=row)
                return FALSE
        elif effect == V.imprison:
            if row != M.struggle and row >= 0 and not strong:
                if known(b, i, s, row):
                    say(b, i, T.cant, u, what=effect, value=row)
                    return FALSE
        elif effect == V.confusion:
            set_data(b, i, u, V.confusion, data(b, i, u, V.confusion) - 1)
            if data(b, i, u, V.confusion) == 0:
                remove(b, i, u, V.confusion)
            else:
                say(b, i, T.active, u, what=effect)
                if b[0].gen > 6:
                    if roll(b, i, 100) < 33:
                        hurt_itself(b, i, u)
                        return FALSE
                elif roll(b, i, 2) != 0:
                    hurt_itself(b, i, u)
                    return FALSE
        elif effect == V.attract:
            write(b, i, T.active, ref(b, i, u), FX.move + M.attract, 16 * (1 - u) + 8 + b[0].by[u, V.attract - CB, i], 0, 0)
            if roll(b, i, 2) == 0:
                say(b, i, T.cant, u, what=effect)
                return FALSE
        elif effect == V.par:
            if b[0].gen > 4 or not has_ability(b, i, u, A.magicguard):
                if roll(b, i, wp.where(b[0].gen < 3, 256, 4)) < wp.where(b[0].gen < 3, 63, 1):
                    say(b, i, T.cant, u, what=effect)
                    return FALSE
        elif effect == V.bide:
            if b[0].turns[u, V.bide - CB, i] == 1:
                release_bide(b, i, u)
                return FALSE
            say(b, i, T.active, u, what=FX.move + M.bide)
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
            if mv(b, i, C.row) != M.charge and (b[0].gen < 9 or mv(b, i, C.type) == b[0].electric):
                remove(b, i, u, V.charge)
        else:
            remove(b, i, u, effect)


# What changes a move as it is used


@wp.func
def modify_type(b: Batch, i: int, u: int):
    """The move's ``onModifyType``"""
    row = mv(b, i, C.row)
    if row == M.hiddenpower:
        set_mv(b, i, C.type, b[0].hidden_type_now[u, i])
        if b[0].gen < 4:
            set_mv(b, i, C.category, special_type(b, i, mv(b, i, C.type)))
    elif row == M.terablast:
        if tera_of(b, i, u) != 0:
            set_mv(b, i, C.type, tera_of(b, i, u) - 1)
    elif row == M.terastarstorm:
        if b[0].forme[u, i] == S.terapagosstellar:
            set_mv(b, i, C.type, b[0].stellar)
            set_mv(b, i, C.wide, 1)
            if tera_of(b, i, u) != 0 and plain_stat(b, i, u, ATK) > plain_stat(b, i, u, SPA):
                set_mv(b, i, C.category, 0)
    elif row == M.weatherball:
        sky = sky_for(b, i, u)
        if sky == V.sunnyday:
            set_mv(b, i, C.type, b[0].fire)
        elif sky == V.raindance:
            set_mv(b, i, C.type, b[0].water)
        elif sky == V.sandstorm:
            set_mv(b, i, C.type, b[0].rock)
        elif sky == V.hail or sky == V.snowscape:
            set_mv(b, i, C.type, b[0].ice)
    elif row == M.judgment or row == M.naturalgift:
        if not ignores_item(b, i, u):
            item = held(b, i, u)
            if row == M.judgment and b[0].item_table[item, IC.plate] != b[0].no_type and item != 0 and b[0].item_table[item, IC.crystal] == 0:
                set_mv(b, i, C.type, b[0].item_table[item, IC.plate])
            elif row == M.naturalgift and b[0].item_table[item, IC.gift_power] != 0:
                set_mv(b, i, C.type, b[0].item_table[item, IC.gift_type])
    elif row == M.multiattack or row == M.technoblast:
        kind = b[0].item_table[held(b, i, u), IC.memory] + 0
        if row == M.technoblast:
            kind = b[0].item_table[held(b, i, u), IC.drive]
        if kind != b[0].no_type and not ignores_item(b, i, u):
            set_mv(b, i, C.type, kind)
    elif row == M.aurawheel:
        set_mv(b, i, C.type, wp.where(b[0].forme[u, i] == S.morpekohangry, b[0].dark, b[0].electric))
    elif row == M.ivycudgel:
        forme = b[0].forme[u, i]
        if forme == S.ogerponwellspring or forme == S.ogerponwellspringtera:
            set_mv(b, i, C.type, b[0].water)
        elif forme == S.ogerponhearthflame or forme == S.ogerponhearthflametera:
            set_mv(b, i, C.type, b[0].fire)
        elif forme == S.ogerponcornerstone or forme == S.ogerponcornerstonetera:
            set_mv(b, i, C.type, b[0].rock)
    elif row == M.ragingbull:
        forme = b[0].forme[u, i]
        if forme == S.taurospaldeaaqua:
            set_mv(b, i, C.type, b[0].water)
        elif forme == S.taurospaldeablaze:
            set_mv(b, i, C.type, b[0].fire)
        elif forme == S.taurospaldeacombat:
            set_mv(b, i, C.type, b[0].fighting)
    elif row == M.terrainpulse:
        terrain = b[0].terrain[i] + 0
        if terrain != 0 and grounded(b, i, u, False):
            set_mv(b, i, C.type, terrain_type(b, terrain))
    elif row == M.revelationdance:
        kind = type_of(b, i, u, 0)
        if kind == b[0].no_type:
            kind = type_of(b, i, u, 1)
        set_mv(b, i, C.type, kind)


@wp.func
def plain_stat(b: Batch, i: int, s: int, k: int) -> int:
    """``getStat`` without the events that modify it"""
    return seen_stat(b, i, s, k)


@wp.func
def pick_category(b: Batch, i: int, u: int, t: int):
    """Photon Geyser and Shell Side Arm are physical when that does more."""
    attack = plain_stat(b, i, u, ATK)
    special = plain_stat(b, i, u, SPA)
    if mv(b, i, C.row) != M.shellsidearm:
        if attack > special:
            set_mv(b, i, C.category, 0)
        return
    defense = plain_stat(b, i, t, DEF)
    resistance = plain_stat(b, i, t, SPD)
    base = (2 * b[0].level[u, active(b, i, u), i] // 5 + 2) * 90
    one = base * attack // wp.max(defense, 1) // 50
    two = base * special // wp.max(resistance, 1) // 50
    physical = one > two
    if one == two:
        physical = roll(b, i, 2) == 0
    if physical:
        set_mv(b, i, C.category, 0)
        set_mv(b, i, C.contact, 1)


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
    SLP  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if row == M.struggle:
        set_mv(b, i, C.type, b[0].no_type)
        if b[0].gen > 4:
            say(b, i, T.active, u, what=FX.move + row)
    elif row == M.skydrop:
        if not has(b, i, u, V.skydrop):
            set_mv(b, i, C.accuracy, 0)
            set_mv(b, i, C.contact, 0)
    elif row == M.beatup and b[0].gen > 4:
        healthy = int(0)
        count = int(0)
        for slot in range(b[0].size[u, i]):
            if slot == active(b, i, u) or (b[0].fainted[u, slot, i] == 0 and b[0].status[u, slot, i] == 0):
                healthy += 1 << slot
                count += 1
        set_mv(b, i, C.allies, healthy)
        set_mv(b, i, C.min_hits, count)
        set_mv(b, i, C.max_hits, count)
    elif row == M.beatup:
        if b[0].gen > 2:
            add_volatile(b, i, u, V.beatup, u, FX.move + row)
        healthy = int(0)
        count = int(0)
        for slot in range(b[0].size[u, i]):
            if b[0].fainted[u, slot, i] == 0 and b[0].status[u, slot, i] == 0:
                healthy += 1 << slot
                count += 1
        set_mv(b, i, C.type, b[0].no_type)
        set_mv(b, i, C.category, int(b[0].gen < 4))
        set_mv(b, i, C.allies, healthy)
        set_mv(b, i, C.min_hits, wp.max(count, 1))
        set_mv(b, i, C.max_hits, wp.max(count, 1))
    elif row == M.chatter and b[0].gen < 6:
        if b[0].forme[u, i] != S.chatot:
            set_mv(b, i, C.chance_0, 0)
    elif row == M.curse and b[0].gen > 4:
        if not has_type(b, i, u, b[0].ghost):
            set_mv(b, i, C.target, 1)
            set_mv(b, i, C.personal, 1)
    elif row == M.curse:
        if not has_type(b, i, u, b[0].ghost):
            set_mv(b, i, C.main_volatile, 0)
            set_mv(b, i, C.skips_hit, 1)
            set_mv(b, i, C.main_self_atk, 1)
            set_mv(b, i, C.main_self_def, 1)
            set_mv(b, i, C.main_self_spe, -1)
            set_mv(b, i, C.target, 1)
            set_mv(b, i, C.personal, 1)
        elif has(b, i, t, V.substitute):
            set_mv(b, i, C.main_volatile, 0)
            set_mv(b, i, C.skips_hit, 1)
    elif row == M.pursuit and b[0].gen > 2:
        if b[0].called_back[t, i] != 0 or b[0].switch_flag[t, i] != 0:
            set_mv(b, i, C.accuracy, 0)
    elif row == M.blizzard and b[0].gen > 3:
        if weather(b, i) == V.hail or weather(b, i) == V.snowscape:
            set_mv(b, i, C.accuracy, 0)
    elif row == M.bleakwindstorm or row == M.sandsearstorm or row == M.wildboltstorm:
        if sky_for(b, i, t) == V.raindance:
            set_mv(b, i, C.accuracy, 0)
    elif row == M.photongeyser or row == M.shellsidearm or row == M.lightthatburnsthesky:
        pick_category(b, i, u, t)
    elif row == M.terablast:
        if tera_of(b, i, u) != 0 and plain_stat(b, i, u, ATK) > plain_stat(b, i, u, SPA):
            set_mv(b, i, C.category, 0)
        if is_stellar(b, i, u):
            set_mv(b, i, C.main_self_atk, -1)
            set_mv(b, i, C.main_self_spa, -1)
    elif row == M.thunder or row == M.hurricane:
        if sky_for(b, i, t) == V.raindance:
            set_mv(b, i, C.accuracy, 0)
        elif sky_for(b, i, t) == V.sunnyday:
            set_mv(b, i, C.accuracy, 50)
    elif row == M.magnitude:
        set_mv(b, i, C.power, magnitude_power(roll(b, i, 100)))
    elif row == M.present:
        draw = roll(b, i, 10)
        if draw < 2:
            set_mv(b, i, C.heal_num, 1)
            set_mv(b, i, C.heal_den, 4)
            set_mv(b, i, C.infiltrates, int(b[0].gen > 4))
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
    elif row == M.growth and b[0].gen > 4:
        if sky_for(b, i, u) == V.sunnyday:
            set_mv(b, i, C.main_boost_atk, 2)
            set_mv(b, i, C.main_boost_spa, 2)
    elif row == M.terrainpulse:
        if b[0].terrain[i] != 0 and grounded(b, i, u, False):
            set_mv(b, i, C.power, 2 * mv(b, i, C.power))
    elif row == M.secretpower and b[0].terrain[i] != 0:
        terrain = b[0].terrain[i] + 0
        set_mv(b, i, C.sec0_status, wp.where(terrain == V.electricterrain, PAR, wp.where(terrain == V.grassyterrain, SLP, 0)))
        set_mv(b, i, C.sec0_boost_spa, wp.where(terrain == V.mistyterrain, -1, 0))
        set_mv(b, i, C.sec0_boost_spe, wp.where(terrain == V.psychicterrain, -1, 0))
    elif row == M.bodypress and has(b, i, 0, V.wonderroom):
        set_mv(b, i, C.attack_stat, 1 + SPD)
        hint(b, i, HINT.room, FX.move + row)
    elif row == M.weatherball:
        if sky_for(b, i, u) != 0:
            set_mv(b, i, C.power, 2 * mv(b, i, C.power))
            if b[0].gen == 3:
                set_mv(b, i, C.category, special_type(b, i, mv(b, i, C.type)))


@wp.func
def change_move_type(b: Batch, i: int, ability: int):
    """Abilities that change the type of moves from Gen 5: ``ModifyType`` handlers that leave some moves alone. In Gens 5 and 6 Normalize also has a
    ``ModifyMove`` handler, which does not."""
    row = mv(b, i, C.row)
    if ability == A.liquidvoice:
        if mv(b, i, C.sound) != 0 and not has(b, i, b[0].user[i], V.dynamax):
            set_mv(b, i, C.type, b[0].water)
        return
    if row == M.struggle or ((mv(b, i, C.powered) & IS_Z) != 0 and mv(b, i, C.category) != 2):
        return
    kept = (mv(b, i, C.powered) & IS_MAX) == 0 and (row == M.hiddenpower or row == M.judgment or row == M.multiattack or row == M.naturalgift
        or row == M.revelationdance
            or row == M.technoblast or row == M.terrainpulse or row == M.weatherball or (row == M.terablast and tera_of(b, i, b[0].user[i]) != 0))
    if ability != A.normalize:
        if not kept and mv(b, i, C.type) == b[0].normal:
            set_mv(b, i, C.typed_by, ability)
            set_mv(b, i, C.type, wp.where(ability == A.aerilate, b[0].flying, wp.where(ability == A.pixilate, b[0].fairy,
                                                                                    wp.where(ability == A.refrigerate, b[0].ice, b[0].electric))))
        return
    if not kept:
        set_mv(b, i, C.typed_by, A.normalize)
    if not kept or (b[0].gen < 7 and b[0].move[row, C.type] != b[0].normal):
        set_mv(b, i, C.type, b[0].normal)


@wp.func
def modify_event(b: Batch, i: int, u: int) -> bool:
    """The ``ModifyMove`` event: False if the Pokemon cannot use the move after all"""
    ability = b[0].ability[u, i] + 0
    works = not ignores_ability(b, i, u)
    is_z = (mv(b, i, C.powered) & IS_Z) != 0
    is_max = (mv(b, i, C.powered) & IS_MAX) != 0
    strong = (mv(b, i, C.powered) & STRONG) != 0
    if works and ability == A.stancechange and b[0].gen > 6:
        change_stance(b, i, u)
    if works and ability == A.battlebond and mv(b, i, C.row) == M.watershuriken and b[0].forme[u, i] == S.greninjaash and b[0].transformed[u, i] == 0:
        set_mv(b, i, C.min_hits, 3)
        set_mv(b, i, C.max_hits, 3)
    changes = ability == A.normalize or ability == A.aerilate or ability == A.pixilate or ability == A.refrigerate or ability == A.galvanize
    if (changes or ability == A.liquidvoice) and works and b[0].gen > 4:
        change_move_type(b, i, ability)
    elif ability == A.normalize and works and mv(b, i, C.row) != M.struggle:
        set_mv(b, i, C.type, b[0].normal)
    if has(b, i, u, V.healblock) and has(b, i, u, V.throatchop):  # equals in the order of handlers
        roll(b, i, 2)
    if has(b, i, 0, V.iondeluge):
        touch(b, i, V.iondeluge)
    if has(b, i, 0, V.wonderroom):  # it has a handler too, which comes before or after that of Gravity
        if has(b, i, 0, V.gravity) and b[0].data[1, V.gravity - CB, i] == b[0].data[1, V.wonderroom - CB, i]:
            roll(b, i, 2)
        touch(b, i, V.wonderroom)
    if has(b, i, 0, V.gravity) and b[0].gen > 4:
        touch(b, i, V.gravity)
    if (has(b, i, 0, V.iondeluge) and mv(b, i, C.type) == b[0].normal) or (has(b, i, u, V.electrify) and mv(b, i, C.row) != M.struggle):
        set_mv(b, i, C.type, b[0].electric)
        if ability == A.normalize and works and b[0].gen < 7 and b[0].move[mv(b, i, C.row), C.type] != b[0].normal:
            set_mv(b, i, C.type, b[0].normal)
    if status(b, i, u) == FRZ and mv(b, i, C.defrost) != 0 and b[0].gen > 2:
        say(b, i, T.cured_move, u, cause=FX.move + mv(b, i, C.row))
        b[0].status[u, active(b, i, u), i] = 0
    if has(b, i, u, V.healblock) and mv(b, i, C.heal) != 0 and not is_z and not is_max:
        say(b, i, T.cant, u, what=V.healblock, value=mv(b, i, C.row))
        return False
    if has(b, i, 0, V.gravity) and mv(b, i, C.gravity) != 0 and not is_z:
        say(b, i, T.cant, u, what=V.gravity, value=mv(b, i, C.row))
        return False
    if has(b, i, u, V.throatchop) and mv(b, i, C.sound) != 0 and not strong:
        say(b, i, T.cant, u, what=V.throatchop)
        return False
    if b[0].gen > 4 and b[0].item_table[held(b, i, u), IC.choice] != 0 and not ignores_item(b, i, u):
        add_volatile(b, i, u, V.choicelock, u, held(b, i, u))
    if works and ability == A.gorillatactics and b[0].ability_data[u, i] == 0 and mv(b, i, C.row) != M.struggle and not strong:
        b[0].ability_data[u, i] = 1 + mv(b, i, C.row)
    if works and (ability == A.moldbreaker or ability == A.teravolt or ability == A.turboblaze
                  or (ability == A.myceliummight and mv(b, i, C.category) == 2)):
        set_mv(b, i, C.ignore_ability, 1)
    elif works and ability == A.infiltrator:
        set_mv(b, i, C.infiltrates, 1)
    elif works and ability == A.longreach:
        set_mv(b, i, C.contact, 0)
    elif works and ability == A.unseenfist and mv(b, i, C.contact) != 0:
        set_mv(b, i, C.protect, 0)
    elif works and ability == A.sheerforce and mv(b, i, C.secondaries) > 0 and mv(b, i, C.sheer_boost) == 0:
        set_mv(b, i, C.sheer, 1)
        set_mv(b, i, C.secondaries, 0)
        set_mv(b, i, C.main_self_volatile, 0)
        for stat in range(7):
            set_mv(b, i, C.main_self_atk + stat, 0)
        set_mv(b, i, C.kingsrock, int(mv(b, i, C.category) != 2))  # a move that made others flinch may do so again
    elif works and ability == A.skilllink:
        set_mv(b, i, C.min_hits, mv(b, i, C.max_hits))
        set_mv(b, i, C.multiaccuracy, 0)
    if (held(b, i, u) == I.kingsrock or held(b, i, u) == I.razorfang) and not ignores_item(b, i, u) and mv(b, i, C.kingsrock) != 0:
        add_secondary(b, i, wp.where(b[0].gen < 3, 12, 10), 0, V.flinch)
        set_mv(b, i, C.kingsrock, 2)  # the last secondary is the item's
    elif works and ability == A.stench and b[0].gen > 4 and mv(b, i, C.kingsrock) != 0:
        add_secondary(b, i, 10, 0, V.flinch)
    if has_item(b, i, u, I.punchingglove) and mv(b, i, C.punch) != 0:
        set_mv(b, i, C.contact, 0)
    elif has_item(b, i, u, I.loadeddice):
        set_mv(b, i, C.multiaccuracy, 0)
    if works and ability == A.serenegrace and mv(b, i, C.row) != wp.where(b[0].gen < 5, M.chatter, wp.where(b[0].gen == 5, M.secretpower, -1)):
        for k in range(mv(b, i, C.secondaries)):
            set_mv(b, i, C.chance_0 + k, 2 * mv(b, i, C.chance_0 + k))
        set_mv(b, i, C.self_chance, 2 * mv(b, i, C.self_chance))
    if works and b[0].gen > 5 and (ability == A.keeneye or ability == A.mindseye or (ability == A.illuminate and b[0].gen > 8)):
        set_mv(b, i, C.ignore_evasion, 1)
    if works and (ability == A.scrappy or ability == A.mindseye) and mv(b, i, C.ignores_immunity) == 0:
        set_mv(b, i, C.ignores_immunity, 2)
    return True


# Trying the move


@wp.func
def pressure(b: Batch, i: int, u: int, foe: int, caller: int, row: int):
    """The ``DeductPP`` event: Pressure takes one more PP."""
    if b[0].gen < 3 or (caller < -1 and not (b[0].gen == 3 and caller == BY_PURSUIT)) or not has_ability(b, i, foe, A.pressure):
        return
    if b[0].gen == 3 and caller >= 0:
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
        deduct_pp(b, i, u, wp.where(caller >= 0, caller, row), 1)


@wp.func
def start_charging(b: Batch, i: int, u: int, t: int, row: int):
    """The Start of ``twoturnmove``"""
    if hp(b, i, u) == 0 or has(b, i, u, V.twoturnmove):
        return
    put_volatile(b, i, u, V.twoturnmove, 2)
    set_data(b, i, u, V.twoturnmove, row)
    put_volatile(b, i, u, charging(row), b[0].duration[charging(row) - CB])
    if mv(b, i, C.caller) != -1 and fainted(b, i, t):  # a called move draws a target among the foes, even the fallen one
        roll(b, i, 1)
    note(b, i, STILL)
    snatched(b, i, u, t)


@wp.func
def strike_now(b: Batch, i: int, u: int, t: int, row: int):
    """A two-turn move that does not wait shows its second half at once"""
    note(b, i, STILL)
    write_move(b, i, T.anim, u, row, ref(b, i, t), 0)


@wp.func
def try_move(b: Batch, i: int, u: int, t: int) -> int:
    """The move's ``onTryMove`` (two-turn moves) and the ``TryMove`` event (Damp, Metronome)"""
    row = mv(b, i, C.row)
    if row == M.echoedvoice:
        c = V.echoedvoice - CB
        if not has(b, i, 0, V.echoedvoice):
            put(b, i, 0, V.echoedvoice, 2)
            b[0].data[0, c, i] = 1
            room_change(b, i, u)
        elif b[0].turns[0, c, i] != 2:
            b[0].turns[0, c, i] = 2
            b[0].data[0, c, i] = wp.min(b[0].data[0, c, i] + 1, 5)
    if (row == M.burnup and not has_type(b, i, u, b[0].fire)) or (row == M.doubleshock and not has_type(b, i, u, b[0].electric)):
        say(b, i, T.fail_move, u, what=FX.move + row)
        note(b, i, STILL)
        return NULL
    if row == M.shelltrap:
        ready = False
        if has(b, i, u, V.shelltrap):
            ready = data(b, i, u, V.shelltrap) != 0
        if not ready:
            note(b, i, STILL)
            say(b, i, T.cant, u, what=V.shelltrap, value=row)
            return NULL
    if mv(b, i, C.charge) != 0 and row != M.skydrop:
        waits = True
        if has(b, i, u, charging(row)) and hp(b, i, u) > 0:
            drop(b, i, u, charging(row))
            waits = False
        else:
            if row == M.dive and b[0].forme[u, i] == S.cramorant and b[0].transformed[u, i] == 0 and has_ability(b, i, u, A.gulpmissile):
                gulp(b, i, u)
            say(b, i, T.prepare, u, what=FX.move + row)
            if row == M.skullbash:
                boost_one(b, i, u, DEF, 1, u, FX.move + row)
            elif row == M.meteorbeam or row == M.electroshot:
                boost_one(b, i, u, SPA, 1, u, FX.move + row)
                if row == M.electroshot and sky_for(b, i, u) == V.raindance:
                    waits = False
                    strike_now(b, i, u, t, row)
            elif (row == M.solarbeam or row == M.solarblade) and sky_for(b, i, u) == V.sunnyday:
                waits = False
                strike_now(b, i, u, t, row)
        if waits and has_item(b, i, u, I.powerherb):
            if use_item(b, i, u):
                waits = False
                strike_now(b, i, u, t, row)
        if waits:
            start_charging(b, i, u, t, row)
            return NULL
    guard = b[0].ability[1 - u, i] + 0
    dry = False
    if b[0].weather[i] == V.desolateland or b[0].weather[i] == V.primordialsea:
        stopped = wp.where(b[0].weather[i] == V.desolateland, b[0].water, b[0].fire)
        dry = mv(b, i, C.type) == stopped and mv(b, i, C.category) != 2 and not weather_suppressed(b, i)
        if b[0].gen == 6 and has(b, i, u, V.powder) and stopped == b[0].fire:  # there Powder comes first
            dry = False
    if b[0].ability[u, i] == A.damp or guard == A.damp or guard == A.dazzling or guard == A.queenlymajesty or guard == A.armortail:
        h = collect(b, i, EV.TryMove, u, t)
        h = sort(b, i, h)  # two equally fast holders are put in a random order
        for k in range(wp.where(dry, 0, h.n)):
            s = holder_of(h, k)
            effect = effect_of(h, k)
            stops = False
            if effect == A.damp:
                stops = row == M.explosion or row == M.selfdestruct or row == M.mindblown or row == M.mistyexplosion
            elif effect == A.dazzling or effect == A.queenlymajesty or effect == A.armortail:
                reached = mv(b, i, C.target) == 0 or row == M.perishsong or row == M.flowershield or row == M.rototiller
                stops = reached and mv(b, i, C.priority) > 0
            if not stops or hp(b, i, s) == 0:
                continue
            if not skipped(b, i, effect, s):
                note(b, i, STILL)
                say(b, i, T.damp, s, what=FX.move + row, by=u, cause=effect)
                return FALSE
    if dry:
        say(b, i, T.parched, u, what=FX.move + row, cause=wp.where(b[0].weather[i] == V.desolateland, A.desolateland, A.primordialsea))
        note(b, i, STILL)
        return NULL
    if has(b, i, u, V.powder) and mv(b, i, C.type) == b[0].fire:
        say(b, i, T.active, u, what=FX.move + M.powder)
        damage(b, i, u, wp.max((max_hp(b, i, u) + 2) // 4, 1), -1, V.powder, False)
        note(b, i, STILL)
        return FALSE
    if has(b, i, u, V.metronome):
        if not has_item(b, i, u, I.metronome):
            drop(b, i, u, V.metronome)
        elif b[0].gen > 4:
            if mv(b, i, C.calls) == 0:
                same = b[0].extra[u, V.metronome - CB, i] == row + 1
                count = 0
                if same and (truthy(b[0].last_result[u, i]) or has(b, i, u, V.twoturnmove)):
                    count = data(b, i, u, V.metronome) + 1
                elif has(b, i, u, V.twoturnmove):
                    count = 1
                set_data(b, i, u, V.metronome, count)
                b[0].extra[u, V.metronome - CB, i] = row + 1
        else:
            count = 0
            if b[0].extra[u, V.metronome - CB, i] == row + 1 and truthy(b[0].last_result[u, i]):
                count = data(b, i, u, V.metronome) + 1
            set_data(b, i, u, V.metronome, count)
            b[0].extra[u, V.metronome - CB, i] = row + 1
    return TRUE


@wp.func
def hurt_ability(b: Batch, i: int, u: int, t: int):
    """The ``AfterMoveSecondary`` event for Berserk, Anger Shell and Pickpocket"""
    ATK; DEF; SPA; SPD; SPE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if ignores_ability(b, i, t):
        return
    ability = b[0].ability[t, i]
    if ability == A.berserk or ability == A.angershell:
        b[0].ability_data[t, i] = 0
        taken = mv(b, i, C.total_damage)
        if taken == 0:
            return
        if mv(b, i, C.max_hits) == 1:
            taken = b[0].damage_taken[t, user_slot(b, i, u), i]
        if 2 * hp(b, i, t) <= max_hp(b, i, t) and 2 * (hp(b, i, t) + taken) > max_hp(b, i, t):
            if ability == A.berserk:
                boost_one(b, i, t, SPA, 1, t, ability)
            else:
                change = Stages()
                change[ATK] = 1
                change[SPA] = 1
                change[SPE] = 1
                change[DEF] = -1
                change[SPD] = -1
                boost(b, i, t, change, t, ability, False)
    elif ability == A.pickpocket and mv(b, i, C.contact) != 0 and b[0].absent[i] == 0:
        if held(b, i, t) != 0 or b[0].switch_flag[t, i] != 0 or b[0].force_switch[t, i] != 0 or b[0].switch_flag[u, i] == 1:
            return
        item = take_item(b, i, u, t)
        if item > 0:
            if not set_item(b, i, t, item):
                b[0].item[u, active(b, i, u), i] = item
            else:
                say(b, i, T.lost_silent, u, what=item, by=u, cause=ability)
                say(b, i, T.got, t, what=item, by=u, cause=ability)


@wp.func
def eject_button(b: Batch, i: int, u: int, t: int):
    if not has_item(b, i, t, I.ejectbutton) or u == t or mv(b, i, C.category) == 2 or mv(b, i, C.futuremove) != 0:
        return
    if bench_left(b, i, t) == 0 or b[0].force_switch[t, i] != 0 or b[0].called_back[t, i] != 0 or sky_dropped(b, i, t):
        return
    if b[0].switch_flag[0, i] == 1 or b[0].switch_flag[1, i] == 1:
        return
    if use_item(b, i, t):
        b[0].switch_flag[t, i] = 1
        b[0].switch_flag[u, i] = 0


@wp.func
def after_item(b: Batch, i: int, u: int, t: int):
    """The ``AfterMoveSecondary`` event for Kee and Maranga Berry and Red Card"""
    item = held(b, i, t)
    if ignores_item(b, i, t):
        return
    if (item == I.keeberry and mv(b, i, C.category) == 0 and mv(b, i, C.heal_num) == 0) or (item == I.marangaberry and mv(b, i, C.category) == 1):
        eat_item(b, i, t)
    elif item == I.redcard and u != t and hp(b, i, u) > 0 and mv(b, i, C.category) != 2 and b[0].absent[i] == 0:
        if bench_left(b, i, u) > 0 and b[0].force_switch[u, i] == 0 and b[0].force_switch[t, i] == 0:
            if use_item(b, i, t):
                if drags_out(b, i, u):
                    b[0].force_switch[u, i] = 1


@wp.func(inline=False)
def after_secondary(b: Batch, i: int, t: int):
    """The ``AfterMoveSecondary`` event: Focus Sash in Gen 4, Color Change and thawing from Gen 5"""
    if b[0].gen > 4:
        if mv(b, i, C.whole) == 0 or hp(b, i, t) == 0 or (mv(b, i, C.sheer) != 0 and has_ability(b, i, b[0].user[i], A.sheerforce)):
            return
        if mv(b, i, C.thaws_target) != 0 and status(b, i, t) == FRZ:
            cure_status(b, i, t)
        eject_button(b, i, b[0].user[i], t)
        kind = mv(b, i, C.type)
        if has_ability(b, i, t, A.colorchange) and mv(b, i, C.category) != 2 and kind != b[0].no_type:
            if not has_type(b, i, t, kind):
                if not set_type(b, i, t, kind):  # which ends the event
                    return
                say(b, i, T.typechange, t, value=kind, cause=A.colorchange)
        u = b[0].user[i] + 0
        order = b[0].item_order[t, i] + 0
        if u != t:
            hurt_ability(b, i, u, t)
        if b[0].item_order[t, i] == order:  # an item that Pickpocket has just taken comes too late
            after_item(b, i, u, t)
        return
    if has(b, i, t, V.focussash) and hp(b, i, t) > 0:
        if data(b, i, t, V.focussash) != 0:
            use_item(b, i, t)
        drop(b, i, t, V.focussash)


@wp.func(inline=False)
def after_self(b: Batch, i: int, u: int, total: int):
    """The ``AfterMoveSecondarySelf`` event: Life Orb and Shell Bell"""
    if mv(b, i, C.sheer) != 0 and has_ability(b, i, u, A.sheerforce):
        return
    if mv(b, i, C.row) == M.fellstinger and (fainted(b, i, 1 - u) or hp(b, i, 1 - u) == 0):
        boost_one(b, i, u, ATK, wp.where(b[0].gen == 6, 2, 3), u, move_effect(b, i))
    if mv(b, i, C.row) == M.relicsong and base_number(b, i, u) == 648 and b[0].transformed[u, i] == 0:
        change_forme(b, i, u, wp.where(b[0].forme[u, i] == S.meloettapirouette, S.meloetta, S.meloettapirouette), T.forme_msg, 0)
    before = hp(b, i, u)
    stolen = False
    if has_ability(b, i, u, A.magician) and held(b, i, u) == 0 and not has(b, i, u, V.gem) and b[0].switch_flag[u, i] != 1 and mv(b, i,
            C.row) != M.fling and mv(b, i, C.category) != 2 \
            and mv(b, i, C.target) != 1:
        t = 1 - u
        item = take_item(b, i, t, u)
        if item > 0:
            stolen = set_item(b, i, u, item)
            if stolen:
                say(b, i, T.got, u, what=item, by=t, cause=A.magician)
            else:
                b[0].item[t, active(b, i, t), i] = item
    if b[0].gen > 4:
        orb = not stolen and has_item(b, i, u, I.lifeorb) and mv(b, i, C.target) != 1 and mv(b, i, C.category) != 2 and (b[0].gen < 7
            or b[0].force_switch[u, i] == 0)
        if orb and not (b[0].gen < 7 and mv(b, i, C.ohko) != 0):
            damage(b, i, u, base_max_hp(b, i, u) // 10, u, I.lifeorb, False)
    if has(b, i, u, V.lifeorb):
        damage(b, i, u, base_max_hp(b, i, u) // 10, u, I.lifeorb, False)
        if hp(b, i, u) > 0:
            drop(b, i, u, V.lifeorb)
    if has_item(b, i, u, I.shellbell) and total > 0 and b[0].force_switch[u, i] == 0 and not stolen:
        heal_from(b, i, u, total // 8, 1 - u, I.shellbell)
    if mv(b, i, C.sound) != 0 and has_item(b, i, u, I.throatspray):
        use_item(b, i, u)
    if b[0].aim[i] != u and mv(b, i, C.category) != 2:
        emergency_exit(b, i, u, before)


@wp.func
def hit_loop(b: Batch, i: int, u: int, t: int) -> int:
    """``hitStepMoveHitLoop``"""
    slot = user_slot(b, i, u)
    count = int(mv(b, i, C.min_hits))
    most = mv(b, i, C.max_hits)
    if count == 2 and most == 5 and b[0].gen > 4:
        draw = roll(b, i, 20)
        count = 2 + int(draw > 6) + int(draw > 13) + int(draw > 16)
        if count < 4 and has_item(b, i, u, I.loadeddice):
            count = 5 - roll(b, i, 2)
    elif count == 10 and has_item(b, i, u, I.loadeddice):
        count -= roll(b, i, 7)
    elif count == 2 and most == 5:
        draw = roll(b, i, 8)
        count = 2 + int(draw > 2) + int(draw > 5) + int(draw > 6)
    elif count != most:
        count += roll(b, i, most - count + 1)
    result = int(FALSE)
    worked = int(0)
    total = int(0)
    landed = int(0)
    for hit in range(1, wp.max(count, 1) + 1):
        if hit > 1 and b[0].absent[i] == 0:
            awake = mv(b, i, C.sleep_usable) != 0
            if mv(b, i, C.caller) >= 0:
                awake = awake or b[0].move[mv(b, i, C.caller), C.sleep_usable] != 0
            if status(b, i, u) == SLP and (b[0].gen < 5 or not awake):
                break
        if hp(b, i, t) == 0:
            break
        set_mv(b, i, C.hit, hit)
        set_mv(b, i, C.whole, 1)
        if hit > 1 and mv(b, i, C.row) == M.dragondarts:
            write_move(b, i, T.anim, u, M.dragondarts, ref(b, i, t), 0)
        if hit > 1 and mv(b, i, C.multiaccuracy) != 0:
            again = False
            if b[0].gen > 4:
                again = hits_again(b, i, u, t)
            else:
                again = hits(b, i, u, t)
            if not again:
                if result == TRUE:  # the last hit was the Substitute's: 0 damage, but the target is now the Pokemon itself
                    result = 0
                break
        result = spread_hit(b, i, u, t)
        if result == CALL:
            return CALL
        if result == FALSE:
            break
        worked = 1
        landed += 1
        total += wp.max(result, 0)
        set_mv(b, i, C.total_damage, total)
        each_update(b, i)
        if b[0].hp[u, slot, i] == 0:
            break
    if worked == 0:
        return FALSE
    faint_messages(b, i, False, b[0].hp[u, slot, i] == 0)
    if (most > 1 and mv(b, i, C.row) != M.dragondarts) or mv(b, i, C.row) == M.beatup:
        say(b, i, T.hitcount, t, value=landed)
    if total > 0:
        recoil(b, i, u, total)
    if u != t and mv(b, i, C.whole) != 0:
        got_attacked(b, i, t, slot, result)
        if result >= 0:
            b[0].times_attacked[t, active(b, i, t), i] = b[0].times_attacked[t, active(b, i, t), i] + landed
    if mv(b, i, C.ohko) != 0 and hp(b, i, t) == 0:
        write(b, i, T.ohko, -1, 0, -1, 0, 0)
    each_update(b, i)
    after_secondary(b, i, t)
    if hp(b, i, t) > 0 and not (mv(b, i, C.sheer) != 0 and has_ability(b, i, u, A.sheerforce)):
        emergency_exit(b, i, t, b[0].hurt_this_turn[t, i] + total)
    return TRUE


@wp.func(inline=False)
def type_step(b: Batch, i: int, t: int) -> bool:
    """``hitStepTypeImmunity``"""
    if not move_immune(b, i, t, mv(b, i, C.type), mv(b, i, C.ignores_immunity)):
        return True
    floats = mv(b, i, C.type) == b[0].ground and (not has_type(b, i, t, b[0].flying) or has_item(b, i, t, I.ringtarget)) and has_ability(b, i, t,
        A.levitate)
    say(b, i, T.immune, t, cause=wp.where(floats and not suppressed(b, i, t, A.levitate), A.levitate, 0))
    return False


@wp.func
def steal_stages(b: Batch, i: int, u: int, t: int):
    """``hitStepStealBoosts``: Spectral Thief"""
    change = Stages()
    for stat in range(7):
        change[stat] = wp.max(b[0].boosts[t, stat, i], 0)
    if not any_stage(change):
        return
    note(b, i, STILL)
    say(b, i, T.taken, t, what=move_effect(b, i), by=u)
    boost(b, i, u, change, u, move_effect(b, i), False)
    for stat in range(7):
        b[0].boosts[t, stat, i] = wp.min(b[0].boosts[t, stat, i], 0)
    write_move(b, i, T.anim, u, mv(b, i, C.row), ref(b, i, t), 0)


@wp.func(inline=False)
def hit_steps_modern(b: Batch, i: int, u: int, t: int) -> int:
    """The steps of ``trySpreadMoveHit`` from Gen 5; from Gen 7 the ``TryHit`` event comes before the immunity to the move's type"""
    row = mv(b, i, C.row)
    if not (row == M.toxic and b[0].gen > 7 and has_type(b, i, u, b[0].poison)):
        if out_of_reach(b, i, u, t):
            missed(b, i, u, t)
            return FALSE
    if b[0].gen < 7:
        if not type_step(b, i, t):
            return FALSE
    answer = try_hit_event(b, i, u, t)
    if answer == CALL:
        return CALL
    if answer != TRUE:
        if answer == FALSE:
            fail(b, i, u)
        elif answer == NOT_FAIL:
            b[0].result[u, i] = NULL
        return FALSE
    if b[0].gen > 6:
        if not type_step(b, i, t):
            return FALSE
    if (mv(b, i, C.powder) != 0 and b[0].gen > 5 and t != u and has_type(b, i, t, b[0].grass)) or not works_on(b, i, u, t):
        say(b, i, T.immune, t)
        return FALSE
    if b[0].gen > 6 and mv(b, i, C.boosted) != 0 and t != u and has_type(b, i, t, b[0].dark) and has_ability(b, i, u, A.prankster):
        inflicts = mv(b, i, C.main_status)
        if inflicts == 0 or b[0].disguise[t, active(b, i, t), i] != 0 or not type_shields(b, i, t, CB + inflicts - 1):
            hint(b, i, HINT.prankster, 0)
        say(b, i, T.immune, t)
        return FALSE
    if not hits_modern(b, i, u, t):
        return FALSE
    if mv(b, i, C.breaks_protect) != 0:
        broke = bool(False)
        for k in range(7):
            broke = remove(b, i, t, GUARDS[k]) or broke
        if b[0].gen > 5 or t != u:
            broke = broke or has(b, i, t, V.craftyshield) or has(b, i, t, V.matblock) or has(b, i, t, V.quickguard) or has(b, i, t, V.wideguard)
            drop(b, i, t, V.craftyshield)
            drop(b, i, t, V.matblock)
            drop(b, i, t, V.quickguard)
            drop(b, i, t, V.wideguard)
        if broke:
            say(b, i, wp.where(row == M.feint, T.active, T.broken), t, what=FX.move + row)
            if b[0].gen > 5:
                drop(b, i, t, V.stall)
    if mv(b, i, C.steals_boosts) != 0:
        steal_stages(b, i, u, t)
    return hit_loop(b, i, u, t)


@wp.func(inline=False)
def hit_steps(b: Batch, i: int, u: int, t: int) -> int:
    """The steps of ``trySpreadMoveHit`` in Gen 4's order"""
    if out_of_reach(b, i, u, t):
        missed(b, i, u, t)
        return FALSE
    if not type_step(b, i, t):
        return FALSE
    if not hits(b, i, u, t):
        if mv(b, i, C.ohko) != 0 and not semi_invulnerable(b, i, t) and b[0].level[u, user_slot(b, i, u), i] < b[0].level[t, active(b, i, t), i]:
            say(b, i, T.immune_ohko, t)
        else:
            missed(b, i, u, t)
        return FALSE
    if not works_on(b, i, u, t):
        say(b, i, T.immune, t)
        return FALSE
    answer = try_hit_event(b, i, u, t)
    if answer == CALL:
        return CALL
    if answer != TRUE:
        return FALSE
    if mv(b, i, C.breaks_protect) != 0:
        if remove(b, i, t, V.protect):
            say(b, i, wp.where(mv(b, i, C.row) == M.feint, T.active, T.broken), t, what=move_effect(b, i))
    return hit_loop(b, i, u, t)


@wp.func
def hits_old(b: Batch, i: int, u: int, t: int) -> int:
    """Gen 3's hits of a move that strikes several times, with their damage in ``mv[total_damage]``: the last hit's result, FALSE if none did"""
    count = int(mv(b, i, C.min_hits))
    most = mv(b, i, C.max_hits)
    if count == 2 and most == 5:
        draw = roll(b, i, 8)
        count = 2 + int(draw > 2) + int(draw > 5) + int(draw > 6)
    elif count != most:
        count += roll(b, i, most - count + 1)
    awake = mv(b, i, C.sleep_usable) != 0
    if mv(b, i, C.caller) >= 0:
        awake = awake or b[0].move[mv(b, i, C.caller), C.sleep_usable] != 0
    landed = int(0)
    total = int(0)
    last = int(0)
    nothing = bool(True)
    for hit in range(1, count + 1):
        if hp(b, i, t) == 0 or (b[0].absent[i] == 0 and (hp(b, i, u) == 0 or (status(b, i, u) == SLP and not awake))):
            break
        set_mv(b, i, C.hit, hit)
        if hit > 1 and mv(b, i, C.multiaccuracy) != 0:
            if not hits(b, i, u, t):
                break
        result = spread_hit(b, i, u, t)
        if result == FALSE:
            break
        nothing = nothing and result == NULL
        last = wp.max(result, 0)
        total += last
        landed += 1
        set_mv(b, i, C.total_damage, total)
        each_update(b, i)
    if landed == 0:
        return FALSE
    say(b, i, T.hitcount, t, value=landed)
    return wp.where(nothing, NULL, last)


@wp.func(inline=False)
def hit_steps_old(b: Batch, i: int, u: int, t: int) -> int:
    """Gen 3's ``tryMoveHit`` after the ``Try`` event"""
    if out_of_reach(b, i, u, t):
        missed(b, i, u, t)
        return FALSE
    immune = move_immune(b, i, t, mv(b, i, C.type), mv(b, i, C.ignores_immunity)) or not works_on(b, i, u, t)
    slot = user_slot(b, i, u)
    if mv(b, i, C.ohko) != 0 and not semi_invulnerable(b, i, t) and b[0].level[u, slot, i] < b[0].level[t, active(b, i, t), i]:
        say(b, i, T.immune_ohko, t)
        return FALSE
    if not hits(b, i, u, t):
        if immune:
            say(b, i, T.immune, t)
        else:
            missed(b, i, u, t)
        return FALSE
    answer = try_hit_event(b, i, u, t)
    if answer == CALL:
        return CALL
    if answer != TRUE:
        if answer == FALSE:
            fail(b, i, u)
        return FALSE
    if immune:
        say(b, i, T.immune, t)
        return FALSE
    result = int(0)
    if mv(b, i, C.max_hits) > 1 or (mv(b, i, C.row) == M.beatup and mv(b, i, C.allies) != 0):
        result = hits_old(b, i, u, t)
        if result == FALSE:
            return FALSE
    else:
        result = spread_hit(b, i, u, t)
        if result == CALL:
            return CALL
        set_mv(b, i, C.total_damage, wp.max(result, 0))
    if mv(b, i, C.total_damage) > 0:
        recoil(b, i, u, mv(b, i, C.total_damage))
    if u != t:
        got_attacked(b, i, t, slot, result)
    if mv(b, i, C.ohko) != 0 and hp(b, i, t) == 0:
        write(b, i, T.ohko, -1, 0, -1, 0, 0)
    if result < 0:
        return wp.where(result == TRUE or result == UNDEF, TRUE, FALSE)
    each_update(b, i)
    return TRUE


@wp.func
def try_hit(b: Batch, i: int, u: int, t: int) -> int:
    """``trySpreadMoveHit`` or ``tryMoveHit``"""
    SPE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if b[0].gen < 3:
        ready = prepare(b, i, u)
        if ready != TRUE:
            if ready == FALSE:
                say(b, i, T.fail, t)
            return FALSE
        if attempt(b, i, u, t) != TRUE:
            return FALSE
        if mv(b, i, C.target) < 2:
            return old_steps(b, i, u, t)
        return old_move_hit(b, i, u, t)
    if b[0].gen == 3:
        ready = prepare(b, i, u)
        if ready != TRUE:
            if ready == FALSE:
                fail(b, i, u)
            return FALSE
        answer = snatched(b, i, u, t)
        if answer != TRUE:
            return answer
        if attempt(b, i, u, t) != TRUE:
            return FALSE
        if mv(b, i, C.target) < 2:
            return hit_steps_old(b, i, u, t)
        result = spread_hit(b, i, u, t)
        return wp.where(truthy(result) or result == 0 or result == CALL, result, FALSE)
    ready = attempt(b, i, u, t)
    if ready == TRUE:
        ready = prepare(b, i, u)
    if ready != TRUE:
        if ready == FALSE:
            fail(b, i, u)
        return wp.where(ready == NOT_FAIL, TRUE, FALSE)
    answer = snatched(b, i, u, t)
    if answer != TRUE:
        return answer
    if mv(b, i, C.target) == 4 and b[0].gen > 4 and mv(b, i, C.reflectable) != 0 and mv(b, i, C.bounced) == 0 and hp(b, i, t) > 0:
        if b[0].gen == 5 or not semi_invulnerable(b, i, t):  # the ``TryHitSide`` event
            bounces = has_ability(b, i, t, A.magicbounce) and not suppressed(b, i, t, A.magicbounce)
            # Magic Bounce is sorted by the plain Speed, Magic Coat by the one with stages and the rest
            if has(b, i, t, V.magiccoat) and not (bounces and b[0].stat[t, SPE, i] > b[0].speed[t, i]):
                return call_move(b, i, mv(b, i, C.row), t, BY_MAGIC_COAT, FROM_FAILURE)
            if bounces:
                return call_move(b, i, mv(b, i, C.row), t, BY_MAGIC_BOUNCE, FROM_FAILURE)
    if mv(b, i, C.target) >= 2:
        result = spread_hit(b, i, u, t)
        if result == NOT_FAIL and b[0].gen > 4:  # Stomping Tantrum does not count it as a failure
            b[0].result[u, i] = NULL
        return wp.where(truthy(result) or result == 0 or result == CALL, result, FALSE)
    if b[0].gen > 4:
        return hit_steps_modern(b, i, u, t)
    return hit_steps(b, i, u, t)


@wp.func
def crash(b: Batch, i: int, u: int, t: int):
    """Jump Kick and High Jump Kick hurt their user when they miss."""
    if b[0].gen > 4:
        damage(b, i, u, wp.max(base_max_hp(b, i, u) // 2, 1), u, move_effect(b, i), False)
        return
    if b[0].gen < 4 and move_immune(b, i, t, b[0].fighting, 0):
        return
    set_mv(b, i, C.crashing, 1)
    amount = get_damage(b, i, u, t, True)
    if b[0].gen < 3:
        damage(b, i, u, wp.max(amount // 8, 1), u, move_effect(b, i), False)
        return
    if amount <= 0:
        amount = max_hp(b, i, t)
    amount = wp.min(wp.max(amount // 2, 1), max_hp(b, i, t) // 2)
    if amount > 0:
        damage(b, i, u, amount, u, move_effect(b, i), False)
    elif hp(b, i, u) > 0:  # the target has 1 HP: no damage, which is told and can use up a draw
        damage_event(b, i, u, u, move_effect(b, i), 0)
        say(b, i, T.damage, u)


@wp.func
def caller_effect(caller: int) -> int:
    """The effect that a move's message names as its cause"""
    if caller >= 0:
        return FX.move + caller
    if caller == BY_QUICK_CLAW:
        return I.quickclaw
    if caller == BY_MAGIC_COAT:
        return V.magiccoat
    if caller == BY_MAGIC_BOUNCE:
        return A.magicbounce
    if caller == BY_DANCER:
        return A.dancer
    if caller == BY_LOCK:
        return V.lockedmove
    if caller == BY_SNATCH:
        return V.snatch
    if caller == BY_PURSUIT:
        return V.pursuit
    return 0


@wp.func
def no_target(b: Batch, i: int, u: int):
    note(b, i, NO_TARGET)
    say(b, i, wp.where(b[0].gen > 4, T.fail, T.notarget), u)


@wp.func
def type_event(b: Batch, i: int, u: int):
    """The ``ModifyType`` event from Gen 6"""
    ability = b[0].ability[u, i] + 0
    if ability == A.normalize or ability == A.aerilate or ability == A.pixilate or ability == A.refrigerate or ability == A.galvanize or ability == A.liquidvoice:
        if not ignores_ability(b, i, u):
            change_move_type(b, i, ability)
    if has(b, i, 0, V.iondeluge):
        touch(b, i, V.iondeluge)
    if (has(b, i, 0, V.iondeluge) and mv(b, i, C.type) == b[0].normal) or (has(b, i, u, V.electrify) and mv(b, i, C.row) != M.struggle):
        set_mv(b, i, C.type, b[0].electric)


@wp.func
def make_max(b: Batch, i: int, u: int):
    """``getActiveMaxMove`` of the move in use"""
    STRONG; IS_MAX  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    base = mv(b, i, C.row)
    category = mv(b, i, C.category)
    priority = mv(b, i, C.priority)
    row = max_move(b, i, u, base, mv(b, i, C.type))
    load_move(b, i, row)
    if category != 2:
        set_mv(b, i, C.category, category)
        if row != M.gmaxdrumsolo and row != M.gmaxfireball and row != M.gmaxhydrosnipe:
            set_mv(b, i, C.power, b[0].z_moves[base, 0])
    set_mv(b, i, C.priority, priority)
    set_mv(b, i, C.powered, STRONG | IS_MAX)
    set_mv(b, i, C.max_of, 1 + base)


@wp.func(inline=False)
def add_z_power(b: Batch, i: int, s: int, row: int):
    """``runZPower`` of a status move"""
    ATK  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    slot = active(b, i, s)
    change = Stages()
    for stat in range(7):
        change[stat] = b[0].z_moves[row, 2 + stat]
    extra = b[0].z_moves[row, 1]
    if extra == 6 and not has_type(b, i, s, b[0].ghost):
        change[ATK] = 1
        extra = 0
    if extra == 0:
        if any_stage(change):
            boost(b, i, s, change, s, FX.z_power, False)
    elif extra == 1 or extra == 6:
        heal(b, i, s, max_hp(b, i, s), s, FX.z_power)
    elif extra == 2:
        if add_slot(b, i, s, V.healreplacement, s) == TRUE:
            b[0].data[s, V.healreplacement - CB, i] = row
            say(b, i, T.active, s, what=V.healreplacement)
    elif extra == 3:
        lift_stages(b, i, s)
        say(b, i, T.restored_z, s)
    else:
        add_volatile(b, i, s, wp.where(extra == 4, V.followme, V.focusenergy), s, FX.z_power)


@wp.func
def make_z(b: Batch, i: int, u: int, called: bool):
    """``getActiveZMove`` of the move in use"""
    IS_Z; STRONG  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    item = held(b, i, u)
    category = mv(b, i, C.category)
    at_user = mv(b, i, C.target) == 1 and not called
    if row + 1 == b[0].item_table[item, IC.z_from]:
        load_move(b, i, b[0].item_table[item, IC.z_move] - 1)
        set_mv(b, i, C.powered, IS_Z | STRONG)
    elif category == 2:
        set_mv(b, i, C.powered, IS_Z | STRONG)
    else:
        priority = mv(b, i, C.priority)
        load_move(b, i, b[0].z_by_type[mv(b, i, C.type)])
        set_mv(b, i, C.power, b[0].z_moves[row, 0])
        set_mv(b, i, C.category, category)
        set_mv(b, i, C.priority, priority)
        set_mv(b, i, C.powered, IS_Z | STRONG)
        if at_user:  # Bide: the attack keeps aiming at the user, whom it cannot hit
            set_mv(b, i, C.target, -1)


@wp.func
def use_one(b: Batch, i: int, chosen: int, u: int, cause: int) -> int:
    """``useMoveInner``: TRUE, FALSE or NULL, or CALL if the move uses another one (then ``finish_call`` ends it)"""
    foe = 1 - u
    caller = int(cause)
    way = b[0].way_now[i] + 0
    b[0].way_now[i] = 0
    kicker = b[0].moving[i] != 0 and mv(b, i, C.ignore_ability) != 0 and caller >= 0
    by_z = b[0].moving[i] != 0 and (mv(b, i, C.powered) & IS_Z) != 0 and caller >= 0
    load_move(b, i, chosen)
    if chosen == M.weatherball and way == Z_WAY:
        modify_type(b, i, u)
        if mv(b, i, C.type) != b[0].normal:
            caller = chosen
    if way == DYNAMAX_WAY and mv(b, i, C.category) != 2:
        set_mv(b, i, C.powered, IS_MAX)
        modify_type(b, i, u)
        type_event(b, i, u)
    kind = mv(b, i, C.type) + 0
    if way == DYNAMAX_WAY:
        make_max(b, i, u)
    if way == Z_WAY or (by_z and mv(b, i, C.category) != 2):
        make_z(b, i, u, way != Z_WAY)
    row = mv(b, i, C.row) + 0
    set_mv(b, i, C.priority, b[0].priority_now[i])
    set_mv(b, i, C.caller, caller)
    set_mv(b, i, C.bounced, int(caller == BY_MAGIC_COAT or caller == BY_MAGIC_BOUNCE))
    if caller == BY_MAGIC_COAT:
        set_mv(b, i, C.boosted, b[0].extra[u, V.magiccoat - CB, i])
    elif caller != BY_MAGIC_BOUNCE:
        set_mv(b, i, C.boosted, b[0].boosted_now[i])
    set_mv(b, i, C.ignore_ability, wp.where(caller >= 0, int(kicker), mv(b, i, C.ignores_ability)))
    target = mv(b, i, C.target)
    t = wp.where((target != 0 and target != 4) or b[0].at_self[i] != 0, u, foe)
    b[0].at_self[i] = 0
    set_active_move(b, i, u, t)
    modify_type(b, i, u)
    b[0].last_used[u, i] = chosen
    modify_code(b, i, u, foe)
    if mv(b, i, C.target) == 1:
        t = u
    allowed = modify_event(b, i, u)
    b[0].last_used_type[u, i] = wp.where(row == chosen, mv(b, i, C.type), kind)
    if not allowed or fainted(b, i, u):
        return FALSE
    is_z = way == Z_WAY and b[0].move[row, C.powered] == 0  # a status move that keeps its name
    if target < 0:  # Helping Hand has nobody to help
        write_move(b, i, wp.where(is_z, T.z_move, T.move), u, row, -1, caller_effect(caller))
        if is_z:
            add_z_power(b, i, u, row)
        elif way == Z_WAY:
            note(b, i, BY_Z)
        no_target(b, i, u)
        return FALSE
    # Mirror Move names the foe as the target, even of a move for the whole field
    write_move(b, i, wp.where(is_z, T.z_move, T.move), u, row, ref(b, i, wp.where(caller == M.mirrormove and target == 2 and b[0].gen > 4, foe, t)),
        caller_effect(caller))
    if way == Z_WAY:
        if mv(b, i, C.category) != 2:
            note(b, i, BY_Z)
        elif is_z:
            add_z_power(b, i, u, row)
    pressure(b, i, u, foe, caller, chosen)
    tried = try_move(b, i, u, t)
    if tried != TRUE:
        return wp.where(b[0].gen < 4, FALSE, tried)
    if row == M.magnitude:
        say(b, i, T.magnitude, u, value=mv(b, i, C.power))
    if b[0].gen != 4 and mv(b, i, C.selfdestruct) == 1:
        faint(b, i, u, u, move_effect(b, i))
    if mv(b, i, C.target) <= 1:
        if t == foe and fainted(b, i, foe) and mv(b, i, C.futuremove) == 0:
            no_target(b, i, u)
            return FALSE
        if b[0].gen == 4 and mv(b, i, C.selfdestruct) == 1:
            faint(b, i, u, u, move_effect(b, i))
    result = try_hit(b, i, u, t)
    if result == CALL:
        return CALL
    if result != FALSE and any_stage(stages_at(b, i, C.after_atk)):
        boost(b, i, u, stages_at(b, i, C.after_atk), u, move_effect(b, i), True)
    if hp(b, i, u) == 0:
        faint(b, i, u, u, move_effect(b, i))
    if result == FALSE:
        before = hp(b, i, u)
        if mv(b, i, C.crash) != 0:
            crash(b, i, u, t)
        elif b[0].gen < 3 and (row == M.outrage or row == M.thrash or row == M.petaldance):
            add_volatile(b, i, u, V.lockedmove, u, move_effect(b, i))
        elif row == M.skydrop:
            if has(b, i, u, V.twoturnmove):
                if b[0].turns[u, V.twoturnmove - CB, i] == 1:
                    stop_charging(b, i, u)
        elif (row == M.steelbeam or row == M.mindblown) and mv(b, i, C.max_hits) == 1:
            damage(b, i, u, (max_hp(b, i, u) + 1) // 2, u, move_effect(b, i), False)
        if t != u and mv(b, i, C.category) != 2:
            emergency_exit(b, i, u, before)
        return FALSE
    if b[0].gen < 3 and status(b, i, u) == FRZ and mv(b, i, C.defrost) != 0:
        cure_status(b, i, u)
    if mv(b, i, C.futuremove) == 0:
        after_self(b, i, u, mv(b, i, C.total_damage))
    return TRUE


@wp.func
def finish_call(b: Batch, i: int, row: int, u: int):
    """What is left of a move whose ``onHit`` used another move: the end of its hit loop and of ``useMoveInner``"""
    if b[0].gen > 3:
        each_update(b, i)
        faint_messages(b, i, False, hp(b, i, u) == 0)
        each_update(b, i)
    if b[0].gen == 4:  # later only Color Change, which a status move does not trigger
        after_secondary(b, i, u)
    if hp(b, i, u) == 0:
        faint(b, i, u, u, FX.move + row)
    if b[0].gen < 5:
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
def after_move(b: Batch, i: int, u: int, t: int):
    """``AfterMove`` of a move aimed at ``t``: the move's own, then Choice items, White Herb and Charge"""
    CB  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    row = mv(b, i, C.row)
    if b[0].gen < 5 and (row == M.healingwish or row == M.lunardance):
        b[0].switch_flag[u, i] = 1
    elif row == M.spitup:
        end_stockpile(b, i, u)
    elif row == M.beakblast:
        drop(b, i, u, V.beakblast)
    elif row == M.rollout or row == M.iceball:
        rolling = wp.where(row == M.rollout, V.rollout, V.iceball)
        missed = b[0].extra[u, rolling - CB, i] + 0
        if has(b, i, u, rolling) and data(b, i, u, rolling) == 5 and missed > 0:
            if truthy(add_volatile(b, i, u, V.rolloutstorage, u, FX.move + row)):
                set_data(b, i, u, V.rolloutstorage, 5 - missed)
        if b[0].gen < 3:
            return
    elif row == M.sparklingaria:
        cools = has(b, i, 1 - u, V.sparklingaria) and hp(b, i, u) > 0
        drop(b, i, 1 - u, V.sparklingaria)
        if cools and hp(b, i, 1 - u) > 0 and status(b, i, 1 - u) == BRN:
            cure_status(b, i, 1 - u)
    h = collect(b, i, EV.AfterMove, u, t)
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
        elif effect == I.ejectpack:
            eject(b, i, s)
        elif effect == I.mirrorherb:
            reflect_gains(b, i, s, u)
        elif effect == V.charge:
            if row != M.charge and (b[0].gen < 9 or mv(b, i, C.type) == b[0].electric):
                remove(b, i, u, V.charge)
        elif effect == V.lockedmove:
            if b[0].turns[u, V.lockedmove - CB, i] == 1 and hp(b, i, u) > 0:
                tired = b[0].extra[u, V.lockedmove - CB, i] <= 1
                drop(b, i, u, V.lockedmove)
                if tired:
                    add_volatile(b, i, u, V.confusion, u, V.lockedmove)
        elif effect == A.opportunist:
            copy_gains(b, i, s)
        elif effect < CB and b[0].gen < 5:
            add_volatile(b, i, u, V.choicelock, u, effect)


@wp.func(inline=False)
def run_move_once(b: Batch, i: int, u: int, chosen: int, caller: int, external: bool) -> int:
    """``runMove`` but for its end. 0 if the Pokemon could not move, 1 if it did, 2 if it danced. A move is ``external`` if Dancer copies it."""
    t = 1 - u
    row = int(chosen)
    way = int(0)
    if not external:
        way = b[0].way[u, i]
        b[0].way[u, i] = 0
    b[0].move_actions[u, i] = b[0].move_actions[u, i] + 1
    if has(b, i, u, V.encore) and row != M.struggle and row >= 0 and not external and way == 0:
        row = data(b, i, u, V.encore) + 0
    base = row + 0
    load_move(b, i, row)
    if way == Z_WAY:
        make_z(b, i, u, False)
        row = mv(b, i, C.row)
    elif way == DYNAMAX_WAY:
        make_max(b, i, u)
        row = mv(b, i, C.row)
    aimed = mv(b, i, C.target)
    if aimed != 0 and aimed != 4:  # at the user, its side or the whole field
        t = u
    locked = locked_move(b, i, u) != -1
    # Metronome, aimed at its user, called Petal Dance: with Stalwart it goes on at that target
    at_self = not external and locked and b[0].last_at_self[u, i] != 0 and row != M.rollout and row != M.iceball and not has(b, i, u,
        V.twoturnmove) and (
        has_ability(b, i, u, A.stalwart) or has_ability(b, i, u, A.propellertail))
    if way == DYNAMAX_WAY and b[0].move[base, C.target] == 1 and (has_ability(b, i, u, A.stalwart) or has_ability(b, i, u, A.propellertail)):
        at_self = True  # as a Max Move, too, Bide goes on at its user
    if at_self:
        t = u
    set_active_move(b, i, u, t)
    result = before_move(b, i, u, t)
    if result != TRUE:
        move_aborted(b, i, u, t)
        clear_active_move(b, i, True)
        b[0].result[u, i] = result
        return 0
    if row == M.bide and has(b, i, u, V.bide):
        clear_active_move(b, i, True)
        b[0].result[u, i] = FALSE
        return 0
    if row == M.focuspunch and b[0].gen > 4 and has(b, i, u, V.focuspunch) and data(b, i, u, V.focuspunch) != 0:
        say(b, i, T.cant, u, what=V.focuspunch, value=row)
        clear_active_move(b, i, True)
        b[0].result[u, i] = FALSE
        return 0
    if mv(b, i, C.cantusetwice) != 0 and b[0].last_move[u, i] == row:
        add_volatile(b, i, u, V.cantusetwice, u, 0)
    source = int(caller)
    free = external and not has(b, i, u, V.lockedmove)
    if external:
        source = BY_DANCER
    elif locked_move(b, i, u) == -1:
        if deduct_pp(b, i, u, base, 1) == 0 and row != M.struggle:
            say(b, i, T.cant, u, value=row)
            clear_active_move(b, i, True)
            b[0].result[u, i] = FALSE
            return 0
    else:
        source = BY_LOCK
    if not external:
        b[0].last_move[u, i] = wp.where(way == DYNAMAX_WAY, base, row)
        b[0].last_powered[u, i] = mv(b, i, C.powered)
        if not locked:
            b[0].last_at_self[u, i] = int(t == u)
    b[0].at_self[i] = int(at_self)
    if way == Z_WAY:
        drop_disguise(b, i, u)
        say(b, i, T.zpower, u)
        b[0].z_used[u, i] = 1
    b[0].way_now[i] = way
    result = use_move(b, i, base, u, source)
    b[0].last_success[i] = wp.where(result == TRUE, mv(b, i, C.row), -1)
    breaks = mv(b, i, C.ignore_ability) + 0
    after_move(b, i, u, t)
    if mv(b, i, C.cantusetwice) != 0:
        if remove(b, i, u, V.cantusetwice):
            hint(b, i, HINT.again, move_effect(b, i))
    if free:
        drop(b, i, u, V.lockedmove)
    if b[0].gen > 4:
        return wp.where(result == TRUE and mv(b, i, C.dance) != 0, 2, 1)
    faint_messages(b, i, False, True)
    check_win(b, i)
    load_move(b, i, row)
    set_mv(b, i, C.ignore_ability, breaks)  # Mold Breaker still counts when the target is dragged out
    b[0].moving[i] = 1
    return 1


@wp.func(inline=False)
def run_move_2(b: Batch, i: int, u: int, chosen: int, caller: int):
    """``runMove`` of Gen 2. A drag puts off its ``AfterMoveSelf`` event until the new foe is in: see ``finish_action``."""
    t = 1 - u
    row = int(chosen)
    if has(b, i, u, V.encore) and row != M.struggle and row >= 0 and caller == -1:
        row = data(b, i, u, V.encore) + 0
    load_move(b, i, row)
    aimed = mv(b, i, C.target)
    if aimed != 0 and aimed != 4:
        t = u
    b[0].aimed_at[i] = wp.where(t == u, -1, ref(b, i, t))
    set_active_move(b, i, u, t)
    if before_move(b, i, u, t) != TRUE:
        move_aborted(b, i, u, t)
        clear_active_move(b, i, True)
        after_move_self(b, i, u, b[0].aimed_at[i] + 0)
        return
    if row == M.bide and has(b, i, u, V.bide):
        clear_active_move(b, i, True)
        return
    if locked_move(b, i, u) == -1 and not has(b, i, u, V.bide):
        if deduct_pp(b, i, u, row, 1) == 0 and row != M.struggle:
            say(b, i, T.cant, u, value=row)
            clear_active_move(b, i, True)
            return
    calls = row == M.metronome or row == M.mimic or row == M.mirrormove or row == M.sketch or row == M.sleeptalk or row == M.transform
    b[0].last_move[u, i] = wp.where(calls, -1, row)
    b[0].last_encore[u, i] = b[0].last_move[u, i]
    b[0].last_powered[u, i] = 0
    use_move(b, i, row, u, caller)
    if row == M.rollout:
        after_move(b, i, u, t)
    foe = 1 - u
    if row >= 0 and b[0].force_switch[foe, i] == 0 and hp(b, i, foe) > 0:
        if b[0].move[row, C.self_switch] == 0:
            after_move_self(b, i, u, b[0].aimed_at[i] + 0)


@wp.func(inline=False)
def run_move(b: Batch, i: int, u: int, chosen: int, caller: int):
    """``runMove``, and Dancer's copy of a dance"""
    if b[0].gen == 1:
        run_move_1(b, i, u, chosen)
        return
    if b[0].gen < 3:
        run_move_2(b, i, u, chosen, caller)
        return
    done = run_move_once(b, i, u, chosen, caller, False)
    if done == 0 or b[0].gen < 5:
        return
    foe = 1 - u
    if done == 2 and has_ability(b, i, foe, A.dancer) and not semi_invulnerable(b, i, foe):
        row = mv(b, i, C.row) + 0
        faint_messages(b, i, False, True)
        if b[0].ended[i] == 0 and not fainted(b, i, foe):
            say(b, i, T.active, foe, what=A.dancer)
            b[0].external_now[i] = 1
            run_move_once(b, i, foe, row, 0, True)
            b[0].external_now[i] = 0
    faint_messages(b, i, False, True)
    check_win(b, i)


@wp.func
def land_modern(b: Batch, i: int, u: int, t: int, row: int, slot: int):
    """From Gen 5 the damage is worked out as the move lands"""
    load_move(b, i, row)
    set_mv(b, i, C.ignores_immunity, 0)
    set_mv(b, i, C.ignore_ability, 0)
    b[0].absent[i] = 0
    if active(b, i, u) != slot or b[0].in_play[u, i] == 0:
        b[0].absent[i] = 1 + slot
    here = b[0].absent[i] == 0
    if here and b[0].gen > 5:
        set_mv(b, i, C.infiltrates, int(has_ability(b, i, u, A.infiltrator)))
        if has_ability(b, i, u, A.normalize):
            set_mv(b, i, C.type, b[0].normal)
    set_active_move(b, i, u, t)
    if snatched(b, i, u, t) == TRUE:
        hit_steps_modern(b, i, u, t)
    if here and has_item(b, i, u, I.lifeorb):
        damage(b, i, u, base_max_hp(b, i, u) // 10, u, I.lifeorb, False)
    b[0].absent[i] = 0
    b[0].moving[i] = 0
    check_win(b, i)


@wp.func
def future_hit(b: Batch, i: int, t: int):
    """The End of ``futuremove``: Future Sight and Doom Desire land, even if their user has left."""
    u = 1 - t
    row = b[0].extra[t, V.futuremove - CB, i] + 0
    amount = data(b, i, t, V.futuremove) + 0
    slot = b[0].by[t, V.futuremove - CB, i] + 0
    drop(b, i, t, V.futuremove)
    if fainted(b, i, t):
        hint(b, i, HINT.future, FX.move + row)
        return
    say(b, i, T.future_end, t, what=FX.move + row)
    if hp(b, i, t) > 0:
        drop(b, i, t, V.protect)
        drop(b, i, t, V.endure)
    if b[0].gen > 4:
        land_modern(b, i, u, t, row, slot)
        return
    load_move(b, i, -1)
    set_mv(b, i, C.row, row)
    set_mv(b, i, C.category, int(b[0].gen > 3 or row == M.futuresight))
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


@wp.func(inline=False)
def terastallize(b: Batch, i: int, s: int):
    """``terastallize``"""
    slot = active(b, i, s)
    kind = b[0].tera_type[s, slot, i]
    number = b[0].species_table[b[0].forme[s, i], 0]
    shown = 0
    if b[0].disguise[s, slot, i] != 0:
        shown = b[0].species_table[b[0].species[s, b[0].disguise[s, slot, i] - 1, i], 0]
    if number == 1017 and kind != b[0].fire and kind != b[0].grass and kind != b[0].rock and kind != b[0].water and (shown == 0 or shown == 1017):
        hint(b, i, HINT.ogerpon, 0)
        return
    if shown == 1017 or shown == 1024:
        drop_disguise(b, i, s)
    say(b, i, T.tera, s, value=kind)
    b[0].tera[s, i] = 1 + slot
    b[0].tera_used[s, i] = 1
    see_tera(b, i, s)
    b[0].extra_type[s, i] = 0
    now = b[0].forme[s, i] + 0
    into = int(-1)
    if number == 1017:
        into = S.ogerpontealtera
        if now == S.ogerponwellspring or now == S.ogerponwellspringtera:
            into = S.ogerponwellspringtera
        elif now == S.ogerponhearthflame or now == S.ogerponhearthflametera:
            into = S.ogerponhearthflametera
        elif now == S.ogerponcornerstone or now == S.ogerponcornerstonetera:
            into = S.ogerponcornerstonetera
    elif now == S.terapagosterastal:
        into = S.terapagosstellar
    if into >= 0:
        settle_forme(b, i, s, into, REGRESSES)
        if b[0].ability_table[b[0].ability[s, i], AC.cantsuppress] == 0:
            leave_ability(b, i, s)
            first_ability(b, i, s)
            start_ability(b, i, s)
        else:
            b[0].base_ability[s, slot, i] = b[0].species_table[into, 10]
    if number == 877 and b[0].transformed[s, i] == 0 and now != b[0].species[s, slot, i]:
        b[0].species[s, slot, i] = now
        b[0].marks[s, slot, i] = b[0].marks[s, slot, i] | REGRESSES
    h = collect(b, i, EV.AfterTerastallization, s, -1)
    if h.n > 1:
        h = sort(b, i, h)
    for k in range(h.n):
        effect = effect_of(h, k)
        holder = holder_of(h, k)
        if skipped(b, i, effect, holder):
            continue
        if effect == A.opportunist:
            copy_gains(b, i, holder)
        elif effect == I.mirrorherb:
            reflect_gains(b, i, holder, s)
        elif effect == A.teraformzero:
            if b[0].species[s, slot, i] == S.terapagosstellar and (b[0].weather[i] != 0 or b[0].terrain[i] != 0):
                say(b, i, T.ability, s, what=effect)
                if b[0].weather[i] != 0:
                    clear_weather(b, i)
                clear_terrain(b, i)


@wp.func(inline=False)
def mega_evolve(b: Batch, i: int, s: int):
    """``runMegaEvo``"""
    slot = active(b, i, s)
    into = b[0].can_mega[s, slot, i] + 0
    if into == 0:
        return
    settle_forme(b, i, s, into, REGRESSES)
    hidden = b[0].disguise[s, slot, i] + 0
    shown = b[0].base_species[into]
    if hidden != 0:
        shown = b[0].species[s, hidden - 1, i]
    stone = b[0].item[s, slot, i] + 0
    if into == S.rayquazamega:
        stone = 0
    say(b, i, T.mega, s, what=stone, value=shown)
    b[0].result[s, i] = TRUE  # counts as an action for Truant
    if hidden == 0:  # else the ability is gone already, so that Illusion does not end
        leave_ability(b, i, s)
    first_ability(b, i, s)
    start_ability(b, i, s)
    for k in range(TEAM):
        b[0].can_mega[s, k, i] = 0
    h = collect(b, i, EV.AfterMega, s, -1)
    if h.n > 1:
        h = sort(b, i, h)
    for k in range(h.n):
        effect = effect_of(h, k)
        holder = holder_of(h, k)
        if skipped(b, i, effect, holder):
            continue
        if effect == I.whiteherb:
            white_herb(b, i, holder, False)
        elif effect == I.ejectpack:
            eject(b, i, holder)
        elif effect == A.opportunist:
            copy_gains(b, i, holder)
        elif effect == I.mirrorherb:
            reflect_gains(b, i, holder, s)


@wp.func
def pursue(b: Batch, i: int, u: int) -> bool:
    """Pursuit's ``onFoeBeforeSwitchOut``: strike the Pokemon that is leaving"""
    if b[0].gen > 4:
        if hp(b, i, u) == 0 or (has(b, i, u, V.encore) and data(b, i, u, V.encore) != M.pursuit):
            return False
        if not cancel_move(b, i, u):
            return False
        for k in range(b[0].queue_length[i]):
            if (b[0].queue[0, k, i] == TERASTALLIZE or b[0].queue[0, k, i] == MEGA_EVOLVE) and b[0].queue[3, k, i] == u:
                if b[0].queue[0, k, i] == TERASTALLIZE:
                    terastallize(b, i, u)
                else:
                    mega_evolve(b, i, u)
                remove_action(b, i, k)
                break
        if hp(b, i, 1 - u) > 0:
            drop(b, i, 1 - u, V.destinybond)
        run_move(b, i, u, M.pursuit, M.pursuit)
        return True
    if b[0].gen < 3:
        if hp(b, i, u) == 0 or (has(b, i, u, V.encore) and data(b, i, u, V.encore) != M.pursuit):
            return False
        if not cancel_move(b, i, u):
            return False
        slower = b[0].speed[u, i] < b[0].speed[1 - u, i]
        if b[0].speed[u, i] == b[0].speed[1 - u, i]:
            slower = roll(b, i, 2) < 1
        if slower and hp(b, i, 1 - u) > 0:
            drop(b, i, 1 - u, V.destinybond)
        run_move(b, i, u, M.pursuit, BY_PURSUIT)
        return True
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
    b[0].last_powered[u, i] = 0
    result = use_move(b, i, M.pursuit, u, BY_PURSUIT)
    if result == TRUE and b[0].item_table[held(b, i, u), IC.choice] != 0:
        add_volatile(b, i, u, V.choicelock, u, FX.move + M.pursuit)
    return True
