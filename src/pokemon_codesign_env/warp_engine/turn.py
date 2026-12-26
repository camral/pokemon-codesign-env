"""The turn: the queue of actions, switching, the end-of-turn event, what a side may choose, and playing on until the next choice."""

import warp as wp

from .effects import *  # noqa: F403
from .events import *  # noqa: F403
from .hits import BY_QUICK_CLAW, cancel_move, drags_out
from .moves import *  # noqa: F403
from .state import *  # noqa: F403
from .tables import EV, PREFIXES

WAIT, MOVE, SWITCH = 0, 1, 2  # what a side is asked for
TERA = 22  # the first of the four choices that Terastallize and move, numbered as poke-env does
MAX_TURNS = 1000
NO_ACTION = -1
LATE = 64


# Switching


@wp.func
def compare(a: Action, c: Action) -> int:
    """``comparePriority``: negative if ``a`` goes first"""
    if a[0] != c[0]:
        order = wp.where(a[0] == CUSTAP, USE_MOVE, a[0])
        other = wp.where(c[0] == CUSTAP, USE_MOVE, c[0])
        if order != other:
            return order - other
    if a[1] != c[1]:
        return c[1] - a[1]
    return c[2] - a[2]


@wp.func(inline=False)
def insert_action(b: Batch, i: int, a: Action):
    """``insertChoice``: among equals the place is drawn"""
    n = b[0].queue_length[i]
    first = int(-1)
    last = int(-1)
    for k in range(n):
        order = compare(a, queued(b, i, k))
        if order <= 0 and first < 0:
            first = k
        if order < 0:
            last = k
            break
    place = int(n)
    if first >= 0:
        if last < 0:
            last = n
        place = first
        if first != last:
            place = first + roll(b, i, last + 1 - first)
    if n >= QUEUE:
        b[0].problem[i] = 4
        return
    for k in range(n, place, -1):
        place_action(b, i, k, queued(b, i, k - 1))
    place_action(b, i, place, a)
    b[0].queue_length[i] = n + 1


@wp.func(inline=False)
def before_switch_out(b: Batch, i: int, s: int):
    """The ``BeforeSwitchOut`` event: Pursuit"""
    foe = 1 - s
    if hp(b, i, foe) > 0 and has(b, i, foe, V.pursuit):
        pursue(b, i, foe)
    end_dynamax(b, i, s)


@wp.func
def entry_hazard(b: Batch, i: int, s: int, hazard: int):
    PSN; TOX  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    full = max_hp(b, i, s)
    booted = has_item(b, i, s, I.heavydutyboots)
    if booted and hazard != V.toxicspikes:
        return
    if hazard == V.stealthrock or hazard == V.gmaxsteelsurge:
        times = effectiveness(b, i, s, wp.where(hazard == V.stealthrock, b[0].rock, b[0].steel))
        damage(b, i, s, wp.where(times >= 0, (full << wp.max(times, 0)) // 8, full // (8 << wp.max(-times, 0))), -1, hazard, False)
        return
    if not grounded(b, i, s, False):
        return
    layers = data(b, i, s, hazard)
    if hazard == V.stickyweb:
        say(b, i, T.active, s, what=FX.move + M.stickyweb)
        # Until Gen 8 it comes from whoever laid it, which can be the Pokemon itself after Court Change or a bounce
        source = wp.where(b[0].gen < 9 and b[0].by[s, V.stickyweb - CB, i] == 16 * s + active(b, i, s), s, 1 - s)
        boost_one(b, i, s, SPE, -1, source, FX.move + M.stickyweb)
    elif hazard == V.spikes:
        damage(b, i, s, wp.where(layers == 1, 3, wp.where(layers == 2, 4, 6)) * full // 24, -1, hazard, False)
    elif has_type(b, i, s, b[0].poison):
        drop(b, i, s, V.toxicspikes)
        say(b, i, T.spikes_absorbed, s)
    elif b[0].gen > 4:
        if not booted and not has_type(b, i, s, b[0].steel):
            try_status(b, i, s, wp.where(layers >= 2, TOX, PSN), 1 - s, hazard)
    elif not (has(b, i, s, V.substitute) or has_type(b, i, s, b[0].steel) or has_ability(b, i, s, A.magicguard)):
        try_status(b, i, s, wp.where(layers >= 2, TOX, PSN), 1 - s, hazard)


@wp.func
def heal_wishes(b: Batch, i: int, s: int):
    """Healing Wish and Lunar Dance heal whoever comes in"""
    slot = active(b, i, s)
    first = V.healingwish
    second = V.lunardance
    if has(b, i, s, V.lunardance) and b[0].on[s, V.lunardance - CB, i] < b[0].on[s, V.healingwish - CB, i]:
        first = V.lunardance
        second = V.healingwish
    if has(b, i, s, V.healreplacement) and hp(b, i, s) > 0:  # by a Z-Move; it heals the same, and the others after it only cure
        heal_plain(b, i, s, max_hp(b, i, s), V.healreplacement)
        say(b, i, T.replaced, s, value=b[0].data[s, V.healreplacement - CB, i])
        drop(b, i, s, V.healreplacement)
    for turn in range(2):
        wish = wp.where(turn == 0, first, second)
        if has(b, i, s, wish):
            if b[0].gen > 4:
                if hp(b, i, s) == 0:
                    continue
                needed = hp(b, i, s) < max_hp(b, i, s) or status(b, i, s) != 0
                for k in range(MOVES):
                    if wish == V.lunardance and b[0].slot_move[s, k, i] >= 0:
                        needed = needed or b[0].slot_pp[s, k, i] < most_pp(b, i, s, k)
                if b[0].gen > 7 and not needed:
                    continue
            if hp(b, i, s) > 0:
                heal_plain(b, i, s, max_hp(b, i, s), wish)
                b[0].status[s, slot, i] = 0
                if wish == V.lunardance:
                    for k in range(MOVES):
                        if b[0].slot_move[s, k, i] >= 0:
                            set_pp(b, i, s, k, most_pp(b, i, s, k))
                say(b, i, T.wished, s, what=wish)
                drop(b, i, s, wish)
                if b[0].gen < 5:
                    b[0].last_move[s, i] = b[0].battle_last_move[i]
            else:
                b[0].switch_flag[s, i] = 1


@wp.func
def sort_entry(b: Batch, i: int, s: int):
    """A bad poisoning carried over from the last battle has no place in the order of effects, and so ties with Arceus' change of forme"""
    slot = active(b, i, s)
    if b[0].species_table[b[0].species[s, slot, i], 0] == 493 and b[0].status[s, slot, i] == TOX and b[0].carried[s, slot, i] != 0:
        roll(b, i, 2)


@wp.func
def lay_hazards(b: Batch, i: int, s: int):
    """Hazards in the order they were laid"""
    done = int(0)
    for turn in range(5):
        hazard = int(0)
        oldest = int(1 << 30)
        for k in range(5):
            c = wp.where(k == 0, V.spikes, wp.where(k == 1, V.stealthrock, wp.where(k == 2, V.toxicspikes,
                wp.where(k == 3, V.stickyweb, V.gmaxsteelsurge))))
            since = b[0].on[s, c - CB, i]
            if since > done and since < oldest:
                oldest = since
                hazard = c
        if hazard == 0 or (hp(b, i, s) == 0 and b[0].gen > 4):  # in Gen 4 a Poison type that Spikes felled still absorbs Toxic Spikes
            return
        done = oldest
        entry_hazard(b, i, s, hazard)
        if b[0].gen > 4:
            faint_messages(b, i, False, True)
            if b[0].ended[i] != 0:
                return


@wp.func
def entry_priority(b: Batch, prefix: int, effect: int) -> int:
    """The priority of an ability's or item's ``SwitchIn`` handler, or 99 if it has none"""
    row = b[0].hook[EV.SwitchIn * PREFIXES + prefix, effect]
    if row == 0:
        return 99
    return b[0].spec[row, 1]


@wp.func
def revert_primal(b: Batch, i: int, s: int, item: int):
    """Blue Orb and Red Orb"""
    slot = active(b, i, s)
    species = b[0].species[s, slot, i] + 0
    if not ((item == I.blueorb and species == S.kyogre) or (item == I.redorb and species == S.groudon)) or b[0].transformed[s, i] != 0:
        return
    settle_forme(b, i, s, wp.where(species == S.kyogre, S.kyogreprimal, S.groudonprimal), REGRESSES)
    if b[0].disguise[s, slot, i] != 0:  # Illusion no longer ends
        write(b, i, T.primal, 16 * s + b[0].disguise[s, slot, i] - 1, item, -1, 0, 0)
    else:
        say(b, i, T.primal, s, what=item)
        leave_ability(b, i, s)
    first_ability(b, i, s)
    start_ability(b, i, s)


@wp.func(inline=False)
def run_switch_modern(b: Batch, i: int, side: int):
    """``runSwitch`` from Gen 5: all that the ``SwitchIn`` event does for the Pokemon of ``side``, and for the other one if its entry comes next in
    the queue. The faster Pokemon goes first within each priority."""
    first = bool(side == 0)
    second = bool(side == 1)
    if b[0].queue_length[i] > 0:
        other = queued(b, i, 0)
        if other[0] == RUN_SWITCH:
            first = first or other[3] == 0
            second = second or other[3] == 1
            remove_action(b, i, 0)
    lead = wp.where(b[0].speed[0, i] > b[0].speed[1, i], 0, 1)
    if b[0].speed[0, i] == b[0].speed[1, i]:
        lead = roll(b, i, 2)
    abilities = wp.vec2i(b[0].ability[0, i], b[0].ability[1, i])
    items = wp.vec2i(held(b, i, 0), held(b, i, 1))
    orders = wp.vec2i(b[0].item_order[0, i], b[0].item_order[1, i])
    for step in range(7):
        priority = 2 - step
        for k in range(2):
            s = wp.where(k == 0, lead, 1 - lead)
            entered = wp.where(s == 0, first, second)
            if entered and priority == 0:
                if status(b, i, s) == TOX:
                    b[0].status_time[s, active(b, i, s), i] = 0
                elif status(b, i, s) == SLP and b[0].gen == 5:
                    b[0].status_time[s, active(b, i, s), i] = b[0].sleep_time[s, active(b, i, s), i]
                # A Pokemon dragged in after the battle has ended still does the first thing on its list
                last = status(b, i, s) == TOX or (status(b, i, s) == SLP and b[0].gen == 5) or has(b, i, s, V.healingwish) or has(b, i, s,
                    V.lunardance)
                last = last or has(b, i, s, V.spikes) or has(b, i, s, V.toxicspikes) or has(b, i, s, V.stealthrock) or has(b, i, s,
                    V.stickyweb) or has(b, i, s, V.gmaxsteelsurge)
                heal_wishes(b, i, s)
                lay_hazards(b, i, s)
                if b[0].ended[i] != 0 and last:
                    return
            ability = abilities[s]
            if entered and hp(b, i, s) > 0 and entry_priority(b, ON, ability) == priority and b[0].ability[s, i] == ability:
                if not suppressed(b, i, s, ability):
                    if (ability == A.airlock or ability == A.cloudnine) and not ignores_ability(b, i, s):
                        say(b, i, T.ability, s, what=ability)
                    start_ability(b, i, s)
                    if ability == A.terashift and base_number(b, i, s) == 1024 and b[0].forme[s, i] != S.terapagosterastal:
                        say(b, i, T.active, s, what=ability)
                        settle_forme(b, i, s, S.terapagosterastal, 0)
                        first_ability(b, i, s)
                    if ability == A.zerotohero and b[0].forme[s, i] == S.palafinhero:
                        if (b[0].marks[s, active(b, i, s), i] & HERO_TOLD) == 0:
                            say(b, i, T.active, s, what=ability)
                            b[0].marks[s, active(b, i, s), i] = b[0].marks[s, active(b, i, s), i] | HERO_TOLD
                    if ability == A.neutralizinggas and not ignores_ability(b, i, s):
                        spread_gas(b, i, s)
                    if ability == A.imposter and not ignores_ability(b, i, s):
                        transform(b, i, s, 1 - s, ability)
                    faint_messages(b, i, False, True)
                    if b[0].ended[i] != 0:
                        return
            if priority == -3:
                copy_gains(b, i, s)
            item = items[s]
            if hp(b, i, s) == 0 or held(b, i, s) != item or b[0].item_order[s, i] != orders[s] or ignores_item(b, i, s):
                continue
            if entered and entry_priority(b, ON, item) == priority:
                start_item(b, i, s)
                revert_primal(b, i, s, item)
            if entry_priority(b, ANY, item) == priority:
                if item == I.whiteherb:
                    white_herb(b, i, s, False)
                elif item == I.ejectpack:
                    eject(b, i, s)
                elif item == I.mirrorherb:
                    reflect_gains(b, i, s, s)


@wp.func
def loaf(b: Batch, i: int, s: int, loafs: bool):
    """Truant in Gen 3: whether the Pokemon loafs around this turn"""
    slot = active(b, i, s)
    b[0].marks[s, slot, i] = (b[0].marks[s, slot, i] & ~LOAFS) | wp.where(loafs, LOAFS, 0)
    if loafs:
        add_volatile(b, i, s, V.truant, s, A.truant)
    else:
        drop(b, i, s, V.truant)


@wp.func
def settle_in(b: Batch, i: int, s: int, dragged: bool):
    """What a Pokemon of Gens 1 and 2 suffers as it comes in: a bad poisoning is now a plain one, and poison and burns hurt at once"""
    BRN; PSN; TOX; CB  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if status(b, i, s) == TOX:
        b[0].status[s, active(b, i, s), i] = PSN
        say(b, i, T.status_silent, s)
    for side in range(2):
        b[0].last_move[side, i] = -1
    ill = status(b, i, s) + 0
    foe = 1 - s
    if b[0].gen == 1:
        b[0].selected_slot[s, i] = 0
        if has(b, i, foe, V.partialtrappinglock) and b[0].slot_move[foe, b[0].selected_slot[foe, i], i] == M.metronome:
            b[0].selected[foe, i] = M.metronome
            b[0].enemy_selected[foe, i] = M.metronome
            change_action(b, i, foe, M.metronome)
    if (ill != BRN and ill != PSN) or dragged or b[0].fainted_now[s, i] != 0:
        return
    if b[0].gen == 1:
        damage(b, i, s, wp.max(max_hp(b, i, s) // 16, 1), -1, CB + ill - 1, False)
        if has(b, i, s, V.residualdmg):
            set_data(b, i, s, V.residualdmg, data(b, i, s, V.residualdmg) + 1)
        return
    if has(b, i, s, V.residualdmg):
        times = data(b, i, s, V.residualdmg) + 0
        damage(b, i, s, wp.max(max_hp(b, i, s) // 16 * times, 1), -1, CB + ill - 1, False)
        hint_once(b, i, 1, HINT.toxic)
        set_data(b, i, s, V.residualdmg, times + 1)
    else:
        damage(b, i, s, wp.max(max_hp(b, i, s) // 8, 1), -1, CB + ill - 1, False)


@wp.func
def run_switch(b: Batch, i: int, s: int, dragged: bool):
    """``runSwitch``: hazards, the ``SwitchIn`` event, then the ability and the item start"""
    slot = active(b, i, s)
    arceus = b[0].species_table[b[0].species[s, slot, i], 0] == 493
    if arceus and b[0].ability[s, i] != A.multitype:
        b[0].types[s, 0, i] = b[0].normal
        b[0].types[s, 1, i] = b[0].no_type
    lay_hazards(b, i, s)
    if status(b, i, s) == TOX:
        b[0].status_time[s, slot, i] = 0
    if b[0].gen < 3:
        settle_in(b, i, s, dragged)
    if b[0].gen == 3:
        if status(b, i, s) == SLP:
            b[0].status_time[s, slot, i] = b[0].status_time[s, slot, i] + b[0].sleep_time[s, slot, i]
            b[0].sleep_time[s, slot, i] = 0
        if has_ability(b, i, s, A.truant):
            loaf(b, i, s, b[0].turn[i] != 0)
    if arceus and b[0].ability[s, i] == A.multitype:
        shape = S.arceus + 0
        if held(b, i, s) != 0:
            shape = b[0].plate_forme[b[0].item_table[held(b, i, s), IC.plate]]
        if shape != b[0].forme[s, i]:
            set_forme(b, i, s, shape)
            say(b, i, T.forme, s, value=shape)
    heal_wishes(b, i, s)
    for k in range(2):
        if hp(b, i, k) > 0:
            white_herb(b, i, k, True)
    if hp(b, i, s) == 0:
        return
    start_ability(b, i, s)
    start_item(b, i, s)
    if hp(b, i, 1 - s) > 0 and b[0].gen == 4:
        drop(b, i, 1 - s, V.substitutebroken)


@wp.func
def put_on_disguise(b: Batch, i: int, s: int) -> int:
    """Illusion takes the looks of the last healthy Pokemon on the bench. The species that the players see"""
    slot = active(b, i, s)
    if has_ability(b, i, s, A.illusion):
        b[0].disguise[s, slot, i] = 0
        for position in range(1, b[0].size[s, i]):
            other = b[0].order[s, position, i]
            if b[0].fainted[s, other, i] == 0:
                number = b[0].species_table[b[0].species[s, other, i], 0]
                b[0].disguise[s, slot, i] = wp.where(tera_of(b, i, s) != 0 and (number == 1017 or number == 1024), 0, 1 + other)
    if b[0].disguise[s, slot, i] != 0:
        slot = b[0].disguise[s, slot, i] - 1
    return b[0].species[s, slot, i]


@wp.func
def count_of_old(b: Batch, i: int, s: int, passed: bool):
    """In Gen 2 the count of a bad poisoning from the battle before began on the bench, and waits there even if the poison is healed"""
    TOX  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    slot = active(b, i, s)
    if b[0].gen < 3 and b[0].carried[s, slot, i] != 0:
        if b[0].start_status[s, slot, i] == TOX and not passed:
            put(b, i, s, V.residualdmg, 0)
        b[0].carried[s, slot, i] = 0


@wp.func(inline=False)
def bring_in(b: Batch, i: int, s: int, slot: int, move: int, drag: bool) -> bool:
    """``switchIn``: False if Pursuit felled the Pokemon that was leaving. ``move`` is the row of the move that switches, or -1."""
    old = active(b, i, s)
    passes = False
    doll = int(-1)  # the HP of a Substitute that Shed Tail hands on
    last = int(-1)
    if hp(b, i, s) > 0:
        b[0].called_back[s, i] = 1
        if b[0].skip_switch_out[s, i] == 0 and not drag:
            before_switch_out(b, i, s)
            if b[0].gen > 4:
                each_update(b, i)
        b[0].skip_switch_out[s, i] = 0
        if hp(b, i, s) == 0:
            return False
        if has_ability(b, i, s, A.naturalcure) and status(b, i, s) != 0:
            say(b, i, T.cured_natural, s)
            clear_status(b, i, s)
        elif has_ability(b, i, s, A.regenerator):
            b[0].hp[s, old, i] = wp.min(hp(b, i, s) + max_hp(b, i, s) // 3, max_hp(b, i, s))
        elif has_ability(b, i, s, A.zerotohero) and base_number(b, i, s) == 964 and b[0].forme[s, i] != S.palafinhero:
            settle_forme(b, i, s, S.palafinhero, 0)
            first_ability(b, i, s)
            b[0].marks[s, old, i] = b[0].marks[s, old, i] & ~HERO_TOLD
        leave_ability(b, i, s)
        end_item(b, i, s, held(b, i, s))
        cancel_actions(b, i, s, old)
        if move >= 0 and b[0].gen == 4:
            last = b[0].last_move[s, i] + 0
        passes = move == M.batonpass
        if move == M.shedtail and has(b, i, s, V.substitute):
            doll = data(b, i, s, V.substitute) + 0
        clear_volatile(b, i, s, True, passes)
    if b[0].fainted[s, old, i] != 0:
        b[0].status[s, old, i] = 0
    for position in range(TEAM):
        if b[0].order[s, position, i] == slot:
            b[0].order[s, position, i] = old
    b[0].order[s, 0, i] = slot
    b[0].left_speed[s, old, i] = b[0].speed[s, i]
    b[0].in_play[s, i] = 1
    if b[0].gen > 4:  # what a Pokemon used up stays with it
        b[0].kept_item[s, old, i] = b[0].last_item[s, i]
        b[0].last_item[s, i] = b[0].kept_item[s, slot, i]
        b[0].used_item[s, i] = 0
    clear_volatile(b, i, s, True, passes)
    count_of_old(b, i, s, passes)
    if b[0].tera[s, i] == 1 + slot and b[0].tera_shown[s, i] != 0 and move != M.batonpass and move != M.shedtail:
        see_tera(b, i, s)
    if b[0].tera[s, i] == 1 + old or b[0].tera[s, i] == 1 + slot:
        b[0].tera_shown[s, i] = 0
    if doll >= 0:
        put(b, i, s, V.substitute, 0)
        set_data(b, i, s, V.substitute, doll)
    b[0].skip_switch_out[s, i] = 0
    b[0].last_move[s, i] = last
    b[0].active_turns[s, i] = 0
    b[0].move_actions[s, i] = 0
    for k in range(MOVES):
        b[0].slot_used[s, k, i] = 0
        b[0].slot_disabled[s, k, i] = 0
    b[0].ability_data[s, i] = 0
    b[0].item_data[s, i] = 0
    forget_gains(b, i, s, 1)
    b[0].clock[i] = b[0].clock[i] + 1
    b[0].item_order[s, i] = b[0].clock[i]
    if passes:
        if has(b, i, s, V.powertrick):
            swap_power_trick(b, i, s)
        if has(b, i, s, V.gastroacid) and b[0].ability_table[b[0].ability[s, i], AC.cantsuppress] != 0:
            drop(b, i, s, V.gastroacid)
    seen = put_on_disguise(b, i, s)
    say(b, i, wp.where(drag, T.drag, T.switch), s, what=tera_of(b, i, s), value=seen, cause=wp.where(move >= 0, FX.move + move, 0))
    if drag and b[0].gen > 4:
        run_switch_modern(b, i, s)
        return True
    b[0].speed[s, i] = action_speed(b, i, s)
    speed = action_speed(b, i, s)  # as in ``insertChoice``: worked out twice, and each time can draw
    insert_action(b, i, Action(RUN_SWITCH, 0, speed, s, slot, int(drag)))
    return True


@wp.func
def drag_in(b: Batch, i: int, s: int):
    """``dragIn``: a random Pokemon replaces the one blown away"""
    count = bench_left(b, i, s)
    if count == 0:
        return
    pick = int(roll(b, i, count))
    chosen = int(-1)
    for position in range(1, b[0].size[s, i]):
        slot = b[0].order[s, position, i] + 0
        if b[0].fainted[s, slot, i] == 0:
            if pick == 0:
                chosen = slot
            pick -= 1
    if drags_out(b, i, s):
        bring_in(b, i, s, chosen, -1, True)


# The end of the turn


@wp.func
def add_late(b: Batch, i: int, effect: int, s: int, speed: int, since: int):
    n = b[0].late_length[i]
    if n >= LATE:
        b[0].problem[i] = 5
        return
    b[0].late[0, n, i] = effect
    b[0].late[1, n, i] = b[0].residual[effect, 0]
    b[0].late[2, n, i] = b[0].residual[effect, 1]
    b[0].late[3, n, i] = speed
    b[0].late[4, n, i] = b[0].residual[effect, 2]
    if b[0].residual[effect, 2] < 0:
        b[0].late[4, n, i] = 2 + 3 * b[0].data[1, effect - CB, i]
    b[0].late[5, n, i] = s
    b[0].late[6, n, i] = since
    b[0].late_length[i] = n + 1


@wp.func
def add_late_conditions(b: Batch, i: int, s: int, first: int, count: int, speed: int):
    """Those that count down or act, oldest first"""
    done = int(0)
    while True:
        best = int(-1)
        oldest = int(1 << 30)
        for c in range(first, first + count):
            since = b[0].on[s, c, i]
            if since > done and since < oldest and (b[0].turns[s, c, i] != 0 or b[0].residual[c + CB, 3] != 0):
                oldest = since
                best = c
        if best < 0:
            break
        add_late(b, i, best + CB, s, speed, oldest)
        done = oldest


@wp.func
def late_order(b: Batch, i: int, j: int, order: wp.vec4i) -> int:
    """How handler ``j`` compares with one of these keys: negative if it goes first"""
    if b[0].late[1, j, i] != order[0]:
        return b[0].late[1, j, i] - order[0]
    if b[0].late[2, j, i] != order[1]:
        return order[1] - b[0].late[2, j, i]
    if b[0].late[3, j, i] != order[2]:
        return order[2] - b[0].late[3, j, i]
    return b[0].late[4, j, i] - order[3]


@wp.func
def late_swap(b: Batch, i: int, j: int, k: int):
    if j != k:
        for field in range(7):
            value = b[0].late[field, j, i] + 0
            b[0].late[field, j, i] = b[0].late[field, k, i]
            b[0].late[field, k, i] = value


@wp.func
def sort_late(b: Batch, i: int):
    """``speedSort``"""
    n = b[0].late_length[i]
    place = int(0)
    while place + 1 < n:
        best = wp.vec4i(b[0].late[1, place, i], b[0].late[2, place, i], b[0].late[3, place, i], b[0].late[4, place, i])
        for j in range(place + 1, n):
            if late_order(b, i, j, best) < 0:
                best = wp.vec4i(b[0].late[1, j, i], b[0].late[2, j, i], b[0].late[3, j, i], b[0].late[4, j, i])
        ties = int(0)
        for j in range(place, n):
            if late_order(b, i, j, best) == 0:
                late_swap(b, i, place + ties, j)
                ties += 1
        for k in range(ties - 1):
            late_swap(b, i, place + k, place + k + roll(b, i, ties - k))
        place += ties


@wp.func
def weather_event(b: Batch, i: int, s: int):
    """The ``Weather`` event for one Pokemon"""
    if b[0].weather[i] == 0:
        return
    h = collect(b, i, EV.Weather, s, -1)
    if h.n > 1:
        h = sort(b, i, h)
    full = base_max_hp(b, i, s)
    sky = sky_for(b, i, s)
    for k in range(h.n):
        effect = effect_of(h, k)
        if weather_suppressed(b, i) or skipped(b, i, effect, s):
            continue
        if effect == V.sandstorm or effect == V.hail:
            damage(b, i, s, full // wp.where(b[0].gen < 3, 8, 16), -1, effect, False)
        elif effect == A.hydration:
            if sky == V.raindance and status(b, i, s) != 0:
                say(b, i, T.active, s, what=effect)
                cure_status(b, i, s)
        elif effect == A.icebody:
            if sky == V.hail or sky == V.snowscape:
                heal_plain(b, i, s, full // 16, effect)
        elif effect == A.raindish:
            if sky == V.raindance:
                heal_plain(b, i, s, full // 16, effect)
        elif sky == V.sunnyday:  # Dry Skin and Solar Power
            damage(b, i, s, full // 8, s, effect, False)
        elif sky == V.raindance and effect == A.dryskin:
            heal_plain(b, i, s, full // 8, effect)


@wp.func(inline=False)
def each_weather(b: Batch, i: int):
    first = first_active(b, i)
    for k in range(2):
        s = next_active(first, k)
        if s >= 0:
            weather_event(b, i, s)
    if b[0].gen > 6:
        each_update(b, i)


@wp.func
def expire(b: Batch, i: int, s: int, effect: int):
    """The End of a condition that has run out"""
    if b[0].gen == 1:
        drop(b, i, s, effect)
        return
    if is_weather(effect):
        clear_weather(b, i)
        return
    if is_terrain(effect):
        clear_terrain(b, i)
        return
    if effect == V.magicroom:
        end_magic_room(b, i)
        return
    if effect == V.futuremove:
        future_hit(b, i, s)
        return
    if effect >= FIRST_VOLATILE + CB and effect < FIRST_VOLATILE + CB + VOLATILE_COUNT and hp(b, i, s) == 0:
        return
    if effect == V.twoturnmove:
        stop_charging(b, i, s)
        return
    source = b[0].by[s, effect - CB, i] + 0
    left = b[0].extra[s, effect - CB, i] + 0
    if effect == V.lockedmove:
        if b[0].gen < 3:
            drop(b, i, s, V.confusion)
            left = wp.where(has(b, i, s, V.safeguard), 2, 0)
        if left <= 1:
            add_volatile(b, i, s, V.confusion, s, V.lockedmove)
    elif effect == V.perishsong:
        say(b, i, T.perish, s)
        faint(b, i, s, -1, V.perishsong)
    elif effect == V.yawn:
        say(b, i, T.end, s, what=effect)
        try_status(b, i, s, SLP, wp.where(source >= 0, 1 - s, -1), V.yawn)
    elif effect == V.wish:
        if not fainted(b, i, s):
            hope = wp.where(b[0].gen < 5, max_hp(b, i, s) // 2, data(b, i, s, V.wish))
            if heal_plain(b, i, s, hope, V.wish) > 0:
                write(b, i, T.wish, ref(b, i, s), 0, 16 * s + source, 0, 0)
    else:
        end(b, i, s, effect)
    drop(b, i, s, effect)


@wp.func
def residual_condition(b: Batch, i: int, s: int, effect: int):
    """``onResidual`` of statuses, volatiles and weather"""
    CB  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    full = base_max_hp(b, i, s)
    slot = active(b, i, s)
    foe = 1 - s
    if effect == V.frz:
        if roll(b, i, 256) < 25:
            cure_status(b, i, s)
    elif effect == V.brn and b[0].gen > 6:
        damage(b, i, s, full // 16, -1, effect, False)
    elif effect == V.brn or effect == V.psn:
        damage(b, i, s, full // 8, -1, effect, False)
    elif effect == V.tox:
        b[0].status_time[s, slot, i] = wp.min(b[0].status_time[s, slot, i] + 1, 15)
        damage(b, i, s, wp.max(full // 16, 1) * b[0].status_time[s, slot, i], -1, effect, False)
    elif effect == V.aquaring or effect == V.ingrain:
        heal_plain(b, i, s, full // 16, effect)
    elif effect == V.saltcure:
        soft = has_type(b, i, s, b[0].water) or has_type(b, i, s, b[0].steel)
        damage(b, i, s, full // wp.where(soft, 4, 8), -1, effect, False)
    elif effect == V.syrupbomb:
        boost_one(b, i, s, SPE, -1, foe, effect)
    elif effect == V.octolock:
        if active(b, i, foe) != b[0].by[s, effect - CB, i] or b[0].in_play[foe, i] == 0 or hp(b, i, foe) == 0 or b[0].active_turns[foe, i] == 0:
            drop(b, i, s, effect)
            say(b, i, T.octolock_end, s)
        else:
            change = Stages()
            change[DEF] = -1
            change[SPD] = -1
            boost(b, i, s, change, foe, FX.move + M.octolock, False)
    elif effect == V.curse or effect == V.nightmare:
        damage(b, i, s, full // 4, -1, effect, False)
    elif effect == V.leechseed:
        if not fainted(b, i, foe) and hp(b, i, foe) > 0:
            done = damage(b, i, s, full // 8, foe, effect, False)
            if done > 0:
                heal(b, i, foe, done, s, effect)
    elif effect == V.partiallytrapped:
        gone = active(b, i, foe) != b[0].by[s, effect - CB, i] or b[0].in_play[foe, i] == 0 or hp(b, i, foe) == 0 or b[0].active_turns[foe, i] == 0
        if gone and data(b, i, s, effect) != M.gmaxcentiferno and data(b, i, s, effect) != M.gmaxsandblast:
            drop(b, i, s, effect)
            say(b, i, T.trap_end, s, value=data(b, i, s, effect))
        else:
            damage(b, i, s, full // wp.where(b[0].gen < 5, 16, b[0].extra[s, effect - CB, i]), -1, effect, False)
    elif effect == V.encore:
        k = find_move(b, i, s, data(b, i, s, V.encore))
        gone = k < 0
        if k >= 0:
            gone = b[0].slot_pp[s, k, i] <= 0
        if gone:
            remove(b, i, s, effect)
    elif effect == V.dynamax:
        b[0].extra[s, effect - CB, i] = b[0].extra[s, effect - CB, i] + 1
    elif effect == V.perishsong:
        say(b, i, T.perish, s, value=b[0].turns[s, effect - CB, i])
    elif effect == V.uproar and has(b, i, s, V.throatchop):
        remove(b, i, s, effect)
    elif effect == V.uproar or effect == V.rollout or effect == V.iceball:
        if b[0].last_move[s, i] == M.struggle:
            drop(b, i, s, effect)
        if effect == V.uproar:
            say(b, i, T.uproar_goes_on, s)
    elif effect == V.lockedmove:
        b[0].extra[s, effect - CB, i] = b[0].extra[s, effect - CB, i] - 1
        if status(b, i, s) == SLP or (b[0].gen < 3 and b[0].last_move[s, i] == M.struggle):
            drop(b, i, s, effect)
    elif is_weather(effect):
        write(b, i, T.weather_goes_on, -1, effect, -1, 0, 0)
        if effect == V.raindance or effect == V.sunnyday or is_strong(effect) or not weather_suppressed(b, i):
            each_weather(b, i)


@wp.func
def moody(b: Batch, i: int, s: int):
    """Two stages up in one stat, one down in another"""
    change = Stages()
    chosen = int(-1)
    for step in range(2):
        by = wp.where(step == 0, 2, -1)
        able = int(0)
        for stat in range(wp.where(b[0].gen < 8, 7, 5)):
            able += int(stat != chosen and (b[0].boosts[s, stat, i] < 6 if by > 0 else b[0].boosts[s, stat, i] > -6))
        if able == 0:
            continue
        pick = int(roll(b, i, able))
        for stat in range(wp.where(b[0].gen < 8, 7, 5)):
            if stat != chosen and (b[0].boosts[s, stat, i] < 6 if by > 0 else b[0].boosts[s, stat, i] > -6):
                if pick == 0:
                    chosen = stat
                    change[stat] = by
                    pick = -1
                    break
                pick -= 1
    boost(b, i, s, change, s, A.moody, False)


@wp.func
def residual_holder(b: Batch, i: int, s: int, effect: int):
    """``onResidual`` of abilities and items"""
    full = base_max_hp(b, i, s)
    if effect == A.baddreams:
        if hp(b, i, s) > 0 and hp(b, i, 1 - s) > 0 and (status(b, i, 1 - s) == SLP or has_ability(b, i, 1 - s, A.comatose)):
            damage(b, i, 1 - s, base_max_hp(b, i, 1 - s) // 8, s, effect, False)
    elif effect == A.hydration:
        if sky_for(b, i, s) == V.raindance and status(b, i, s) != 0:
            say(b, i, T.active, s, what=effect)
            cure_status(b, i, s)
    elif effect == A.shedskin:
        if hp(b, i, s) > 0 and status(b, i, s) != 0:
            if roll(b, i, 100) < 33:
                say(b, i, T.active, s, what=effect)
                cure_status(b, i, s)
    elif effect == A.pickup:
        item = b[0].last_item[1 - s, i] + 0
        if held(b, i, s) == 0 and item != 0 and b[0].used_item[1 - s, i] != 0 and not (b[0].gen > 4 and fainted(b, i, 1 - s)):
            roll(b, i, 1)
            b[0].last_item[1 - s, i] = 0
            say(b, i, T.got, s, what=item, cause=effect)
            set_item(b, i, s, item)
    elif effect == A.cudchew:
        count = b[0].ability_data[s, i] - 1
        if count > 0 and hp(b, i, s) > 0:
            b[0].ability_data[s, i] = count
            if count % 4 == 0:
                berry = count // 4
                say(b, i, T.active, s, what=effect)
                say(b, i, T.eaten, s, what=berry)
                eat_effect(b, i, s, berry, -1)
                b[0].ate_berry[s, active(b, i, s), i] = 1
                b[0].ability_data[s, i] = 0
    elif effect == A.harvest:
        grows = weather(b, i) == V.sunnyday or weather(b, i) == V.desolateland
        if not grows:
            grows = roll(b, i, 2) < 1
        berry = b[0].last_item[s, i] + 0
        if grows and hp(b, i, s) > 0 and held(b, i, s) == 0 and is_berry(b, berry):
            set_item(b, i, s, berry)
            b[0].last_item[s, i] = 0
            say(b, i, T.got, s, what=berry, cause=effect)
    elif effect == A.moody:
        moody(b, i, s)
    elif effect == A.opportunist:
        copy_gains(b, i, s)
    elif effect == A.schooling or effect == A.shieldsdown:
        if hp(b, i, s) > 0:
            change_shape(b, i, s, effect)
    elif effect == A.hungerswitch:
        if b[0].species_table[b[0].forme[s, i], 0] == 877 and tera_of(b, i, s) == 0:
            change_forme(b, i, s, wp.where(b[0].forme[s, i] == S.morpeko, S.morpekohangry, S.morpeko), T.forme_by, effect)
    elif effect == A.powerconstruct:
        if base_number(b, i, s) == 718 and b[0].transformed[s, i] == 0 and hp(b, i, s) > 0:
            if b[0].forme[s, i] != S.zygardecomplete and 2 * hp(b, i, s) <= max_hp(b, i, s):
                say(b, i, T.active, s, what=effect)
                settle_forme(b, i, s, S.zygardecomplete, REGRESSES)
                first_ability(b, i, s)
    elif effect == A.zenmode:
        if base_number(b, i, s) == 555 and b[0].transformed[s, i] == 0:
            calm = 2 * hp(b, i, s) <= max_hp(b, i, s)
            if calm and not is_zen(b, i, s):
                galar = b[0].forme[s, i] == S.darmanitangalar
                if truthy(add_volatile(b, i, s, V.zenmode, s, effect)):
                    change_forme(b, i, s, wp.where(galar, S.darmanitangalarzen, S.darmanitanzen), T.forme, 0)
            elif not calm and is_zen(b, i, s):
                add_volatile(b, i, s, V.zenmode, s, effect)
                if remove(b, i, s, V.zenmode):
                    change_forme(b, i, s, wp.where(b[0].forme[s, i] == S.darmanitanzen, S.darmanitan, S.darmanitangalar), T.forme, 0)
    elif effect == A.speedboost:
        if b[0].active_turns[s, i] != 0:
            boost_one(b, i, s, SPE, 1, s, effect)
    elif effect == A.truant and b[0].gen == 3:
        loaf(b, i, s, (b[0].marks[s, active(b, i, s), i] & LOAFS) == 0)
    elif effect == A.truant:
        if has(b, i, s, V.truant) and hp(b, i, s) > 0:
            drop(b, i, s, V.truant)
        else:
            add_volatile(b, i, s, V.truant, s, effect)
    elif effect == A.slowstart:
        if b[0].active_turns[s, i] != 0 and b[0].ability_data[s, i] > 0:
            b[0].ability_data[s, i] = b[0].ability_data[s, i] - 1
            if b[0].ability_data[s, i] == 0:
                say(b, i, T.slow_end, s)
    elif effect == A.raindish:
        if sky_for(b, i, s) == V.raindance:
            heal_plain(b, i, s, full // 16, effect)
    elif effect == I.berryjuice:  # up to Gen 3
        if 2 * hp(b, i, s) <= max_hp(b, i, s):
            if use_item(b, i, s):
                heal_plain(b, i, s, 20, effect)
    elif b[0].gen < 4 and effect < CB and b[0].item_table[effect, IC.heals] != 0:
        if 2 * hp(b, i, s) <= max_hp(b, i, s):
            eat_item(b, i, s)
    elif b[0].gen < 4 and effect < CB and (b[0].item_table[effect, IC.pinch] != 0 or effect == I.lansatberry or effect == I.starfberry):
        if 4 * hp(b, i, s) <= max_hp(b, i, s):
            eat_item(b, i, s)
    elif effect == I.leftovers:
        heal_plain(b, i, s, full // 16, effect)
    elif effect == I.blacksludge:
        if has_type(b, i, s, b[0].poison):
            heal_plain(b, i, s, full // 16, effect)
        else:
            damage(b, i, s, full // 8, -1, effect, False)
    elif effect == I.stickybarb:
        damage(b, i, s, full // 8, -1, effect, False)
    elif effect == I.flameorb:
        try_status(b, i, s, BRN, s, effect)
    elif effect == I.toxicorb:
        try_status(b, i, s, TOX, s, effect)
    elif effect == I.micleberry:
        if hungry(b, i, s):
            eat_item(b, i, s)
    elif effect == I.whiteherb:
        white_herb(b, i, s, False)
    elif effect == I.ejectpack:
        eject(b, i, s)
    elif effect == I.mirrorherb:
        reflect_gains(b, i, s, s)


@wp.func
def residual(b: Batch, i: int):
    """The ``Residual`` field event"""
    b[0].late_length[i] = 0
    add_late_conditions(b, i, 0, FIRST_FIELD - CB, FIELD_COUNT, 0)
    if b[0].weather[i] != 0:
        add_late(b, i, b[0].weather[i], 0, 0, b[0].on[0, b[0].weather[i] - CB, i])
    terrain = b[0].terrain[i] + 0
    if terrain != 0:
        n = b[0].late_length[i] + 0
        add_late(b, i, terrain, 0, 0, b[0].on[0, terrain - CB, i])
        b[0].late[1, n, i] = 27  # the terrain's own turn count, whatever Grassy Terrain does before
        b[0].late[4, n, i] = 7
    for s in range(2):
        speed = b[0].speed[s, i] + 0
        add_late_conditions(b, i, s, FIRST_SIDE - CB, SIDE_COUNT, 0)
        if status(b, i, s) != 0 and b[0].residual[CB + status(b, i, s) - 1, 3] != 0:
            add_late(b, i, CB + status(b, i, s) - 1, s, speed, 0)
        add_late_conditions(b, i, s, FIRST_VOLATILE, VOLATILE_COUNT, speed)
        if b[0].residual[b[0].ability[s, i], 3] != 0:
            add_late(b, i, b[0].ability[s, i], s, speed, 0)
        if b[0].residual[held(b, i, s), 3] != 0:
            add_late(b, i, held(b, i, s), s, speed, b[0].item_order[s, i])
        add_late_conditions(b, i, s, V.futuremove - CB, SLOT_COUNT, speed)
        done = int(0)
        while True:  # the four G-Max Moves that hurt all but one type, oldest first
            oldest = int(1 << 30)
            burns = int(0)
            for k in range(4):
                c = wp.where(k == 0, V.gmaxcannonade, wp.where(k == 1, V.gmaxvinelash, wp.where(k == 2, V.gmaxvolcalith, V.gmaxwildfire)))
                since = b[0].on[s, c - CB, i]
                if since > done and since < oldest:
                    oldest = since
                    burns = c
            if burns == 0:
                break
            n = b[0].late_length[i] + 0
            add_late(b, i, burns, s, speed, -oldest)
            b[0].late[1, n, i] = 5
            b[0].late[4, n, i] = 1
            done = oldest
        if terrain == V.grassyterrain:
            add_late(b, i, terrain, s, speed, -b[0].on[0, terrain - CB, i])
    sort_late(b, i)
    for k in range(b[0].late_length[i]):
        effect = b[0].late[0, k, i]
        s = b[0].late[5, k, i]
        since = b[0].late[6, k, i]
        c = effect - CB
        if since < 0 and not is_terrain(effect):
            if b[0].on[s, c, i] != -since or fainted(b, i, s):
                continue
            safe = wp.where(effect == V.gmaxcannonade, b[0].water, wp.where(effect == V.gmaxvinelash, b[0].grass,
                wp.where(effect == V.gmaxvolcalith, b[0].rock, b[0].fire)))
            if not has_type(b, i, s, safe):
                damage(b, i, s, base_max_hp(b, i, s) // 6, -1, effect, False)
        elif since < 0:
            if b[0].on[0, c, i] != -since or fainted(b, i, s):
                continue
            if on_terrain(b, i, s):
                heal_plain(b, i, s, base_max_hp(b, i, s) // 16, effect)
        elif effect >= CB:
            volatile = c >= FIRST_VOLATILE and c < FIRST_VOLATILE + VOLATILE_COUNT
            if (volatile or c < FIRST_VOLATILE) and fainted(b, i, s):
                continue
            if c < FIRST_VOLATILE:
                if status(b, i, s) != c + 1:
                    continue
            else:
                if b[0].on[s, c, i] != since:
                    continue
                if b[0].turns[s, c, i] != 0:
                    b[0].turns[s, c, i] = b[0].turns[s, c, i] - 1
                    if b[0].turns[s, c, i] == 0:
                        timed = effect == V.futuremove and b[0].gen == 5 and b[0].extra[s, c,
                            i] == M.futuresight  # this one move ends by its duration, not by a handler
                        expire(b, i, s, effect)
                        if (effect == V.futuremove or effect == V.wish) and b[0].gen > 4 and not timed:
                            faint_messages(b, i, False, True)
                        if b[0].ended[i] != 0:
                            return
                        continue
            if b[0].residual[effect, 3] != 0 and not is_terrain(effect):
                residual_condition(b, i, s, effect)
        else:
            if fainted(b, i, s):
                continue
            suppressed = bool(False)
            if effect < ITEM_BASE:
                if b[0].ability[s, i] != effect:
                    continue
                suppressed = ignores_ability(b, i, s)
            else:
                if held(b, i, s) != effect or b[0].item_order[s, i] != since:
                    continue
                suppressed = ignores_item(b, i, s)
            if not suppressed:
                residual_holder(b, i, s, effect)
        faint_messages(b, i, False, True)
        if b[0].ended[i] != 0:
            return


# The next request


@wp.func
def disable_slot(b: Batch, i: int, s: int, k: int, effect: int):
    """``disableMove``. The first effect that does it counts: a Dynamaxed Pokemon ignores some, marked 3 until ``end_turn`` has looked."""
    if b[0].slot_disabled[s, k, i] == 1 or b[0].slot_disabled[s, k, i] == 3:
        return
    if effect == V.imprison:
        b[0].slot_disabled[s, k, i] = 2  # the player is not told that Imprison does it
    elif effect == V.encore or effect == V.disable or effect == V.taunt or effect == I.assaultvest or not has(b, i, s, V.dynamax):
        b[0].slot_disabled[s, k, i] = 1
    else:
        b[0].slot_disabled[s, k, i] = 3


@wp.func
def disable_others(b: Batch, i: int, s: int, row: int, effect: int):
    for k in range(MOVES):
        if b[0].slot_move[s, k, i] != row:
            disable_slot(b, i, s, k, effect)


@wp.func
def max_disabled(b: Batch, i: int, s: int, k: int) -> bool:
    """``maxMoveDisabled``"""
    row = b[0].slot_move[s, k, i] + 0
    if row < 0 or b[0].slot_pp[s, k, i] <= 0:
        return True
    return b[0].move[row, C.category] == 2 and (has(b, i, s, V.taunt) or has_item(b, i, s, I.assaultvest))


@wp.func
def may_be_locked(b: Batch, i: int, s: int, effect: int):
    """``onDisableMove`` of Gen 1, where Disable takes away a move slot and the other effects settle whether the player knows that no move can be
    chosen"""
    c = effect - CB
    if effect == V.disable:
        b[0].slot_disabled[s, b[0].by[s, c, i], i] = 1
    elif effect == V.fakepartiallytrapped or (effect == V.partiallytrapped and b[0].extra[s, c, i] != 0):
        b[0].maybe_locked[s, i] = 1
    elif effect == V.partialtrappinglock:
        if b[0].lock_length[s, i] - b[0].turns[s, c, i] > 1:
            b[0].maybe_locked[s, i] = 1
    elif effect != V.partiallytrapped:  # sleep, a freeze and Bide
        b[0].maybe_locked[s, i] = 0


@wp.func
def let_go_of_traps(b: Batch, i: int):
    """In Gen 1 a trapping move ends once either Pokemon is gone"""
    for s in range(2):
        foe = 1 - s
        for k in range(3):
            mine = wp.where(k == 0, V.partialtrappinglock, wp.where(k == 1, V.partiallytrapped, V.fakepartiallytrapped))
            theirs = wp.where(k == 0, V.partiallytrapped, wp.where(k == 1, V.partialtrappinglock, V.fakepartiallytrapped))
            if has(b, i, s, mine):
                other = b[0].by[s, mine - CB, i]
                if b[0].hp[foe, other, i] <= 0 or other != active(b, i, foe) or not has(b, i, foe, theirs):
                    drop(b, i, s, mine)


@wp.func
def move_at(b: Batch, i: int, s: int, slot: int, k: int) -> int:
    if slot == active(b, i, s):
        return b[0].slot_move[s, k, i]
    return b[0].moves[s, slot, k, i]


@wp.func
def pp_at(b: Batch, i: int, s: int, slot: int, k: int) -> int:
    if slot == active(b, i, s):
        return b[0].slot_pp[s, k, i]
    return b[0].pp[s, slot, k, i]


@wp.func(inline=False)
def endless(b: Batch, i: int) -> bool:
    """Gen 1's Endless Battle Clause: nobody can ever do anything again"""
    FRZ  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    ghosts = wp.vec2i(1, 1)  # whether all of a side's Pokemon are Ghosts, and know nothing but Transform
    copies = wp.vec2i(1, 1)
    for s in range(2):
        for slot in range(b[0].size[s, i]):
            if b[0].fainted[s, slot, i] != 0:
                continue
            species = b[0].species[s, slot, i]
            ghost = b[0].species_table[species, 1] == b[0].ghost or b[0].species_table[species, 2] == b[0].ghost
            if slot == active(b, i, s):
                ghost = has_type(b, i, s, b[0].ghost)
            if not ghost:
                ghosts[s] = 0
            for k in range(MOVES):
                row = move_at(b, i, s, slot, k)
                if row >= 0 and row != M.transform:
                    copies[s] = 0
    for s in range(2):
        for slot in range(b[0].size[s, i]):
            if b[0].fainted[s, slot, i] != 0 or b[0].status[s, slot, i] == FRZ:
                continue
            copier = bool(copies[1 - s] != 0)
            spent = bool(ghosts[1 - s] != 0)
            for k in range(MOVES):
                row = move_at(b, i, s, slot, k)
                if row >= 0:
                    copier = copier and row == M.transform
                    spent = spent and pp_at(b, i, s, slot, k) == 0
            if not copier and not spent:
                return False
    return True


@wp.func
def disable_moves(b: Batch, i: int, s: int):
    """The ``DisableMove`` event"""
    for k in range(MOVES):
        b[0].slot_disabled[s, k, i] = 0
    h = collect(b, i, EV.DisableMove, s, -1)
    if h.n > 1:
        h = sort(b, i, h)
    for j in range(h.n):
        effect = effect_of(h, j)
        touch(b, i, effect)
        if b[0].gen == 1:
            may_be_locked(b, i, s, effect)
        elif effect == V.choicelock:
            row = data(b, i, s, V.choicelock)
            if b[0].item_table[held(b, i, s), IC.choice] == 0 or not known(b, i, s, row):
                if hp(b, i, s) > 0:
                    drop(b, i, s, V.choicelock)
            elif not ignores_item(b, i, s) and not has(b, i, s, V.dynamax):
                disable_others(b, i, s, row, effect)
        elif effect == A.gorillatactics:
            if b[0].ability_data[s, i] != 0 and not ignores_ability(b, i, s) and not has(b, i, s, V.dynamax):
                disable_others(b, i, s, b[0].ability_data[s, i] - 1, effect)
        elif effect == V.encore:
            if known(b, i, s, data(b, i, s, V.encore)):
                disable_others(b, i, s, data(b, i, s, V.encore), effect)
        else:
            for k in range(MOVES):
                row = b[0].slot_move[s, k, i]
                if row < 0:
                    continue
                off = False
                if effect == V.disable:
                    off = row == data(b, i, s, V.disable)
                elif effect == V.gravity:
                    off = b[0].move[row, C.gravity] != 0
                elif effect == V.healblock:
                    off = b[0].move[row, C.heal] != 0
                elif effect == V.throatchop:
                    off = b[0].move[row, C.sound] != 0
                elif effect == I.assaultvest:
                    off = b[0].move[row, C.category] == 2 and row != M.mefirst and not ignores_item(b, i, s)
                elif effect == V.taunt:
                    off = b[0].move[row, C.category] == 2 and (row != M.mefirst or b[0].gen < 5)
                elif effect == V.torment:
                    off = row == b[0].last_move[s, i] and row != M.struggle and (b[0].last_powered[s, i] & IS_MAX) == 0
                elif effect == V.imprison:
                    off = known(b, i, holder_of(h, j), row) and row != M.struggle
                if off:
                    disable_slot(b, i, s, k, effect)


@wp.func
def trap_check(b: Batch, i: int, s: int):
    """The ``TrapPokemon`` and ``MaybeTrapPokemon`` events. ``trapped`` is 2 when only an ability of the foe traps, which the player is not told."""
    CB  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    foe = 1 - s
    for event in range(2):
        h = collect(b, i, wp.where(event == 0, EV.TrapPokemon, EV.MaybeTrapPokemon), s, -1)
        if h.n > 1:
            h = sort(b, i, h)
        caught = int(0)
        for k in range(h.n):
            effect = effect_of(h, k)
            if skipped(b, i, effect, holder_of(h, k)):
                continue
            touch(b, i, effect)
            by = int(0)
            if effect == I.shedshell:
                caught = 0
            elif effect == A.arenatrap:
                if grounded(b, i, s, False):
                    by = 2
            elif effect == A.magnetpull:
                if has_type(b, i, s, b[0].steel) and holder_of(h, k) != s:
                    by = 2
            elif effect == A.shadowtag:
                if b[0].gen == 3 and event == 0:
                    by = 1
                elif not has_ability(b, i, s, A.shadowtag):
                    by = 2
            elif effect == V.skydrop:
                if b[0].by[holder_of(h, k), V.skydrop - CB, i] == active(b, i, s) and holder_of(h, k) != s:
                    caught = 1
            elif effect == V.partiallytrapped or effect == V.octolock:
                lasts = effect == V.partiallytrapped and (data(b, i, s, effect) == M.gmaxcentiferno or data(b, i, s, effect) == M.gmaxsandblast)
                if (active(b, i, foe) == b[0].by[s, effect - CB, i] and b[0].in_play[foe, i] != 0) or lasts:
                    by = 1
            else:  # Ingrain, Mean Look
                by = 1
            if by != 0 and event == 0 and not (b[0].gen == 3 and effect == A.shadowtag):
                if condition_immune(b, i, s, V.trapped):
                    by = 0
            if by == 1 or (by == 2 and caught == 0):
                caught = by
        if event == 0:
            b[0].trapped[s, i] = caught
        else:
            immune = b[0].condition_immune[V.trapped - CB, type_of(b, i, s, 0)] + b[0].condition_immune[V.trapped - CB, type_of(b, i, s, 1)] + (
                b[0].condition_immune[V.trapped - CB, type_of(b, i, s, 2)])
            b[0].maybe_trapped[s, i] = int(caught != 0 and immune == 0)


@wp.func
def end_turn(b: Batch, i: int):
    """``endTurn``"""
    b[0].turn[i] = b[0].turn[i] + 1
    ending = wp.vec2i(0, 0)
    for s in range(2):
        if has(b, i, s, V.dynamax) and b[0].extra[s, V.dynamax - CB, i] == 3:
            ending[s] = 1
    lead = 0
    if ending[0] + ending[1] == 2:
        update_speed(b, i)
        lead = int(b[0].speed[1, i] > b[0].speed[0, i])
        if b[0].speed[0, i] == b[0].speed[1, i]:
            lead = roll(b, i, 2)
    for turn in range(2):
        s = wp.where(turn == 0, lead, 1 - lead)
        if ending[s] != 0:
            end_dynamax(b, i, s)
    if b[0].gen == 1:
        let_go_of_traps(b, i)
    for s in range(2):
        b[0].maybe_locked[s, i] = 0
        b[0].newly_switched[s, i] = 0
        b[0].last_result[s, i] = b[0].result[s, i]
        b[0].result[s, i] = 0
        b[0].used_item[s, i] = 0
        if b[0].turn[i] != 1:
            b[0].hurt_this_turn[s, i] = 0
            b[0].raised_now[s, i] = 0
            b[0].lowered_now[s, i] = 0
        disable_moves(b, i, s)
        for k in range(MOVES):
            row = b[0].slot_move[s, k, i]
            if (row == M.belch and b[0].ate_berry[s, active(b, i, s), i] == 0) or (row == M.stuffcheeks
                    and b[0].item_table[held(b, i, s), IC.berry] == 0):
                if b[0].slot_disabled[s, k, i] != 3:
                    b[0].slot_disabled[s, k, i] = 1
            if row >= 0 and row == b[0].last_move[s, i]:
                if b[0].move[row, C.cantusetwice] != 0:
                    b[0].slot_disabled[s, k, i] = 1
            if has(b, i, s, V.dynamax):
                b[0].slot_disabled[s, k, i] = int(b[0].slot_disabled[s, k, i] == 1 or max_disabled(b, i, s, k))
        if b[0].gen > 6 and not fainted(b, i, s) and b[0].disguise[s, active(b, i, s), i] == 0 and tera_of(b, i,
                s) == 0:  # from Gen 7 both players see the types of every Pokemon
            one = type_of(b, i, s, 0)
            two = type_of(b, i, s, 1)
            if one != b[0].seen_types[s, 0, i] or two != b[0].seen_types[s, 1, i]:
                say(b, i, T.types_shown, s, value=one, cause=two)
                b[0].seen_types[s, 0, i] = one
                b[0].seen_types[s, 1, i] = two
                if b[0].extra_type[s, i] != 0:
                    say(b, i, T.type_added_shown, s, value=b[0].extra_type[s, i] - 1)
        looks = b[0].disguise[s, active(b, i, s), i] - 1
        if looks >= 0 and not fainted(b, i, s) and b[0].tera_shown[s, i] == 0:
            kind = tera_at(b, i, s, looks) - 1
            if kind >= 0 and kind != b[0].stellar:
                b[0].tera_shown[s, i] = 1
                species = b[0].species[s, looks, i]
                if b[0].species_table[species, 1] != kind or b[0].species_table[species, 2] != b[0].no_type:
                    say(b, i, T.types_shown, s, value=kind, cause=b[0].no_type)
                    if b[0].extra_type[s, i] != 0:
                        say(b, i, T.type_added_shown, s, value=b[0].extra_type[s, i] - 1)
        foe = 1 - s
        for slot in range(TEAM):
            b[0].damaged_this_turn[s, slot, i] = 0
            b[0].attack_now[s, slot, i] = 0
            if slot != active(b, i, foe) or b[0].in_play[foe, i] == 0:
                b[0].attack_time[s, slot, i] = 0
                b[0].damage_time[s, slot, i] = 0
        trap_check(b, i, s)
        if not fainted(b, i, s):
            b[0].active_turns[s, i] = b[0].active_turns[s, i] + 1
    b[0].last_success[i] = -1
    for s in range(2):
        b[0].fainted_before[s, i] = b[0].fainted_now[s, i]
        b[0].fainted_now[s, i] = 0
    left = MAX_TURNS - b[0].turn[i]
    if b[0].gen == 1:
        if endless(b, i):
            b[0].ended[i] = 1
            write(b, i, T.endless, -1, 0, -1, 0, 0)
            write(b, i, T.phase, -1, 0, -1, 0, 0)
            write(b, i, T.tie, -1, 0, -1, 0, 0)
            return
    if left < 0:
        b[0].ended[i] = 1
        write(b, i, T.limit, -1, 0, -1, 0, 0)
        write(b, i, T.phase, -1, 0, -1, 0, 0)
        write(b, i, T.tie, -1, 0, -1, 0, 0)
        return
    if left <= 10 or (left <= 100 and left % 10 == 0) or (left <= 500 and left % 100 == 0):
        write(b, i, T.warning, -1, 0, -1, left, 0)
    write(b, i, T.turn, -1, 0, -1, b[0].turn[i], 0)
    if b[0].gen == 3:
        b[0].claw[i] = int(roll(b, i, 5) == 0)
    elif b[0].gen == 2:
        b[0].claw[i] = int(roll(b, i, 256) < 60)
    for s in range(2):
        b[0].request[s, i] = MOVE
        if locked_move(b, i, s) != -1:
            b[0].trapped[s, i] = 1


# Actions


@wp.func
def sort_queue(b: Batch, i: int, first: int):
    """``speedSort`` for the actions from ``first``"""
    n = b[0].queue_length[i]
    place = int(first)
    while place + 1 < n:
        best = queued(b, i, place)
        for j in range(place + 1, n):
            if compare(queued(b, i, j), best) < 0:
                best = queued(b, i, j)
        ties = int(0)
        for j in range(place, n):
            a = queued(b, i, j)
            if compare(a, best) == 0:
                place_action(b, i, j, queued(b, i, place + ties))
                place_action(b, i, place + ties, a)
                ties += 1
        for k in range(ties - 1):
            other = place + k + roll(b, i, ties - k)
            a = queued(b, i, other)
            place_action(b, i, other, queued(b, i, place + k))
            place_action(b, i, place + k, a)
        place += ties


@wp.func
def ordered_row(b: Batch, i: int, s: int, row: int) -> int:
    """The move whose priority counts"""
    if b[0].way[s, i] == DYNAMAX_WAY and row >= 0:
        return max_move(b, i, s, row, b[0].move[row, C.type])
    return row


@wp.func
def requeue(b: Batch, i: int):
    """From Gen 8 what is left of the turn is put in order again after every action"""
    update_speed(b, i)
    for k in range(b[0].queue_length[i]):
        a = queued(b, i, k)
        if a[3] < 0:
            continue
        if a[0] == USE_MOVE or a[0] == FIRST_MOVE:
            a[1] = move_priority(b, i, a[3], ordered_row(b, i, a[3], a[5])) + (a[1] + 101) % 10 - 1
        a[2] = action_speed(b, i, a[3])
        place_action(b, i, k, a)
    sort_queue(b, i, 0)


@wp.func
def requeue_evolved(b: Batch, i: int, s: int):
    """In Gen 7 the move of a Pokemon that has Mega Evolved finds its place in the order anew"""
    for k in range(b[0].queue_length[i]):
        a = queued(b, i, k)
        if a[0] == USE_MOVE and a[3] == s:
            remove_action(b, i, k)
            b[0].speed[s, i] = action_speed(b, i, s)
            a[1] = move_priority(b, i, s, a[5]) + b[0].deferred[s, i] - 10
            a[2] = action_speed(b, i, s)
            b[0].deferred[s, i] = 0
            insert_action(b, i, a)
            return


@wp.func(inline=False)
def finish_action(b: Batch, i: int, kind: int, side: int):
    """The end of ``runAction`` for an action of this kind"""
    for s in range(2):
        if b[0].force_switch[s, i] != 0:
            b[0].force_switch[s, i] = 0
            if b[0].user[i] == s:  # Red Card: a Pokemon that is gone no longer breaks abilities
                set_mv(b, i, C.ignore_ability, 0)
            if hp(b, i, s) > 0:
                drag_in(b, i, s)
            if b[0].gen < 3 and hp(b, i, s) > 0:
                after_move_self(b, i, 1 - s, wp.where(b[0].aimed_at[i] < 0, -1, b[0].aimed_at[i] - 8))  # who has left
    clear_active_move(b, i, False)
    faint_messages(b, i, False, True)
    if b[0].ended[i] != 0:
        return
    if kind == MEGA_EVOLVE and b[0].gen == 7:
        each_update(b, i)
        requeue_evolved(b, i, side)
        return
    settle = b[0].queue_length[i] == 0
    if b[0].gen < 4 and not settle:  # after every move
        settle = b[0].queue[0, 0, i] == USE_MOVE or b[0].queue[0, 0, i] == RESIDUAL
    if settle:
        for s in range(2):
            if fainted(b, i, s):
                b[0].status[s, active(b, i, s), i] = 0
                b[0].switch_flag[s, i] = 1
    elif b[0].queue[0, 0, i] == INSTASWITCH:
        return
    if b[0].gen > 4:
        each_update(b, i)
        for s in range(2):
            if not grown(b, i, s):
                emergency_exit(b, i, s, b[0].exit_hp[s, i])
            elif 2 * plain_hp(b, i, s, hp(b, i, s)) <= base_max_hp(b, i, s) and 2 * plain_hp(b, i, s, b[0].exit_hp[s, i]) > base_max_hp(b, i, s):
                emergency_exit(b, i, s, max_hp(b, i, s))
            b[0].exit_hp[s, i] = 0
    asked = int(0)
    for s in range(2):
        if b[0].switch_flag[s, i] != 0:
            revives = has(b, i, s, V.revivalblessing)
            if bench_left(b, i, s) == 0:
                if not revives:
                    b[0].switch_flag[s, i] = 0
            elif hp(b, i, s) > 0 and b[0].skip_switch_out[s, i] == 0 and b[0].switch_flag[s, i] != M.revivalblessing + 2:
                before_switch_out(b, i, s)
                b[0].skip_switch_out[s, i] = 1
                faint_messages(b, i, False, True)
                if b[0].ended[i] != 0:
                    return
    for s in range(2):
        if b[0].switch_flag[s, i] != 0:
            b[0].request[s, i] = SWITCH
            asked = 1
    if asked == 0 and b[0].gen < 5:
        each_update(b, i)
    if asked == 0 and b[0].gen > 7 and b[0].queue_length[i] > 0:
        if b[0].queue[0, 0, i] == USE_MOVE or b[0].queue[0, 0, i] == FIRST_MOVE or b[0].queue[0, 0, i] == DYNAMAX:
            requeue(b, i)


@wp.func
def before_turn(b: Batch, i: int):
    """The ``BeforeTurn`` event: in Gen 4 Custap Berry and Quick Claw put their holder first"""
    first = first_active(b, i)
    if b[0].gen != 4:
        return
    for turn in range(2):
        s = next_active(first, turn)
        if s < 0:
            continue
        item = held(b, i, s)
        if (item != I.custapberry and item != I.quickclaw) or ignores_item(b, i, s):
            continue
        ready = False
        if item == I.quickclaw:
            ready = roll(b, i, 5) == 0
        else:
            ready = 4 * hp(b, i, s) <= max_hp(b, i, s) or (2 * hp(b, i, s) <= max_hp(b, i, s) and b[0].ability[s, i] == A.gluttony)
        k = will_move(b, i, s)
        if ready and k >= 0 and will_move(b, i, 1 - s) >= 0:
            a = queued(b, i, k)
            b[0].speed[s, i] = action_speed(b, i, s)
            speed = action_speed(b, i, s)  # worked out twice, as in ``bring_in``
            insert_action(b, i, Action(CUSTAP, a[1] + 1, speed, s, a[4], a[5]))


@wp.func
def jump_ahead(b: Batch, i: int, s: int, slot: int):
    """The ``Custap`` event: use the move now, as an action of its own"""
    item = held(b, i, s)
    if active(b, i, s) != slot or b[0].in_play[s, i] == 0 or (item != I.custapberry and item != I.quickclaw) or ignores_item(b, i, s):
        return
    k = will_move(b, i, s)
    if k < 0:
        return
    a = queued(b, i, k)
    if item == I.custapberry:
        if not eat_item(b, i, s):
            return
    cancel_actions(b, i, s, slot)
    say(b, i, wp.where(item == I.quickclaw, T.active, T.consumed), s, what=item)
    if fainted(b, i, s):
        return
    run_move(b, i, s, a[5], wp.where(item == I.quickclaw, BY_QUICK_CLAW, -1))
    finish_action(b, i, CUSTAP, s)


@wp.func
def readiness(row: int) -> int:
    """The volatile of a move that starts before it is used"""
    if row == M.focuspunch:
        return V.focuspunch
    if row == M.pursuit:
        return V.pursuit
    if row == M.counter:
        return V.counter
    if row == M.beakblast:
        return V.beakblast
    if row == M.shelltrap:
        return V.shelltrap
    if row == M.chillyreception:
        return V.chillyreception
    return V.mirrorcoat


@wp.func
def revive(b: Batch, i: int, s: int, slot: int):
    """Revival Blessing brings back a fainted Pokemon with half its HP"""
    b[0].left[s, i] = b[0].left[s, i] + 1
    b[0].fainted[s, slot, i] = 0
    b[0].status[s, slot, i] = 0
    b[0].hp[s, slot, i] = wp.max(b[0].max_hp[s, slot, i] // 2, 1)
    write(b, i, T.revived, 16 * s + slot, 0, -1, 0, 0)
    drop(b, i, s, V.revivalblessing)


@wp.func
def run_action(b: Batch, i: int, a: Action):
    """``runAction``"""
    kind = a[0]
    s = a[3]
    slot = a[4]
    for side in range(2):
        b[0].exit_hp[side, i] = wp.where(kind == RESIDUAL or (kind == RUN_SWITCH and side == s), hp(b, i, side), 0)
    if kind == USE_MOVE or kind == FIRST_MOVE or kind == BEFORE_MOVE or kind == CHARGE_MOVE:
        if active(b, i, s) != slot or b[0].in_play[s, i] == 0:
            return
        if kind == USE_MOVE or kind == FIRST_MOVE:
            b[0].priority_now[i] = whole_priority(a[1]) // 10
            row = a[5]
            if row >= 0:  # by Prankster
                b[0].boosted_now[i] = int(b[0].move[row, C.category] == 2 and b[0].priority_now[i] == b[0].move[row, C.priority] + 1)
            run_move(b, i, s, row, b[0].called_up[s, i] - 1)
            b[0].priority_now[i] = 0
            b[0].boosted_now[i] = 0
        else:
            row = a[5]
            add_volatile(b, i, s, readiness(row), s, FX.move + row)
    elif kind == DYNAMAX:
        begin_dynamax(b, i, s)
    elif kind == TERASTALLIZE:
        terastallize(b, i, s)
    elif kind == MEGA_EVOLVE:
        mega_evolve(b, i, s)
    elif kind == REVIVE:
        revive(b, i, s, a[5])
    elif kind == CUSTAP:
        jump_ahead(b, i, s, slot)
        if b[0].ended[i] != 0 or b[0].request[0, i] != WAIT or b[0].request[1, i] != WAIT:
            return
    elif kind == INSTASWITCH or kind == SWITCH_OUT:
        if not bring_in(b, i, s, a[5] & 7, (a[5] >> 3) - 1, False):
            hint(b, i, wp.where(b[0].gen < 5, HINT.pursuit, HINT.leaving), 0)
            if b[0].gen < 5:  # the switch goes on once the Pokemon that Pursuit felled has fainted
                for k in range(b[0].queue_length[i], 0, -1):
                    place_action(b, i, k, queued(b, i, k - 1))
                place_action(b, i, 0, a)
                b[0].queue_length[i] = b[0].queue_length[i] + 1
    elif kind == RUN_SWITCH and b[0].gen > 4:
        run_switch_modern(b, i, s)
    elif kind == RUN_SWITCH:
        sort_entry(b, i, s)
        run_switch(b, i, s, a[5] != 0)
    elif kind == BEFORE_TURN:
        before_turn(b, i)
    else:
        clear_active_move(b, i, True)
        update_speed(b, i)
        write(b, i, T.phase, -1, 0, -1, 0, 0)
        residual(b, i)
        if b[0].ended[i] == 0:
            write(b, i, T.upkeep, -1, 0, -1, 0, 0)
    finish_action(b, i, kind, s)


@wp.func(inline=False)
def turn_loop(b: Batch, i: int):
    """``turnLoop``, up to the next request or the end of the battle"""
    if b[0].mid_turn[i] == 0:
        b[0].mid_turn[i] = 1
        for k in range(b[0].queue_length[i], 0, -1):
            place_action(b, i, k, queued(b, i, k - 1))
        place_action(b, i, 0, Action(BEFORE_TURN, 0, 1, -1, -1, 0))
        n = b[0].queue_length[i] + 1
        place_action(b, i, n, Action(RESIDUAL, 0, 1, -1, -1, 0))
        b[0].queue_length[i] = n + 1
    while b[0].queue_length[i] > 0:
        a = queued(b, i, 0)
        remove_action(b, i, 0)
        run_action(b, i, a)
        if b[0].ended[i] != 0 or b[0].request[0, i] != WAIT or b[0].request[1, i] != WAIT:
            return
    end_turn(b, i)
    b[0].mid_turn[i] = 0


# Choices


@wp.func
def usable(b: Batch, i: int, s: int, k: int) -> bool:
    return b[0].slot_move[s, k, i] >= 0 and b[0].slot_pp[s, k, i] > 0 and b[0].slot_disabled[s, k, i] == 0


@wp.func
def z_move(b: Batch, i: int, s: int, row: int) -> int:
    """``getZMove``: the Z-Move that a move becomes with the item held, itself for most status moves, or -1"""
    item = held(b, i, s)
    if b[0].item_table[item, IC.z_from] != 0:
        return wp.where(row + 1 == b[0].item_table[item, IC.z_from], b[0].item_table[item, IC.z_move] - 1, -1)
    kind = b[0].move[row, C.type]
    if b[0].item_table[item, IC.z_type] != 1 + kind:
        return -1
    return wp.where(b[0].move[row, C.category] == 2, row, b[0].z_by_type[kind])


@wp.func
def z_ready(b: Batch, i: int, s: int) -> int:
    """``canZMove``: bits of the moves that can be used as Z-Moves"""
    item = held(b, i, s)
    forme = b[0].forme[s, i]
    if b[0].z_used[s, i] != 0 or b[0].item_table[item, IC.crystal] == 0 or (b[0].transformed[s, i] != 0 and b[0].species_table[forme, 12] != 0):
        return 0
    if b[0].z_users[item, 0] >= 0:
        fits = bool(False)
        for k in range(Z_USERS):
            fits = fits or b[0].z_users[item, k] == forme
        if not fits:
            return 0
    ready = int(0)
    for k in range(MOVES):
        row = b[0].slot_move[s, k, i] + 0
        if row >= 0 and b[0].slot_pp[s, k, i] > 0:
            if z_move(b, i, s, row) >= 0:
                ready += 1 << k
    return ready


@wp.func(inline=False)
def special_way(b: Batch, i: int, s: int) -> int:
    """The one way, or 0, that the active Pokemon can use a move besides plainly"""
    if usable(b, i, s, 0) or usable(b, i, s, 1) or usable(b, i, s, 2) or usable(b, i, s, 3):
        return way_on_offer(b, i, s)
    return 0


@wp.func(inline=False)
def way_on_offer(b: Batch, i: int, s: int) -> int:
    """The same as the player is told, who may not know that all moves are disabled"""
    if b[0].gen < 6 or locked_move(b, i, s) != -1:
        return 0
    if b[0].can_mega[s, active(b, i, s), i] != 0:
        return MEGA_WAY
    if b[0].gen == 7:
        able = usable(b, i, s, 0) or usable(b, i, s, 1) or usable(b, i, s, 2) or usable(b, i, s, 3)
        return wp.where(able and z_ready(b, i, s) != 0, Z_WAY, 0)
    if b[0].gen == 8 and b[0].dynamax_used[s, i] == 0:
        looks = seen_species(b, i, s, b[0].forme[s, i])
        barred = b[0].species_table[b[0].forme[s, i], 12] + b[0].species_table[b[0].forme[s, i], 13] + b[0].species_table[looks, 13]
        if barred != 0 or b[0].item_table[held(b, i, s), IC.crystal] != 0:
            return 0
        for k in range(MOVES):
            if not max_disabled(b, i, s, k):
                return DYNAMAX_WAY
        return 0
    if b[0].gen == 9 and b[0].tera_used[s, i] == 0:
        slot = active(b, i, s)  # an older trainer's Mega Stone or Z-Crystal rules it out for good; nobody uses the Z-Move, so it is not offered
        if b[0].item_table[b[0].start_item[s, slot, i], IC.crystal] != 0 or mega_forme(b, i, s, slot) != 0:
            return 0
        number = b[0].species_table[b[0].forme[s, i], 0]
        if b[0].transformed[s, i] == 0 or (number != 1017 and number != 1024):
            return TERA_WAY
    return 0


@wp.func(inline=False)
def mega_forme(b: Batch, i: int, s: int, slot: int) -> int:
    """``canMegaEvo``, which Showdown settles when it makes the Pokemon"""
    if b[0].gen < 6:
        return 0
    species = b[0].start_species[s, slot, i]
    item = b[0].start_item[s, slot, i]
    if species == S.rayquaza and b[0].gen < 8 and b[0].item_table[item, IC.crystal] == 0:
        for k in range(MOVES):
            if b[0].start_moves[s, slot, k, i] == M.dragonascent:
                return S.rayquazamega
    into = b[0].item_table[item, IC.mega]
    if into != 0 and into != species and b[0].item_table[item, IC.mega_of] == b[0].species_table[species, 0]:
        return into
    return 0


@wp.func
def must_fight(b: Batch, i: int, s: int) -> bool:
    """Whether the player of Gen 1 is offered a single move: the one the Pokemon is locked into, or "Fight" if it cannot move"""
    SLP; FRZ  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if locked_move(b, i, s) != -1 or status(b, i, s) == SLP or status(b, i, s) == FRZ:
        return True
    return b[0].maybe_locked[s, i] == 0 and (only_move(b, i, s) != -1 or has(b, i, s, V.partiallytrapped))


@wp.func(inline=False)
def commit_move(b: Batch, i: int, s: int, choice: int) -> int:
    """``commitChoices`` of Gen 1, which keeps the move chosen last apart from the one that the foe takes it to be. A Pokemon always uses the
    former."""
    SLP; FRZ; NO_MOVE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if only_move(b, i, s) == -1 and status(b, i, s) != SLP and status(b, i, s) != FRZ:
        row = M.struggle + 0
        if has(b, i, s, V.partiallytrapped):
            row = CANNOT_MOVE
        elif usable(b, i, s, choice):
            row = b[0].slot_move[s, choice, i] + 0
            b[0].selected_slot[s, i] = choice
            kind = b[0].move[row, C.type]
            b[0].counterable[s, i] = int((kind == b[0].normal or kind == b[0].fighting) and b[0].move[row, C.power] > 0)
        b[0].selected[s, i] = row
        b[0].enemy_selected[s, i] = row
    else:
        row = b[0].slot_move[s, b[0].selected_slot[s, i], i] + 0
        if row < 0:  # Transform copied a Pokemon with fewer moves: the game reads an empty slot here, where Showdown fails
            row = NO_MOVE + 0
        b[0].enemy_selected[s, i] = row
    return b[0].selected[s, i] + 0


@wp.func(inline=False)
def legal(b: Batch, i: int, s: int, option: int) -> bool:
    """Whether a side may choose this action now. Action 0 is also the move a Pokemon is locked into, and Struggle when it has no other."""
    request = b[0].request[s, i]
    if request == WAIT:
        return False
    action = int(option)
    if option >= MOVES + TEAM:
        if (option - MOVES - TEAM) // MOVES + 1 != special_way(b, i, s):
            return False
        action = (option - MOVES - TEAM) % MOVES
        if (option - MOVES - TEAM) // MOVES + 1 == DYNAMAX_WAY:
            return request == MOVE and not max_disabled(b, i, s, action)
        if (option - MOVES - TEAM) // MOVES + 1 == Z_WAY:  # of a move that is disabled, too
            return request == MOVE and ((z_ready(b, i, s) >> action) & 1) != 0
    if action < MOVES:
        if request != MOVE:
            return False
        if b[0].gen == 1:
            if must_fight(b, i, s):
                return action == 0
        elif only_move(b, i, s) != -1:
            return action == 0
        none = not (usable(b, i, s, 0) or usable(b, i, s, 1) or usable(b, i, s, 2) or usable(b, i, s, 3))
        return usable(b, i, s, action) or (action == 0 and none)
    position = action - MOVES
    if position == 0 or position >= b[0].size[s, i] or (request == MOVE and b[0].trapped[s, i] != 0):
        return False
    if request == SWITCH and has(b, i, s, V.revivalblessing):  # the choice is whom to bring back
        return b[0].fainted[s, b[0].order[s, position, i], i] != 0
    return b[0].hp[s, b[0].order[s, position, i], i] > 0


@wp.func
def chosen_move(b: Batch, i: int, s: int, action: int) -> int:
    locked = only_move(b, i, s)
    if locked != -1:
        return locked
    if usable(b, i, s, action):
        return b[0].slot_move[s, action, i]
    return M.struggle


@wp.func
def add_action(b: Batch, i: int, a: Action):
    n = b[0].queue_length[i]
    place_action(b, i, n, a)
    b[0].queue_length[i] = n + 1


@wp.func
def resolve(b: Batch, i: int, s: int, request: int, option: int):
    """``resolveAction``"""
    slot = active(b, i, s)
    choice = int(option)
    way = int(0)
    if option >= MOVES + TEAM:
        way = (option - MOVES - TEAM) // MOVES + 1
        choice = (option - MOVES - TEAM) % MOVES
    if choice >= MOVES and request == SWITCH and has(b, i, s, V.revivalblessing):
        b[0].switch_flag[s, i] = 0
        add_action(b, i, Action(REVIVE, 0, action_speed(b, i, s), s, slot, b[0].order[s, choice - MOVES, i]))
        return
    if choice >= MOVES:
        speed = action_speed(b, i, s)
        flag = b[0].switch_flag[s, i]
        b[0].switch_flag[s, i] = 0
        target = b[0].order[s, choice - MOVES, i] + 8 * wp.max(flag - 1, 0)
        add_action(b, i, Action(wp.where(request == SWITCH, INSTASWITCH, SWITCH_OUT), 0, speed, s, slot, target))
        return
    if b[0].gen == 1:
        row = commit_move(b, i, s, choice)
        priority = 0
        if row >= 0:
            priority = 10 * b[0].move[row, C.priority]
        add_action(b, i, Action(USE_MOVE, priority, action_speed(b, i, s), s, slot, row))
        return
    row = chosen_move(b, i, s, choice)
    if row == M.struggle and not (usable(b, i, s, 0) or usable(b, i, s, 1) or usable(b, i, s, 2) or usable(b, i, s, 3)):
        way = 0
    b[0].way[s, i] = 0
    ordered = row + 0  # the move whose priority counts
    if way == Z_WAY:
        b[0].way[s, i] = way
        row = b[0].slot_move[s, choice, i] + 0
        ordered = z_move(b, i, s, row)
    if way == DYNAMAX_WAY:
        row = b[0].slot_move[s, choice, i] + 0
    before = (row == M.focuspunch and b[0].gen < 5) or row == M.pursuit or ((row == M.counter or row == M.mirrorcoat) and b[0].gen > 2)
    if row == M.struggle:
        way = 0
    grows = way == DYNAMAX_WAY
    if grows or (has(b, i, s, V.dynamax) and row >= 0 and row != M.struggle and locked_move(b, i, s) == -1):
        way = DYNAMAX_WAY
        b[0].way[s, i] = way
        ordered = ordered_row(b, i, s, row)
    waits = way == MEGA_WAY and b[0].gen == 7  # the move gets its place in the order after the Mega Evolution
    if way == MEGA_WAY and sky_dropped(b, i, s):
        way = 0
    charge = b[0].gen > 4 and (row == M.focuspunch or row == M.beakblast or row == M.shelltrap or row == M.chillyreception)
    if way == Z_WAY or way == DYNAMAX_WAY:
        before = False
        charge = False
    speeds = wp.vec3i(0, 0, 0)  # worked out in this order, as each can draw, but queued in the opposite one
    if before:
        speeds[0] = action_speed(b, i, s)
    if way == MEGA_WAY or way == TERA_WAY or grows:
        speeds[1] = action_speed(b, i, s)
    if charge:
        speeds[2] = action_speed(b, i, s)
        add_action(b, i, Action(CHARGE_MOVE, 0, speeds[2], s, slot, row))
    if way == MEGA_WAY or way == TERA_WAY:
        add_action(b, i, Action(wp.where(way == MEGA_WAY, MEGA_EVOLVE, TERASTALLIZE), 0, speeds[1], s, slot, 0))
    if grows:
        add_action(b, i, Action(DYNAMAX, 0, speeds[1], s, slot, 0))
    if before:
        add_action(b, i, Action(BEFORE_MOVE, 0, speeds[0], s, slot, row))
    if b[0].gen > 4:
        early = head_start(b, i, s, row)
        if waits:
            b[0].deferred[s, i] = 10 + early
            add_action(b, i, Action(USE_MOVE, 0, 0, s, slot, row))
            return
        add_action(b, i, Action(USE_MOVE, move_priority(b, i, s, ordered) + early, action_speed(b, i, s), s, slot, row))
        return
    late = int(0)
    if (held(b, i, s) == I.laggingtail or held(b, i, s) == I.fullincense) and not ignores_item(b, i, s):
        late = 2
    elif has_ability(b, i, s, A.stall):
        late = 1
    priority = 0
    if row >= 0:
        priority = 10 * b[0].move[row, C.priority]
    if late > 0:
        order = -speed_stat(b, i, s)
    else:
        order = action_speed(b, i, s)
    add_action(b, i, Action(USE_MOVE, priority - late, order, s, slot, row))


@wp.func
def choose(b: Batch, i: int, first: int, second: int):
    """``commitChoices``: queue both sides' choices ahead of what is left of the turn, and play until the next request"""
    b[0].log_length[i] = 0
    b[0].last_line[i] = -1
    if b[0].ended[i] != 0:
        return
    update_speed(b, i)
    choices = wp.vec2i(first, second)
    waiting = b[0].queue_length[i] + 0
    for s in range(2):
        request = b[0].request[s, i] + 0
        b[0].request[s, i] = WAIT
        if request == MOVE:
            b[0].called_up[s, i] = 0
        if request == MOVE or (request == SWITCH and choices[s] >= MOVES):
            resolve(b, i, s, request, choices[s])
    sort_queue(b, i, waiting)
    total = b[0].queue_length[i] + 0
    for turn in range(waiting):  # the new actions go first
        a = queued(b, i, 0)
        remove_action(b, i, 0)
        place_action(b, i, total - 1, a)
        b[0].queue_length[i] = total
    turn_loop(b, i)


@wp.func(inline=False)
def start_battle(b: Batch, i: int):
    """``start``: full health, then both leads enter."""
    for s in range(2):
        for slot in range(b[0].size[s, i]):
            b[0].gender[s, slot, i] = b[0].start_gender[s, slot, i]
            if b[0].start_gender[s, slot, i] < 0:
                b[0].gender[s, slot, i] = 1 + roll(b, i, 2)
    if b[0].preview != 0:  # Showdown sorts the choices of Team Preview by place, then Speed, and draws for ties
        for place in range(wp.min(b[0].size[0, i], b[0].size[1, i])):
            one = b[0].start_order[0, place, i]
            two = b[0].start_order[1, place, i]
            if spread_stat(b, i, 0, one, b[0].start_species[0, one, i], SPE) == spread_stat(b, i, 1, two, b[0].start_species[1, two, i], SPE):
                roll(b, i, 2)
    for s in range(2):
        for slot in range(TEAM):
            b[0].species[s, slot, i] = b[0].start_species[s, slot, i]
            b[0].item[s, slot, i] = b[0].start_item[s, slot, i]
            b[0].base_ability[s, slot, i] = b[0].start_ability[s, slot, i]
            b[0].marks[s, slot, i] = 0
            b[0].spent[s, slot, i] = 0
            wolf = b[0].start_species[s, slot, i] == S.zacian and b[0].start_item[s, slot, i] == I.rustedsword
            hound = b[0].start_species[s, slot, i] == S.zamazenta and b[0].start_item[s, slot, i] == I.rustedshield
            if slot < b[0].size[s, i] and (wolf or hound):  # they start out crowned
                b[0].species[s, slot, i] = wp.where(wolf, S.zaciancrowned, S.zamazentacrowned)
                b[0].base_ability[s, slot, i] = wp.where(wolf, A.intrepidsword, A.dauntlessshield)
            b[0].max_hp[s, slot, i] = 0
            if slot < b[0].size[s, i]:
                b[0].max_hp[s, slot, i] = full_hp(b, i, s, slot)
            b[0].hp[s, slot, i] = b[0].max_hp[s, slot, i]
            if b[0].start_hp[s, slot, i] >= 0:
                b[0].hp[s, slot, i] = wp.min(b[0].start_hp[s, slot, i], b[0].max_hp[s, slot, i])
            b[0].status[s, slot, i] = 0
            b[0].carried[s, slot, i] = 0
            b[0].status_time[s, slot, i] = 0
            b[0].fainted[s, slot, i] = int(slot < b[0].size[s, i] and b[0].hp[s, slot, i] == 0)
            b[0].knocked_off[s, slot, i] = 0
            b[0].kept_item[s, slot, i] = 0
            b[0].times_attacked[s, slot, i] = 0
            b[0].ate_berry[s, slot, i] = 0
            b[0].disguise[s, slot, i] = 0
            b[0].order[s, slot, i] = slot
            if b[0].preview != 0:
                b[0].order[s, slot, i] = b[0].start_order[s, slot, i]
            for k in range(MOVES):
                row = b[0].start_moves[s, slot, k, i]
                if row == M.ironhead and b[0].species[s, slot, i] != b[0].start_species[s, slot, i]:
                    row = wp.where(wolf, M.behemothblade, M.behemothbash)
                b[0].moves[s, slot, k, i] = row
                b[0].pp[s, slot, k, i] = 0
                if row >= 0:
                    b[0].pp[s, slot, k, i] = b[0].move[row, C.pp]
                    if b[0].start_pp[s, slot, k, i] >= 0:
                        b[0].pp[s, slot, k, i] = wp.min(b[0].start_pp[s, slot, k, i], b[0].move[row, C.pp])
        for c in range(b[0].on.shape[1]):
            b[0].on[s, c, i] = 0
        b[0].left[s, i] = b[0].size[s, i]
        for slot in range(TEAM):
            b[0].left[s, i] = b[0].left[s, i] - b[0].fainted[s, slot, i]
        b[0].request[s, i] = WAIT
        b[0].last_item[s, i] = 0
        b[0].in_play[s, i] = 0
        b[0].speed[s, i] = 0
        b[0].ability_data[s, i] = 0
        b[0].skip_switch_out[s, i] = 0
        for slot in range(TEAM):
            b[0].can_mega[s, slot, i] = 0
            if slot < b[0].size[s, i]:
                b[0].can_mega[s, slot, i] = mega_forme(b, i, s, slot)
        b[0].deferred[s, i] = 0
        b[0].z_used[s, i] = 0
        b[0].dynamax_used[s, i] = 0
        b[0].way[s, i] = 0
        b[0].way_now[i] = 0
        b[0].tera[s, i] = 0
        b[0].tera_used[s, i] = 0
        b[0].stellar_used[s, i] = 0
        b[0].tera_shown[s, i] = 0
        b[0].total_fainted[s, i] = b[0].size[s, i] - b[0].left[s, i]  # those that the League carried over
        b[0].fainted_now[s, i] = 0
        b[0].fainted_before[s, i] = 0
        b[0].called_up[s, i] = 0
        b[0].selected[s, i] = NO_MOVE
        b[0].enemy_selected[s, i] = NO_MOVE
        b[0].selected_slot[s, i] = 0
        b[0].counterable[s, i] = 0
        b[0].enemy_counterable[s, i] = 0
        b[0].maybe_locked[s, i] = 0
        for slot in range(TEAM):
            b[0].doll_broke[s, slot, i] = 0
    b[0].last_damage[i] = 0
    b[0].last_success[i] = -1
    b[0].claw[i] = 0
    b[0].weather[i] = 0
    b[0].terrain[i] = 0
    b[0].priority_now[i] = 0
    b[0].moving[i] = 0
    b[0].user[i] = 0
    b[0].aim[i] = 0
    b[0].absent[i] = 0
    b[0].battle_last_move[i] = -1
    b[0].queue_length[i] = 0
    b[0].faints[i] = 0
    b[0].clock[i] = 0
    b[0].problem[i] = 0
    b[0].log_length[i] = 0
    b[0].last_line[i] = -1
    b[0].hinted[i] = 0
    b[0].turn[i] = 0
    b[0].mid_turn[i] = 1
    b[0].ended[i] = 0
    b[0].winner[i] = -1
    for s in range(2):
        for place in range(b[0].size[s, i]):
            slot = b[0].order[s, place, i]
            if b[0].species[s, slot, i] != b[0].start_species[s, slot, i] and b[0].start_ability[s, slot, i] == A.neutralizinggas:
                write(b, i, T.gas_end, 16 * s + slot, 0, -1, 0, 0)  # the crown takes the place of its ability
    for s in range(2):  # carried statuses begin anew before the leads enter
        for slot in range(b[0].size[s, i]):
            ill = b[0].start_status[s, slot, i]
            if ill != 0 and b[0].fainted[s, slot, i] == 0:
                b[0].status[s, slot, i] = ill
                b[0].carried[s, slot, i] = 1
                write(b, i, T.status, 16 * s + slot, 0, -1, 0, 0)
                if ill == SLP:
                    b[0].status_time[s, slot, i] = sleep_turns(b, i)
                    b[0].sleep_time[s, slot, i] = wp.where(b[0].gen < 4, 0, b[0].status_time[s, slot, i])
                if ill == FRZ and b[0].species[s, slot, i] == S.shayminsky:  # ``thaw_shaymin`` on the bench
                    b[0].species[s, slot, i] = S.shaymin
                    b[0].base_ability[s, slot, i] = A.naturalcure
                    write(b, i, T.details, 16 * s + slot, 0, -1, S.shaymin, 0)
                    write(b, i, T.forme, 16 * s + slot, 0, -1, S.shaymin, 0)
    for s in range(2):
        clear_volatile(b, i, s, True, False)
        count_of_old(b, i, s, False)
        b[0].in_play[s, i] = 1
        b[0].active_turns[s, i] = 0
        b[0].move_actions[s, i] = 0
        b[0].clock[i] = b[0].clock[i] + 1
        b[0].item_order[s, i] = b[0].clock[i]
        for k in range(MOVES):
            b[0].slot_used[s, k, i] = 0
            b[0].slot_disabled[s, k, i] = 0
        seen = put_on_disguise(b, i, s)
        say(b, i, T.switch, s, value=seen)
        b[0].speed[s, i] = action_speed(b, i, s)
        speed = action_speed(b, i, s)
        insert_action(b, i, Action(RUN_SWITCH, 0, speed, s, 0, 0))
    if b[0].gen < 5:
        each_update(b, i)
    turn_loop(b, i)
