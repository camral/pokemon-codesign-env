"""What moves, abilities and items do to a Pokemon: damage, healing, stat stages, statuses, volatiles, weather, items, fainting.

Effects are named by id: ``effect`` is what causes a change (0 for nothing in particular), ``source`` the side that causes it, or -1.
Functions that can fail return Showdown's result: TRUE, FALSE, NULL (fails without a message), UNDEF or an amount.
"""

import warp as wp

from .events import *  # noqa: F403
from .state import *  # noqa: F403
from .tables import EV, FALSE_SWIPE_ROW

# Showdown's action orders, which also name the action
INSTASWITCH, BEFORE_TURN, BEFORE_MOVE, RUN_SWITCH, SWITCH_OUT, USE_MOVE, CUSTAP, RESIDUAL = 3, 4, 5, 101, 103, 200, 201, 300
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
def will_move(b: Batch, i: int, s: int) -> int:
    """``willMove``: the place in the queue of a Pokemon's move, or -1"""
    slot = active(b, i, s)
    if b[0].fainted[s, slot, i] != 0:
        return -1
    for k in range(b[0].queue_length[i]):
        if b[0].queue[0, k, i] == USE_MOVE and b[0].queue[3, k, i] == s and b[0].queue[4, k, i] == slot:
            return k
    return -1


@wp.func
def will_act(b: Batch, i: int) -> bool:
    for k in range(b[0].queue_length[i]):
        kind = b[0].queue[0, k, i]
        if kind == USE_MOVE or kind == SWITCH_OUT or kind == INSTASWITCH:
            return True
    return False


@wp.func
def remove_action(b: Batch, i: int, place: int):
    for k in range(place + 1, b[0].queue_length[i]):
        place_action(b, i, k - 1, queued(b, i, k))
    b[0].queue_length[i] = b[0].queue_length[i] - 1


# Weather


@wp.func(inline=False)
def weather_change(b: Batch, i: int, s: int):
    """The ``WeatherChange`` event for one Pokemon: Forecast and Flower Gift"""
    ability = b[0].ability[s, i]
    if (ability != A.forecast and ability != A.flowergift) or ignores_ability(b, i, s) or b[0].transformed[s, i] != 0 or hp(b, i, s) == 0:
        return
    base = b[0].species_table[b[0].species[s, active(b, i, s), i], 0]
    sky = weather(b, i)
    if ability == A.flowergift and base == 421:
        forme = wp.where(sky == V.sunnyday, S.cherrimsunshine, S.cherrim)
        if b[0].forme[s, i] != forme:
            set_forme(b, i, s, forme)
    if ability == A.forecast and base == 351:
        forme = int(S.castform)
        if sky == V.sunnyday:
            forme = S.castformsunny
        elif sky == V.raindance:
            forme = S.castformrainy
        elif sky == V.hail:
            forme = S.castformsnowy
        if b[0].forme[s, i] != forme:
            set_forme(b, i, s, forme)


@wp.func
def each_weather_change(b: Batch, i: int):
    first = first_active(b, i)
    for k in range(2):
        s = next_active(first, k)
        if s >= 0:
            weather_change(b, i, s)


@wp.func(inline=False)
def set_weather(b: Batch, i: int, sky: int, source: int, by_ability: bool) -> int:
    """``setWeather``. Weather from an ability has no end."""
    if b[0].weather[i] == sky:
        if not by_ability or b[0].turns[0, sky - CB, i] == 0:
            return FALSE
    turns = int(5)
    if (sky == V.raindance and has_item(b, i, source, I.damprock)) or (sky == V.sunnyday and has_item(b, i, source, I.heatrock)):
        turns = 8
    if (sky == V.sandstorm and has_item(b, i, source, I.smoothrock)) or (sky == V.hail and has_item(b, i, source, I.icyrock)):
        turns = 8
    if by_ability:
        turns = 0
    if b[0].weather[i] != 0:
        drop(b, i, 0, b[0].weather[i])
    b[0].weather[i] = sky
    put(b, i, 0, sky, turns)
    each_weather_change(b, i)
    return TRUE


@wp.func
def clear_weather(b: Batch, i: int):
    drop(b, i, 0, b[0].weather[i])
    b[0].weather[i] = 0
    each_weather_change(b, i)


# Leaving the field and fainting


@wp.func(inline=False)
def end_ability(b: Batch, i: int, s: int):
    """The ability's ``End``"""
    ability = b[0].ability[s, i]
    if ability == A.airlock or ability == A.cloudnine:
        b[0].ability_data[s, i] = 1
        each_weather_change(b, i)
    elif hp(b, i, s) > 0 and ability == A.flashfire:
        drop(b, i, s, V.flashfire)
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
    if first < 0 or first == M.sketch or first == M.trumpcard or row == M.sketch:
        return b[0].move[row, C.base_pp]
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
        if has(b, i, s, V.trapper):
            drop(b, i, foe, V.trapped)
        if has(b, i, s, V.trapped):
            drop(b, i, foe, V.trapper)
    for c in range(FIRST_VOLATILE, FIRST_VOLATILE + VOLATILE_COUNT):
        if not passed or b[0].no_copy[c] != 0:
            b[0].on[s, c, i] = 0
    if flags:
        b[0].switch_flag[s, i] = 0
        b[0].force_switch[s, i] = 0
    base_moves(b, i, s)
    b[0].transformed[s, i] = 0
    b[0].ability[s, i] = b[0].base_ability[s, slot, i]
    b[0].hidden_type_now[s, i] = b[0].hidden_type[s, slot, i]
    b[0].hidden_power_now[s, i] = b[0].hidden_power[s, slot, i]
    b[0].last_move[s, i] = -1
    b[0].last_used[s, i] = -1
    b[0].result[s, i] = 0
    b[0].last_result[s, i] = 0
    b[0].hurt_this_turn[s, i] = 0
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
def check_win(b: Batch, i: int):
    if b[0].ended[i] != 0 or (b[0].left[0, i] > 0 and b[0].left[1, i] > 0):
        return
    b[0].ended[i] = 1
    b[0].winner[i] = -1
    if b[0].left[0, i] > 0:
        b[0].winner[i] = 0
    if b[0].left[1, i] > 0:
        b[0].winner[i] = 1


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
        slot = active(b, i, s)
        if b[0].fainted[s, slot, i] != 0:
            continue
        b[0].left[s, i] = b[0].left[s, i] - 1
        delayed = effect == FX.move + M.futuresight or effect == FX.move + M.doomdesire
        if source >= 0 and source != s and is_move(effect) and not delayed:
            if has(b, i, s, V.destinybond):
                faint(b, i, source, -1, V.destinybond)
            if has(b, i, s, V.grudge) and not fainted(b, i, source) and b[0].last_move[source, i] >= 0:
                k = find_move(b, i, source, b[0].last_move[source, i])
                if k >= 0:
                    set_pp(b, i, source, k, 0)
        end_ability(b, i, s)
        clear_volatile(b, i, s, False, False)
        b[0].fainted[s, slot, i] = 1
        b[0].in_play[s, i] = 0
        if b[0].faints[i] > left:
            must_check = 1
    if must_check != 0:
        check_win(b, i)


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
def try_heal(b: Batch, i: int, s: int, source: int, effect: int, amount: int) -> int:
    """The ``TryHeal`` event: the amount, FALSE under Heal Block, or, for Liquid Ooze, minus 10 minus the damage to do"""
    h = collect(b, i, EV.TryHeal, s, source)
    if h.n == 0:
        return amount
    h = sort(b, i, h)
    value = int(amount)
    drains = effect == FX.drain or effect == V.leechseed
    for k in range(h.n):
        handler = effect_of(h, k)
        if skipped(b, i, handler, holder_of(h, k)):
            continue
        if handler == I.bigroot and (drains or effect == V.ingrain or effect == V.aquaring):
            value = value * 13 // 10
        elif handler == V.healblock and (drains or effect == V.wish):
            return FALSE
        elif handler == A.liquidooze and drains and not (b[0].moving[i] != 0 and mv(b, i, C.row) == M.dreameater):
            return -10 - value
    return value


@wp.func
def gain_hp(b: Batch, i: int, s: int, amount: int) -> int:
    """``heal`` after its event: the HP gained, FALSE if the Pokemon is fainted or has them all"""
    slot = active(b, i, s)
    if amount < 0:
        return amount
    if b[0].hp[s, slot, i] == 0 or b[0].hp[s, slot, i] >= b[0].max_hp[s, slot, i]:
        return FALSE
    gained = wp.min(amount, b[0].max_hp[s, slot, i] - b[0].hp[s, slot, i])
    b[0].hp[s, slot, i] = b[0].hp[s, slot, i] + gained
    return gained


@wp.func(inline=False)
def heal_plain(b: Batch, i: int, s: int, amount: int, effect: int) -> int:
    """``heal`` for effects Liquid Ooze does not turn around. An amount below 1 counts as 1."""
    return gain_hp(b, i, s, try_heal(b, i, s, -1, effect, wp.max(amount, 1)))


@wp.func
def damage_event(b: Batch, i: int, s: int, source: int, effect: int, amount: int) -> int:
    """The ``Damage`` event"""
    h = collect(b, i, EV.Damage, s, source)
    if effect == FX.move + M.falseswipe:
        h = add_row(b, i, h, FALSE_SWIPE_ROW, ON, effect, s, b[0].speed[s, i])
    if h.n == 0:
        return amount
    h = sort(b, i, h)
    value = int(amount)
    for k in range(h.n):
        handler = effect_of(h, k)
        if handler < FX.move:
            if skipped(b, i, handler, holder_of(h, k)):
                continue
        fatal = value >= hp(b, i, s)
        if handler == A.magicguard:
            if not is_move(effect):
                return FALSE
        elif handler == A.poisonheal:
            if effect == V.psn or effect == V.tox:
                heal_plain(b, i, s, max_hp(b, i, s) // 8, A.poisonheal)
                return FALSE
        elif handler == A.heatproof:
            if effect == V.brn:
                value = wp.max(value // 2, 1)
        elif handler == A.rockhead:
            if effect == FX.recoil and mv(b, i, C.row) != M.struggle:
                return NULL
        elif handler == A.gluttony:
            b[0].ability_data[s, i] = 1
        elif handler == A.damp:
            if effect == A.aftermath:
                return FALSE
        elif handler == V.focussash:
            if is_move(effect) and fatal:
                set_data(b, i, s, V.focussash, 1)
                value = hp(b, i, s) - 1
        elif handler == V.endure:
            if is_move(effect) and fatal:
                value = hp(b, i, s) - 1
        elif handler == I.focusband:
            lucky = roll(b, i, 10) == 0
            if lucky and fatal and is_move(effect):
                value = hp(b, i, s) - 1
        elif handler == V.bide:
            if is_move(effect) and source >= 0:
                set_data(b, i, s, V.bide, data(b, i, s, V.bide) + value)
                b[0].extra[s, V.bide - CB, i] = 1 + source
                b[0].by[s, V.bide - CB, i] = active(b, i, source)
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
    value = damage_event(b, i, s, source, effect, wp.max(amount, 1))
    if value < 0:
        return value
    done = 0
    if value > 0:
        done = lose_hp(b, i, s, value, source, effect)
    if done != 0:
        b[0].hurt_this_turn[s, i] = hp(b, i, s)
    if now and done > 0 and hp(b, i, s) == 0:
        faint_messages(b, i, True, True)
    return done


@wp.func(inline=False)
def direct_damage(b: Batch, i: int, s: int, amount: int):
    """``directDamage``: nothing can change it"""
    lose_hp(b, i, s, wp.max(amount, 1), s, 0)


@wp.func(inline=False)
def heal(b: Batch, i: int, s: int, amount: int, source: int, effect: int) -> int:
    """``heal`` for drained HP, which Liquid Ooze turns into damage"""
    value = try_heal(b, i, s, source, effect, wp.max(amount, 1))
    if value <= -10:
        damage(b, i, s, -10 - value, source, A.liquidooze, True)
        return 0
    return gain_hp(b, i, s, value)


# Stat stages


@wp.func
def boost(b: Batch, i: int, s: int, change: Stages, source: int) -> int:
    """``boost``: TRUE if any stage changed, else NULL"""
    if hp(b, i, s) == 0:
        return 0
    keeps = int(0)  # bits of the stats that cannot fall
    if source >= 0 and source != s:
        ability = b[0].ability[s, i]
        if ability == A.clearbody or ability == A.whitesmoke:
            keeps = 127
        elif ability == A.hypercutter:
            keeps = 1 << ATK
        elif ability == A.keeneye:
            keeps = 1 << ACCURACY
        if keeps != 0:
            if skipped(b, i, ability, s):
                keeps = 0
        if has(b, i, s, V.mist):
            keeps = 127
    result = int(NULL)
    for stat in range(7):
        by = change[stat]
        old = b[0].boosts[s, stat, i] + 0
        if by < 0 and ((keeps >> stat) & 1) != 0:
            continue
        new = wp.clamp(old + by, -6, 6)
        if new != old:
            b[0].boosts[s, stat, i] = new
            result = TRUE
    return result


@wp.func(inline=False)
def boost_one(b: Batch, i: int, s: int, stat: int, by: int, source: int) -> int:
    change = Stages()
    change[stat] = by
    return boost(b, i, s, change, source)


# Items


@wp.func
def cure_status(b: Batch, i: int, s: int) -> bool:
    slot = active(b, i, s)
    if b[0].hp[s, slot, i] == 0 or b[0].status[s, slot, i] == 0:
        return False
    if b[0].status[s, slot, i] == SLP:
        drop(b, i, s, V.nightmare)
    b[0].status[s, slot, i] = 0
    return True


@wp.func(inline=False)
def after_use_item(b: Batch, i: int, s: int, item: int):
    """The item is gone for good: Recycle can bring it back, and Unburden starts."""
    b[0].last_item[s, i] = item
    b[0].item[s, active(b, i, s), i] = 0
    if has_ability(b, i, s, A.unburden) and hp(b, i, s) > 0 and not has(b, i, s, V.unburden):
        condition_immune(b, i, s, V.unburden)  # asked for every volatile: its handlers can draw
        put(b, i, s, V.unburden, 0)


@wp.func
def use_item(b: Batch, i: int, s: int) -> bool:
    """``useItem`` for an item without a Use effect"""
    item = held(b, i, s)
    if hp(b, i, s) == 0 or item == 0 or b[0].in_play[s, i] == 0:
        return False
    after_use_item(b, i, s, item)
    return True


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
    return item


@wp.func
def own_take(b: Batch, i: int, item: int) -> bool:
    """The item's own ``TakeItem``: the Griseous Orb stays, and Mail comes off only by force"""
    if item == I.griseousorb:
        return False
    if item == I.mail:
        row = mv(b, i, C.row)
        return b[0].moving[i] != 0 and (row == M.knockoff or row == M.thief or row == M.covet)
    return True


@wp.func(inline=False)
def can_take(b: Batch, i: int, s: int, source: int, item: int) -> bool:
    """The ``TakeItem`` event on side ``s``"""
    ability = b[0].ability[s, i]
    if ability == A.stickyhold or ability == A.multitype or ability == A.unburden:
        if not skipped(b, i, ability, s):
            if ability == A.multitype:
                return False
            if ability == A.stickyhold and (source != s or (b[0].moving[i] != 0 and mv(b, i, C.row) == M.knockoff)):
                return False
            if ability == A.unburden and hp(b, i, s) > 0 and not has(b, i, s, V.unburden):
                condition_immune(b, i, s, V.unburden)  # asked for every volatile: its handlers can draw
                put(b, i, s, V.unburden, 0)
    return own_take(b, i, item)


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
def attract(b: Batch, i: int, s: int, source: int) -> int:
    """Infatuate side ``s``; its Destiny Knot infatuates the other"""
    if hp(b, i, s) == 0 or has(b, i, s, V.attract):
        return FALSE
    if condition_immune(b, i, s, V.attract) or not opposite(b, i, s, source):
        return FALSE
    put(b, i, s, V.attract, 0)
    b[0].by[s, V.attract - CB, i] = active(b, i, source)
    if has_item(b, i, s, I.destinyknot) and source != s and not has(b, i, source, V.attract) and hp(b, i, source) > 0:
        if not condition_immune(b, i, source, V.attract):
            put(b, i, source, V.attract, 0)
            b[0].by[source, V.attract - CB, i] = active(b, i, s)
    return TRUE


@wp.func
def restart_volatile(b: Batch, i: int, s: int, volatile: int, source: int) -> int:
    """Adding a volatile that is there already"""
    c = volatile - CB
    if volatile == V.lockedmove:
        if b[0].extra[s, c, i] >= 2:
            b[0].turns[s, c, i] = 2
        return TRUE
    if volatile == V.stall:
        b[0].data[s, c, i] = wp.min(b[0].data[s, c, i] * 2, 8)
        b[0].turns[s, c, i] = 2
        return TRUE
    if volatile == V.furycutter:
        b[0].data[s, c, i] = wp.min(b[0].data[s, c, i] * 2, 16)
        b[0].turns[s, c, i] = 2
        return TRUE
    if volatile == V.minimize or volatile == V.defensecurl:
        return NULL
    if volatile == V.charge:
        return TRUE
    if volatile == V.healblock:
        if b[0].result[source, i] == 0:
            b[0].result[source, i] = FALSE
        return TRUE
    if volatile == V.powertrick:
        swap_power_trick(b, i, s)
        drop(b, i, s, volatile)
        return TRUE
    if volatile == V.stockpile:
        if b[0].data[s, c, i] >= 3:
            return FALSE
        b[0].data[s, c, i] = b[0].data[s, c, i] + 1
        change = Stages()
        change[DEF] = 1
        change[SPD] = 1
        boost(b, i, s, change, s)
        return TRUE
    return FALSE


@wp.func
def volatile_refused(b: Batch, i: int, s: int, volatile: int, source: int, effect: int) -> bool:
    """The ``TryAddVolatile`` event"""
    if volatile == V.flinch and has(b, i, s, V.focuspunch):
        return True
    ability = b[0].ability[s, i]
    refuses = False
    if volatile == V.flinch:
        refuses = ability == A.innerfocus
    elif volatile == V.confusion:
        refuses = ability == A.owntempo
    elif volatile == V.yawn:
        refuses = ability == A.insomnia or ability == A.vitalspirit or (ability == A.leafguard and weather(b, i) == V.sunnyday)
    if refuses:
        if not skipped(b, i, ability, s):
            return True
    if (volatile == V.confusion or volatile == V.yawn) and has(b, i, s, V.safeguard) and source >= 0 and source != s and effect >= FX.move:
        return True
    return False


@wp.func(inline=False)
def add_volatile(b: Batch, i: int, s: int, volatile: int, source: int, effect: int) -> int:
    """``addVolatile`` with the condition's Start"""
    if hp(b, i, s) == 0:
        return FALSE
    if volatile == V.attract:
        return attract(b, i, s, source)
    if has(b, i, s, volatile):
        return restart_volatile(b, i, s, volatile, source)
    if condition_immune(b, i, s, volatile):
        return FALSE
    if volatile_refused(b, i, s, volatile, source, effect):
        return NULL
    c = volatile - CB
    turns = b[0].duration[c]
    if volatile == V.partiallytrapped:
        turns = 6
        if not has_item(b, i, source, I.gripclaw):
            turns = 3 + roll(b, i, 4)
    elif volatile == V.disable:
        turns = 4 + roll(b, i, 4)
        if will_move(b, i, s) < 0:
            turns += 1
        k = find_move(b, i, s, b[0].last_move[s, i])
        if b[0].last_move[s, i] < 0 or k < 0:
            return FALSE
        if b[0].slot_pp[s, k, i] == 0:
            return FALSE
    elif volatile == V.encore:
        turns = 4 + roll(b, i, 5)
        row = b[0].last_move[s, i]
        k = find_move(b, i, s, row)
        if row < 0 or k < 0:
            return FALSE
        if b[0].slot_pp[s, k, i] <= 0 or b[0].move[row, C.failencore] != 0:
            return FALSE
    elif volatile == V.taunt:
        turns = 3 + roll(b, i, 3)
    elif volatile == V.uproar:
        turns = 3 + roll(b, i, 4)
    elif volatile == V.nightmare:
        if status(b, i, s) != SLP:
            return FALSE
    elif volatile == V.magnetrise:
        if has(b, i, s, V.ingrain) or b[0].ability[s, i] == A.levitate:
            return FALSE
    elif volatile == V.choicelock:
        if b[0].last_move[s, i] < 0:
            return FALSE
    put(b, i, s, volatile, turns)
    if source >= 0:
        b[0].by[s, c, i] = active(b, i, source)
    if volatile == V.confusion:
        b[0].data[s, c, i] = 2 + roll(b, i, 4)
    elif volatile == V.disable or volatile == V.encore or volatile == V.choicelock:
        b[0].data[s, c, i] = b[0].last_move[s, i]
        if volatile == V.encore and b[0].last_move[s, i] == M.pursuit and not has(b, i, s, V.pursuit):
            condition_immune(b, i, s, V.pursuit)
            put(b, i, s, V.pursuit, 1)
    elif volatile == V.lockedmove:
        b[0].extra[s, c, i] = 2 + roll(b, i, 2)
        b[0].data[s, c, i] = effect - FX.move
    elif volatile == V.stall:
        b[0].data[s, c, i] = 2
    elif volatile == V.furycutter:
        b[0].data[s, c, i] = 1
    elif volatile == V.substitute:
        b[0].data[s, c, i] = 100 * (max_hp(b, i, s) // 4)  # hundredths, because Psywave and Metal Burst take fractions
        drop(b, i, s, V.partiallytrapped)
    elif volatile == V.powertrick:
        swap_power_trick(b, i, s)
    elif volatile == V.stockpile:
        b[0].data[s, c, i] = 1
        change = Stages()
        change[DEF] = 1
        change[SPD] = 1
        boost(b, i, s, change, s)
    elif volatile == V.gastroacid:
        end_ability(b, i, s)
    elif volatile == V.counter or volatile == V.mirrorcoat:
        b[0].data[s, c, i] = -1
    return TRUE


@wp.func(inline=False)
def end_stockpile(b: Batch, i: int, s: int):
    if has(b, i, s, V.stockpile) and hp(b, i, s) > 0:
        change = Stages()
        change[DEF] = -data(b, i, s, V.stockpile)
        change[SPD] = -data(b, i, s, V.stockpile)
        boost(b, i, s, change, s)
        drop(b, i, s, V.stockpile)


@wp.func
def set_item(b: Batch, i: int, s: int, item: int) -> bool:
    """``setItem`` with the item's Start"""
    if hp(b, i, s) == 0 or b[0].in_play[s, i] == 0:
        return False
    b[0].item[s, active(b, i, s), i] = item
    b[0].clock[i] = b[0].clock[i] + 1
    b[0].item_order[s, i] = b[0].clock[i]
    start_item(b, i, s)
    return True


@wp.func
def start_item(b: Batch, i: int, s: int):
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
        set_pp(b, i, s, chosen, wp.min(b[0].slot_pp[s, chosen, i] + 10, most_pp(b, i, s, chosen)))


@wp.func(inline=False)
def eat_effect(b: Batch, i: int, s: int, item: int):
    """The item's ``Eat`` on side ``s``, who need not be its holder"""
    heals = b[0].item_table[item, IC.heals]
    pinch = b[0].item_table[item, IC.pinch]
    cures = b[0].item_table[item, IC.cures]
    if heals != 0:
        amount = -heals
        if heals > 0:
            amount = max_hp(b, i, s) // heals
        heal_plain(b, i, s, amount, item)
        dislikes = b[0].item_table[item, IC.dislikes]
        if dislikes != 0 and b[0].lowered[s, active(b, i, s), i] == dislikes:
            add_volatile(b, i, s, V.confusion, s, item)
    elif pinch != 0:
        boost_one(b, i, s, pinch - 1, 1, s)
    elif cures != 0:
        if ((cures >> status(b, i, s)) & 1) != 0:
            cure_status(b, i, s)
    elif item == I.lumberry:
        cure_status(b, i, s)
        if hp(b, i, s) > 0:
            drop(b, i, s, V.confusion)
    elif item == I.persimberry:
        if hp(b, i, s) > 0:
            drop(b, i, s, V.confusion)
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
            boost_one(b, i, s, chosen, 2, s)


@wp.func
def eat_item(b: Batch, i: int, s: int) -> bool:
    """``eatItem``"""
    item = held(b, i, s)
    if item == 0 or b[0].in_play[s, i] == 0:
        return False
    if hp(b, i, s) == 0 and item != I.jabocaberry and item != I.rowapberry:
        return False
    eat_effect(b, i, s, item)
    after_use_item(b, i, s, item)
    return True


# Statuses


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
        if (handler == A.insomnia or handler == A.vitalspirit) and new == SLP:
            return FALSE
        if handler == A.limber and new == PAR or handler == A.waterveil and new == BRN or handler == A.immunity and (new == PSN or new == TOX):
            return FALSE
        if handler == A.leafguard and effect != FX.move + M.rest and weather(b, i) == V.sunnyday:
            return FALSE
        if handler == A.magicguard and effect == V.toxicspikes:
            return FALSE
        if handler == V.safeguard and effect != 0 and source >= 0 and source != s and effect != V.yawn:
            return NULL
        if handler == V.uproar and new == SLP:
            return NULL
    return TRUE


@wp.func
def thaw_shaymin(b: Batch, i: int, s: int):
    """Freezing turns Sky Forme Shaymin back into Land Forme for good."""
    slot = active(b, i, s)
    end_ability(b, i, s)
    b[0].species[s, slot, i] = S.shaymin
    set_forme(b, i, s, S.shaymin)
    b[0].base_ability[s, slot, i] = A.naturalcure
    b[0].ability[s, i] = A.naturalcure
    b[0].ability_data[s, i] = 0


@wp.func(inline=False)
def begin_status(b: Batch, i: int, s: int, new: int, source: int, effect: int) -> int:
    """``setStatus`` up to its ``AfterSetStatus`` event"""
    slot = active(b, i, s)
    if b[0].hp[s, slot, i] == 0 or b[0].in_play[s, i] == 0 or b[0].status[s, slot, i] == new:
        return FALSE
    if condition_immune(b, i, s, CB + new - 1):
        return FALSE
    allowed = status_refused(b, i, s, new, source, effect)
    if allowed != TRUE:
        return allowed
    b[0].status[s, slot, i] = new
    b[0].status_time[s, slot, i] = 0
    if new == SLP:
        b[0].status_time[s, slot, i] = 2 + roll(b, i, 4)
        drop(b, i, s, V.nightmare)
    if new == FRZ and b[0].forme[s, i] == S.shayminsky and b[0].species[s, slot, i] == S.shayminsky:
        thaw_shaymin(b, i, s)
    return TRUE


@wp.func
def after_status(b: Batch, i: int, s: int, new: int):
    """``AfterSetStatus``: Bide stops. Lum Berry comes last, after Synchronize."""
    if (new == SLP or new == FRZ) and has(b, i, s, V.bide):
        drop(b, i, s, V.bide)


@wp.func(inline=False)
def lum_berry(b: Batch, i: int, s: int):
    if held(b, i, s) == I.lumberry and not ignores_item(b, i, s):
        eat_item(b, i, s)


@wp.func(inline=False)
def set_status(b: Batch, i: int, s: int, new: int, source: int, effect: int) -> int:
    """``setStatus``, whatever the Pokemon's status was"""
    result = begin_status(b, i, s, new, source, effect)
    if result != TRUE:
        return result
    after_status(b, i, s, new)
    passes_on = source >= 0 and source != s and effect != V.toxicspikes and new != SLP and new != FRZ
    if passes_on and has_ability(b, i, s, A.synchronize) and not suppressed(b, i, s, A.synchronize):
        back = new
        if new == TOX:
            back = PSN
        if status(b, i, source) == 0:
            if begin_status(b, i, source, back, s, A.synchronize) == TRUE:
                after_status(b, i, source, back)
                lum_berry(b, i, source)
    lum_berry(b, i, s)
    return TRUE


@wp.func
def try_status(b: Batch, i: int, s: int, new: int, source: int, effect: int) -> int:
    """``trySetStatus``: fails on a Pokemon that has a status"""
    if status(b, i, s) != 0:
        return FALSE
    return set_status(b, i, s, new, source, effect)


# Abilities


@wp.func
def forewarn(b: Batch, i: int, s: int):
    """Only the draw matters: it picks among the strongest moves."""
    foe = 1 - s
    if hp(b, i, foe) == 0:
        return
    best = int(1)
    count = int(0)
    for k in range(MOVES):
        row = b[0].slot_move[foe, k, i]
        if row < 0:
            continue
        power = b[0].move[row, C.power] + 0
        if b[0].move[row, C.ohko] != 0:
            power = 160
        if row == M.counter or row == M.metalburst or row == M.mirrorcoat:
            power = 120
        if power == 0 and b[0].move[row, C.category] != 2:
            power = 80
        if power > best:
            best = power
            count = 1
        elif power == best:
            count += 1
    if count > 0:
        roll(b, i, count)


@wp.func(inline=False)
def begin_ability(b: Batch, i: int, s: int):
    """The ability's ``Start``, without Trace"""
    if ignores_ability(b, i, s):
        return
    ability = b[0].ability[s, i]
    foe = 1 - s
    if ability == A.intimidate:
        if hp(b, i, foe) > 0 and not has(b, i, foe, V.substitute):
            if not (has(b, i, foe, V.substitutebroken) and data(b, i, foe, V.substitutebroken) == M.uturn):
                boost_one(b, i, foe, ATK, -1, s)
    elif ability == A.drizzle:
        set_weather(b, i, V.raindance, s, True)
    elif ability == A.drought:
        set_weather(b, i, V.sunnyday, s, True)
    elif ability == A.sandstream:
        set_weather(b, i, V.sandstorm, s, True)
    elif ability == A.snowwarning:
        set_weather(b, i, V.hail, s, True)
    elif ability == A.forecast or ability == A.flowergift:
        weather_change(b, i, s)
    elif ability == A.slowstart:
        b[0].ability_data[s, i] = 5
    elif ability == A.gluttony:
        b[0].ability_data[s, i] = 1
    elif ability == A.forewarn:
        forewarn(b, i, s)
    elif ability == A.frisk:
        if hp(b, i, foe) > 0:
            roll(b, i, 1)
    elif ability == A.truant:
        drop(b, i, s, V.truant)
        if b[0].active_turns[s, i] != 0 and (b[0].result[s, i] != 0 or will_move(b, i, s) < 0):
            add_volatile(b, i, s, V.truant, s, ability)
    elif ability == A.download:
        if hp(b, i, foe) > 0 and not has(b, i, foe, V.substitute):
            defense = staged(b[0].stat[foe, DEF, i], b[0].boosts[foe, DEF, i])
            special = staged(b[0].stat[foe, SPD, i], b[0].boosts[foe, SPD, i])
            boost_one(b, i, s, wp.where(defense != 0 and defense >= special, SPA, ATK), 1, s)


@wp.func(inline=False)
def set_ability(b: Batch, i: int, s: int, ability: int) -> bool:
    """``setAbility`` with the checks of the ``SetAbility`` event, for a new ability other than Trace"""
    if hp(b, i, s) == 0:
        return False
    if b[0].ability_table[ability, AC.cantsuppress] + b[0].ability_table[b[0].ability[s, i], AC.cantsuppress] != 0:
        return False
    if held(b, i, s) == I.griseousorb and not ignores_item(b, i, s):
        return False
    change_ability(b, i, s, ability)
    return True


@wp.func
def change_ability(b: Batch, i: int, s: int, ability: int):
    end_ability(b, i, s)
    b[0].ability[s, i] = ability
    b[0].ability_data[s, i] = 0
    begin_ability(b, i, s)


@wp.func(inline=False)
def trace(b: Batch, i: int, s: int):
    """Trace looks for an ability to copy at every update until it finds one."""
    foe = 1 - s
    if b[0].ability_data[s, i] == 0 or hp(b, i, foe) == 0:
        return
    roll(b, i, 1)
    ability = b[0].ability[foe, i]
    if b[0].ability_table[ability, AC.notrace] == 0:
        set_ability(b, i, s, ability)


@wp.func
def start_ability(b: Batch, i: int, s: int):
    if b[0].ability[s, i] == A.trace:
        if not ignores_ability(b, i, s):
            b[0].ability_data[s, i] = int(not (hp(b, i, 1 - s) > 0 and b[0].ability[1 - s, i] == A.noability))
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
    if item == I.mentalherb:
        if has(b, i, s, V.attract):
            if use_item(b, i, s):
                drop(b, i, s, V.attract)
        return
    if item == I.berryjuice:
        if 2 * hp(b, i, s) <= max_hp(b, i, s):
            if use_item(b, i, s):
                heal_plain(b, i, s, 20, item)
        return
    eats = bool(False)
    if b[0].item_table[item, IC.heals] != 0:
        eats = 2 * hp(b, i, s) <= max_hp(b, i, s)
    elif b[0].item_table[item, IC.pinch] != 0 or item == I.lansatberry or item == I.starfberry:
        eats = hungry(b, i, s)
    elif b[0].item_table[item, IC.cures] != 0:
        eats = status(b, i, s) != 0 and ((b[0].item_table[item, IC.cures] >> status(b, i, s)) & 1) != 0
    elif item == I.lumberry:
        eats = status(b, i, s) != 0 or has(b, i, s, V.confusion)
    elif item == I.persimberry:
        eats = has(b, i, s, V.confusion)
    elif item == I.leppaberry:
        for k in range(MOVES):
            eats = eats or (b[0].slot_move[s, k, i] >= 0 and b[0].slot_pp[s, k, i] == 0)
    if eats:
        eat_item(b, i, s)


@wp.func
def update(b: Batch, i: int, s: int):
    """The ``Update`` event for one Pokemon"""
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
        if effect == V.attract:
            if has(b, i, s, V.attract) and (b[0].by[s, V.attract - CB, i] != active(b, i, 1 - s) or b[0].in_play[1 - s, i] == 0):
                if hp(b, i, s) > 0:
                    drop(b, i, s, V.attract)
        elif effect == V.fling:
            item = held(b, i, s)
            if hp(b, i, s) > 0:
                after_use_item(b, i, s, item)
                drop(b, i, s, V.fling)
        elif effect >= ITEM_BASE:
            update_item(b, i, s, effect)
        elif effect == A.trace:
            trace(b, i, s)
        elif effect == A.oblivious:
            if hp(b, i, s) > 0:
                drop(b, i, s, V.attract)
        elif effect == A.owntempo:
            if hp(b, i, s) > 0:
                drop(b, i, s, V.confusion)
        elif ((effect == A.insomnia or effect == A.vitalspirit) and ill == SLP) or (effect == A.limber and ill == PAR) or (effect == A.magmaarmor
                and ill == FRZ):
            cure_status(b, i, s)
        elif (effect == A.waterveil and ill == BRN) or (effect == A.immunity and (ill == PSN or ill == TOX)):
            cure_status(b, i, s)


@wp.func(inline=False)
def each_update(b: Batch, i: int):
    first = first_active(b, i)
    for k in range(2):
        s = next_active(first, k)
        if s >= 0:
            update(b, i, s)
