"""Showdown's ``runEvent``: collect the handlers an event reaches, sort them (ties draw), and run them.

``collect`` gathers handlers in the order of ``findEventHandlers``, ``sort`` is ``speedSort`` and ``skipped`` holds the checks made just before a
handler runs.
A handler that will be skipped still takes part in ties. Each event has a function that runs its handlers here or in the modules above this one:
Warp has no recursion, so an event whose handlers cause others is defined after them.
"""

import warp as wp

from .state import *  # noqa: F403
from .tables import EV, KIND, PREFIXES

ON, ALLY, ANY, FOE, SOURCE, SIDE, FIELD = range(PREFIXES)
ABILITY, ITEM, VOLATILE, SIDED, FIELDED, STATUSED = (KIND[name] for name in ("ability", "item", "volatile", "side", "field", "status"))
MOST = 12
USE_MOVE, FIRST_MOVE = 200, 2  # Showdown's order of a move in the queue, and that of one which Instruct or Shell Trap has put before everything else
Row = wp.types.vector(length=MOST, dtype=int)
Change = wp.types.vector(length=2, dtype=int)  # an event's value and its modifier in 4096ths


@wp.struct
class Handlers:
    """The handlers of an event. ``what`` packs the effect (12 bits), its side (1), the prefix of its callback (3) and its row in ``spec``.

    Kept small, because every event copies it several times.
    """
    n: int
    what: Row
    speed: Row


@wp.func
def effect_of(h: Handlers, k: int) -> int:
    return h.what[k] & 4095


@wp.func
def holder_of(h: Handlers, k: int) -> int:
    return (h.what[k] >> 12) & 1


@wp.func
def prefix_of(h: Handlers, k: int) -> int:
    return (h.what[k] >> 13) & 7


@wp.func
def spec_of(b: Batch, h: Handlers, k: int, part: int) -> int:
    """The order (0), priority (1) or subOrder (2) of a handler"""
    return b[0].spec[h.what[k] >> 16, part]


@wp.func
def add_row(b: Batch, i: int, h: Handlers, row: int, prefix: int, effect: int, holder: int, speed: int) -> Handlers:
    if h.n >= MOST:
        b[0].problem[i] = 1
        return h
    h.what[h.n] = effect | (holder << 12) | (prefix << 13) | (row << 16)
    h.speed[h.n] = speed
    h.n = h.n + 1
    return h


@wp.func
def add_handler(b: Batch, i: int, h: Handlers, callback: int, effect: int, holder: int, speed: int) -> Handlers:
    row = b[0].hook[callback, effect]
    if row == 0:
        return h
    if effect >= FIRST_FIELD and effect < V.electricterrain:
        row += b[0].data[1, effect - CB, i]
    return add_row(b, i, h, row, callback % PREFIXES, effect, holder, speed)


@wp.func
def swap(h: Handlers, j: int, k: int) -> Handlers:
    if j == k:
        return h
    what = h.what[j] + 0
    speed = h.speed[j] + 0
    h.what[j] = h.what[k]
    h.speed[j] = h.speed[k]
    h.what[k] = what
    h.speed[k] = speed
    return h


@wp.func(inline=False)
def add_conditions(b: Batch, i: int, h: Handlers, callback: int, s: int, speed: int, group: int) -> Handlers:
    """The volatiles (group 0), side (1) or field conditions (2) with this callback, oldest first"""
    first = h.n
    k = int(0)
    while b[0].listed[callback, k] != 0:
        effect = b[0].listed[callback, k]
        if b[0].on[s, effect - CB, i] != 0 and int(effect >= FIRST_SIDE) + int(effect >= FIRST_FIELD) == group:
            h = add_handler(b, i, h, callback, effect, s, speed)
            j = int(h.n - 1)
            while j > first:
                if b[0].on[s, effect_of(h, j - 1) - CB, i] <= b[0].on[s, effect_of(h, j) - CB, i]:
                    break
                h = swap(h, j, j - 1)
                j -= 1
        k += 1
    return h


@wp.func(inline=False)
def add_pokemon(b: Batch, i: int, h: Handlers, callback: int, s: int) -> Handlers:
    """``findPokemonEventHandlers``"""
    kinds = b[0].kinds[callback]
    if (kinds & (STATUSED | VOLATILE | ABILITY | ITEM)) == 0:
        return h
    speed = b[0].speed[s, i]
    if (kinds & STATUSED) != 0 and status(b, i, s) != 0:
        h = add_handler(b, i, h, callback, CB + status(b, i, s) - 1, s, speed)
    if (kinds & VOLATILE) != 0:
        h = add_conditions(b, i, h, callback, s, speed, 0)
    if (kinds & ABILITY) != 0:
        h = add_handler(b, i, h, callback, b[0].ability[s, i], s, speed)
    if (kinds & ITEM) != 0:
        h = add_handler(b, i, h, callback, held(b, i, s), s, speed)
    return h


@wp.func
def add_benched(b: Batch, i: int, h: Handlers, callback: int, s: int) -> Handlers:
    """The ability and item of a user that has left the field do nothing from Gen 5, but Showdown still sorts them with the rest: effect 0"""
    if (b[0].kinds[callback] & (ABILITY | ITEM)) == 0:
        return h
    slot = b[0].absent[i] - 1
    speed = b[0].left_speed[s, slot, i] + 0
    if slot == active(b, i, s):  # it has just fainted
        speed = b[0].speed[s, i] + 0
    for k in range(2):
        row = b[0].hook[callback, wp.where(k == 0, b[0].base_ability[s, slot, i], b[0].item[s, slot, i])]
        if row != 0:
            h = add_row(b, i, h, row, callback % PREFIXES, 0, s, speed)
    return h


@wp.func(inline=False)
def add_field(b: Batch, i: int, h: Handlers, callback: int) -> Handlers:
    if (b[0].kinds[callback] & FIELDED) == 0:
        return h
    h = add_conditions(b, i, h, callback, 0, 0, 2)
    if b[0].weather[i] != 0:
        h = add_handler(b, i, h, callback, b[0].weather[i], 0, 0)
    if b[0].terrain[i] != 0:
        h = add_handler(b, i, h, callback, b[0].terrain[i], 0, 0)
    return h


@wp.func(inline=False)
def collect(b: Batch, i: int, event: int, target: int, source: int) -> Handlers:
    """``findEventHandlers`` for an event on side ``target``'s active Pokemon. ``source`` is a side, or -1."""
    SOURCE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    h = Handlers()
    base = event * PREFIXES
    foe = 1 - target
    present = b[0].in_play[target, i] != 0
    if source >= 0:
        present = present or b[0].in_play[source, i] != 0
    if not present:
        return add_field(b, i, h, base + ON)
    if b[0].absent[i] == 0 or b[0].user[i] != target or b[0].gen < 5:  # a user that has left the field has nothing that acts
        h = add_pokemon(b, i, h, base + ON, target)
    else:
        h = add_benched(b, i, h, base + ON, target)
    if hp(b, i, target) > 0:
        h = add_pokemon(b, i, h, base + ALLY, target)
        h = add_pokemon(b, i, h, base + ANY, target)
    if hp(b, i, foe) > 0:
        h = add_pokemon(b, i, h, base + FOE, foe)
        h = add_pokemon(b, i, h, base + ANY, foe)
    if source >= 0 and (b[0].absent[i] == 0 or b[0].user[i] != source):
        h = add_pokemon(b, i, h, base + SOURCE, source)
    elif source >= 0 and b[0].gen > 4:
        h = add_benched(b, i, h, base + SOURCE, source)
    if ((b[0].kinds[base + ON] | b[0].kinds[base + ANY]) & SIDED) != 0:
        for s in range(2):
            if s == target:
                h = add_conditions(b, i, h, base + ON, s, 0, 1)
            h = add_conditions(b, i, h, base + ANY, s, 0, 1)
    return add_field(b, i, h, base + ON)


@wp.func
def order_of(b: Batch, h: Handlers, j: int, k: int) -> int:
    """``comparePriority``: negative if ``j`` goes first"""
    if spec_of(b, h, j, 0) != spec_of(b, h, k, 0):
        return wp.where(spec_of(b, h, j, 0) < spec_of(b, h, k, 0), -1, 1)
    if spec_of(b, h, j, 1) != spec_of(b, h, k, 1):
        return spec_of(b, h, k, 1) - spec_of(b, h, j, 1)
    if h.speed[j] != h.speed[k]:
        return h.speed[k] - h.speed[j]
    return spec_of(b, h, j, 2) - spec_of(b, h, k, 2)


@wp.func(inline=False)
def sort(b: Batch, i: int, h: Handlers) -> Handlers:
    """``speedSort``: a selection sort that shuffles what ties"""
    done = int(0)
    while done + 1 < h.n:
        best = int(done)
        ties = int(1)
        for k in range(done + 1, h.n):
            delta = order_of(b, h, best, k)
            if delta > 0:
                best = k
                ties = 1
            elif delta == 0:
                ties += 1
        # Showdown swaps the tied handlers into place one by one, first to last
        place = int(done)
        k = int(best)
        first = best
        while place < done + ties:
            if place != done:
                k += 1
                while order_same(b, h, done, k) == 0:
                    k += 1
            h = swap(h, place, k)
            place += 1
        if ties > 1:
            for start in range(done, done + ties - 1):
                h = swap(h, start, start + roll(b, i, done + ties - start))
        done += ties
    return h


@wp.func
def order_same(b: Batch, h: Handlers, j: int, k: int) -> int:
    return int(order_of(b, h, j, k) == 0)


@wp.func(inline=False)
def sort_stable(b: Batch, h: Handlers, by_speed: bool) -> Handlers:
    """The orders without draws: ``compareLeftToRightOrder``, and ``compareRedirectOrder`` for events that stop at the first answer"""
    for k in range(1, h.n):
        j = int(k)
        while j > 0:
            earlier = False
            if by_speed:
                gap = spec_of(b, h, j, 1) - spec_of(b, h, j - 1, 1)
                earlier = gap > 0 or (gap == 0 and h.speed[j] > h.speed[j - 1])
            else:
                gap = spec_of(b, h, j - 1, 0) - spec_of(b, h, j, 0)
                earlier = gap > 0 or (gap == 0 and spec_of(b, h, j, 1) > spec_of(b, h, j - 1, 1))
            if not earlier:
                break
            h = swap(h, j, j - 1)
            j -= 1
    return h


@wp.func(inline=False)
def skipped(b: Batch, i: int, effect: int, s: int) -> bool:
    """The checks before a handler runs: an ability or item that does nothing now, or a suppressed weather"""
    if effect >= CB:
        return is_weather(effect) and weather_suppressed(b, i)
    if effect >= ITEM_BASE:
        return ignores_item(b, i, s)
    return suppressed(b, i, s, effect) or ignores_ability(b, i, s)


# Events that change a number


@wp.func
def boost_event(b: Batch, i: int, s: int, stat: int, stage: int) -> int:
    """The ``ModifyBoost`` event for one stage of side ``s``"""
    EVASION  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if (b[0].kinds[EV.ModifyBoost * PREFIXES + ON] | b[0].kinds[EV.ModifyBoost * PREFIXES + ANY]) == 0:
        return stage
    h = collect(b, i, EV.ModifyBoost, s, -1)
    if h.n == 0:
        return stage
    if h.n > 1:
        h = sort(b, i, h)
    value = int(stage)
    for k in range(h.n):
        effect = effect_of(h, k)
        holder = holder_of(h, k)
        if skipped(b, i, effect, holder):
            continue
        if effect == A.simple:
            value *= 2
        elif effect == A.unaware:
            if holder != s and b[0].moving[i] != 0 and b[0].absent[i] == 0:
                if holder == b[0].user[i] and s == b[0].aim[i] and (stat == DEF or stat == SPD or stat == EVASION):
                    value = 0
                if s == b[0].user[i] and holder == b[0].aim[i] and (stat == ATK or stat == DEF or stat == SPA or stat == ACCURACY):
                    value = 0
        elif stat == EVASION and value > 0:  # Foresight, Miracle Eye
            value = 0
    return value


@wp.func
def staged(stat: int, stage: int) -> int:
    if stage >= 0:
        return stat * (2 + wp.min(stage, 6)) // 2
    return stat * 2 // (2 - wp.max(stage, -6))


@wp.func
def old_stat(b: Batch, i: int, s: int, k: int, plain: bool, healthy: bool, bare: bool) -> int:
    """``getStat`` of Gen 2: without stages if ``plain``, without the loss from a burn if ``healthy``, and without screens and items if ``bare``"""
    PAR; BRN; SPE; ATK; DEF; SPD; SPA  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    value = b[0].stat[s, k, i] + 0
    if not plain:
        stage = wp.clamp(b[0].boosts[s, k, i], -6, 6)
        if stage >= 0:
            value = value * (2 + stage) // 2
        else:
            value = value * wp.where(stage == -1, 66, wp.where(stage == -2, 50, wp.where(stage == -3, 40, wp.where(stage == -4, 33,
                wp.where(stage == -5, 28, 25))))) // 100
    if status(b, i, s) == PAR and k == SPE:
        value = value // 4
    if status(b, i, s) == BRN and k == ATK and not healthy:
        value = value // 2
    value = wp.clamp(value, 1, 999)
    if bare:
        return value
    if not plain and ((k == DEF and has(b, i, s, V.reflect)) or (k == SPD and has(b, i, s, V.lightscreen))):
        value *= 2
    number = b[0].species_table[b[0].species[s, active(b, i, s), i], 0]
    item = held(b, i, s)
    if ((number == 104 or number == 105) and item == I.thickclub and k == ATK) or (number == 25 and item == I.lightball and k == SPA):
        value *= 2
    elif number == 132 and item == I.metalpowder and (k == DEF or k == SPD):
        value = value * 3 // 2
    return value


@wp.func
def seen_stat(b: Batch, i: int, s: int, k: int) -> int:
    """``getStat`` unmodified: Wonder Room swaps only the stages of Def and Sp. Def"""
    stage = int(k)
    if (k == DEF or k == SPD) and has(b, i, 0, V.wonderroom):
        stage = DEF + SPD - k
    return staged(b[0].stat[s, k, i], b[0].boosts[s, stage, i])


@wp.func
def will_move(b: Batch, i: int, s: int) -> int:
    """``willMove``: the place in the queue of a Pokemon's move, or -1"""
    slot = active(b, i, s)
    if b[0].fainted[s, slot, i] != 0:
        return -1
    for k in range(b[0].queue_length[i]):
        kind = b[0].queue[0, k, i]
        if (kind == USE_MOVE or kind == FIRST_MOVE) and b[0].queue[3, k, i] == s and b[0].queue[4, k, i] == slot:
            return k
    return -1


@wp.func
def base_power_factor(b: Batch, i: int, effect: int, holder: int, user: int, target: int, kind: int) -> int:
    """The ``BasePower`` handlers of abilities: the factor in 4096ths, 0 for none"""
    BRN; PSN; TOX  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if (effect == A.blaze and kind == b[0].fire or effect == A.overgrow and kind == b[0].grass or effect == A.torrent and kind == b[0].water
        or effect == A.swarm and kind == b[0].bug):
        if 3 * hp(b, i, user) <= max_hp(b, i, user):
            return 6144
    elif effect == A.ironfist:
        if mv(b, i, C.punch) != 0:
            return 4915
    elif effect == A.reckless:
        if mv(b, i, C.recoil_num) != 0 or mv(b, i, C.crash) != 0:
            return 4915
    elif effect == A.rivalry:
        if gender(b, i, user) != 0 and gender(b, i, target) != 0:
            return wp.where(gender(b, i, user) == gender(b, i, target), 5120, 3072)
    elif effect == A.thickfat:
        if kind == b[0].ice or kind == b[0].fire:
            return 2048
    elif effect == A.heatproof:
        if kind == b[0].fire:
            return 2048
    elif effect == A.dryskin:
        if kind == b[0].fire:
            return 5120
    elif effect == A.normalize:
        return wp.where(mv(b, i, C.typed_by) == effect, 4915, 0)
    elif effect == A.aerilate or effect == A.pixilate or effect == A.refrigerate or effect == A.galvanize:
        return wp.where(mv(b, i, C.typed_by) == effect, wp.where(b[0].gen == 6, 5325, 4915), 0)
    elif effect == A.analytic:
        return wp.where(will_move(b, i, 1 - user) < 0, 5325, 0)
    elif effect == A.darkaura or effect == A.fairyaura:
        if user == target or mv(b, i, C.category) == 2 or kind != wp.where(effect == A.darkaura, b[0].dark, b[0].fairy):
            return 0
        first = mv(b, i, C.aura) - 1  # only one of two auras counts
        if first >= 0:
            if not has_ability(b, i, first, effect):
                first = -1
        if first < 0:
            set_mv(b, i, C.aura, 1 + holder)
            first = holder
        return wp.where(first == holder, wp.where(mv(b, i, C.aura_break) != 0, 3072, 5448), 0)
    elif effect == A.battery:  # only for a Future Sight whose user has left
        return wp.where(b[0].absent[i] != 0 and mv(b, i, C.category) == 1, 5325, 0)
    elif effect == A.powerspot:
        return wp.where(b[0].absent[i] != 0, 5325, 0)
    elif effect == A.steelyspirit:
        return wp.where(kind == b[0].steel, 6144, 0)
    elif effect == A.flareboost:
        return wp.where(status(b, i, user) == BRN and mv(b, i, C.category) == 1, 6144, 0)
    elif effect == A.toxicboost:
        return wp.where((status(b, i, user) == PSN or status(b, i, user) == TOX) and mv(b, i, C.category) == 0, 6144, 0)
    elif effect == A.megalauncher:
        return wp.where(mv(b, i, C.pulse) != 0, 6144, 0)
    elif effect == A.strongjaw:
        return wp.where(mv(b, i, C.bite) != 0, 6144, 0)
    elif effect == A.sharpness:
        return wp.where(mv(b, i, C.slicing) != 0, 6144, 0)
    elif effect == A.punkrock:
        return wp.where(mv(b, i, C.sound) != 0, 5325, 0)
    elif effect == A.toughclaws:
        return wp.where(mv(b, i, C.contact) != 0, 5325, 0)
    elif effect == A.supremeoverlord:
        fallen = b[0].ability_data[user, i] + 0
        if fallen > 0:
            return wp.where(fallen == 1, 4506, wp.where(fallen == 2, 4915, wp.where(fallen == 3, 5325, wp.where(fallen == 4, 5734, 6144))))
    elif effect == A.sheerforce:
        return wp.where(mv(b, i, C.sheer) != 0 or mv(b, i, C.sheer_boost) != 0, 5325, 0)
    elif effect == A.sandforce:
        return wp.where(weather(b, i) == V.sandstorm and (kind == b[0].rock or kind == b[0].ground or kind == b[0].steel), 5325, 0)
    return 0


@wp.func
def item_power_factor(b: Batch, i: int, effect: int, user: int, kind: int) -> int:
    """The ``BasePower`` handlers of items"""
    if b[0].item_table[effect, IC.boosts_type] == kind and kind != b[0].no_type:
        return 4915
    number = b[0].species_table[b[0].forme[user, i], 0]
    if b[0].gen > 4:
        number = base_number(b, i, user)
    if effect == I.punchingglove:
        return wp.where(mv(b, i, C.punch) != 0, 4506, 0)
    if (effect == I.adamantcrystal and number == 483 and (kind == b[0].steel or kind == b[0].dragon)) or (
            effect == I.lustrousglobe and number == 484 and (kind == b[0].water or kind == b[0].dragon)) or (
            effect == I.griseouscore and number == 487 and (kind == b[0].ghost or kind == b[0].dragon)):
        return 4915
    if effect == I.cornerstonemask or effect == I.hearthflamemask or effect == I.wellspringmask:
        mask = b[0].species[user, active(b, i, user), i]
        fits = (effect == I.cornerstonemask and (mask == S.ogerponcornerstone or mask == S.ogerponcornerstonetera)) or (
            effect == I.hearthflamemask and (mask == S.ogerponhearthflame or mask == S.ogerponhearthflametera)) or (
            effect == I.wellspringmask and (mask == S.ogerponwellspring or mask == S.ogerponwellspringtera))
        return wp.where(fits, 4915, 0)
    if effect == I.muscleband:
        return wp.where(mv(b, i, C.category) == 0, 4505, 0)
    if effect == I.wiseglasses:
        return wp.where(mv(b, i, C.category) == 1, 4505, 0)
    if effect == I.adamantorb and number == 483 and (kind == b[0].steel or kind == b[0].dragon):
        return 4915
    if effect == I.lustrousorb and number == 484 and (kind == b[0].water or kind == b[0].dragon):
        return 4915
    if effect == I.griseousorb and number == 487 and (kind == b[0].ghost or kind == b[0].dragon):
        return 4915
    if effect == I.lightball and number == 25:
        return 8192
    if effect == I.souldew and (number == 380 or number == 381) and (kind == b[0].psychic or kind == b[0].dragon):
        return 4915
    return 0


@wp.func
def effectiveness(b: Batch, i: int, s: int, kind: int) -> int:
    """``runEffectiveness`` without a move: how many times the damage doubles"""
    if b[0].gen > 4 and kind == b[0].ground and has_type(b, i, s, b[0].flying) and has_item(b, i, s, I.ironball):
        if not has(b, i, s, V.ingrain) and not has(b, i, s, V.smackdown) and not has(b, i, 0, V.gravity):
            return 0
    return b[0].effect[kind, type_of(b, i, s, 0)] + b[0].effect[kind, type_of(b, i, s, 1)] + b[0].effect[kind, type_of(b, i, s, 2)]


@wp.func
def move_effectiveness(b: Batch, i: int, s: int, kind: int) -> int:
    """``runEffectiveness`` for the move in use. Strong winds take away the weaknesses of the Flying type."""
    if kind == b[0].stellar and tera_of(b, i, s) != 0:
        return 1
    total = plain_effectiveness(b, i, s, kind)
    if b[0].weather[i] == V.deltastream and mv(b, i, C.category) != 2 and has_type(b, i, s, b[0].flying) and b[0].effect[kind, b[0].flying] > 0:
        if not weather_suppressed(b, i):
            write(b, i, T.delta, -1, 0, -1, 0, 0)
            return total - 1
    return total


@wp.func
def plain_effectiveness(b: Batch, i: int, s: int, kind: int) -> int:
    """Some moves have an ``onEffectiveness``, and Tar Shot one for Fire."""
    if kind == b[0].fire and has(b, i, s, V.tarshot):
        return 1 + effectiveness(b, i, s, kind)
    row = mv(b, i, C.row)
    if row == M.flyingpress:
        return effectiveness(b, i, s, kind) + effectiveness(b, i, s, b[0].flying)
    if row == M.freezedry:
        total = int(0)
        for k in range(3):
            own = type_of(b, i, s, k)
            total += wp.where(own == b[0].water, 1, b[0].effect[kind, own])
        return total
    if row == M.thousandarrows and kind == b[0].ground and has_type(b, i, s, b[0].flying):
        if not grounded(b, i, s, False):
            return 0
    return effectiveness(b, i, s, kind)


@wp.func(inline=False)
def spares_face(b: Batch, i: int, t: int) -> bool:
    """Whether Disguise or Ice Face will take the move in use"""
    ability = b[0].ability[t, i]
    if ability == A.disguise:
        if b[0].forme[t, i] != S.mimikyu and b[0].forme[t, i] != S.mimikyutotem:
            return False
    elif ability != A.iceface or mv(b, i, C.category) != 0 or b[0].forme[t, i] != S.eiscue:
        return False
    if has(b, i, t, V.substitute) and mv(b, i, C.bypasssub) == 0 and mv(b, i, C.infiltrates) == 0:
        return False
    return not skipped(b, i, ability, t) and not move_immune(b, i, t, mv(b, i, C.type), mv(b, i, C.ignores_immunity))


@wp.func(inline=False)
def effectiveness_now(b: Batch, i: int, t: int, kind: int) -> int:
    """``move_effectiveness`` with the abilities that change it"""
    total = move_effectiveness(b, i, t, kind)
    if spares_face(b, i, t) and (kind != b[0].stellar or tera_of(b, i, t) == 0):
        total = 0
    if b[0].forme[t, i] == S.terapagosterastal and has_ability(b, i, t, A.terashell) and not breaking(b, i, t):
        if mv(b, i, C.hit) == 1:
            b[0].ability_data[t, i] = 0
        if b[0].ability_data[t, i] != 0:
            return -1
        if mv(b, i, C.category) == 2 or mv(b, i, C.row) == M.struggle or total < 0 or hp(b, i, t) < max_hp(b, i, t):
            return total
        if move_immune(b, i, t, kind, mv(b, i, C.ignores_immunity)):
            return total
        say(b, i, T.active, t, what=A.terashell)
        b[0].ability_data[t, i] = 1
        return -1
    return total


@wp.func
def terrain_factor(b: Batch, i: int, terrain: int, u: int, t: int, kind: int) -> int:
    row = mv(b, i, C.row)
    if terrain == V.mistyterrain:
        return wp.where(kind == b[0].dragon and on_terrain(b, i, t), 2048, 0)
    if terrain == V.grassyterrain and (row == M.earthquake or row == M.bulldoze or row == M.magnitude):
        if on_terrain(b, i, t):
            return 2048
    raised = wp.where(terrain == V.electricterrain, b[0].electric, wp.where(terrain == V.grassyterrain, b[0].grass, b[0].psychic))
    if kind != raised:
        return 0
    touches = bool(False)
    if b[0].absent[i] != 0:  # a user that has left has its own types and nothing that keeps it off the ground
        species = b[0].species[u, b[0].absent[i] - 1, i]
        touches = has(b, i, 0, V.gravity) or (b[0].species_table[species, 1] != b[0].flying and b[0].species_table[species, 2] != b[0].flying)
        tera = tera_at(b, i, u, b[0].absent[i] - 1)
        if tera != 0 and tera != 1 + b[0].stellar:
            touches = has(b, i, 0, V.gravity) or tera != 1 + b[0].flying
    else:
        touches = grounded(b, i, u, False) and (terrain == V.grassyterrain or not semi_invulnerable(b, i, u))
    return wp.where(touches, wp.where(b[0].gen < 8, 6144, 5325), 0)


@wp.func
def own_power_factor(b: Batch, i: int, row: int, u: int, t: int) -> int:
    """The ``BasePower`` handler of the move itself"""
    if row == M.brine:
        return wp.where(2 * hp(b, i, t) <= max_hp(b, i, t), 8192, 0)
    if row == M.facade:
        return wp.where(status(b, i, u) != 0 and status(b, i, u) != SLP, 8192, 0)
    if row == M.solarbeam or row == M.solarblade:
        sky = sky_for(b, i, u)
        return wp.where(sky != 0 and sky != V.sunnyday, 2048, 0)
    if row == M.knockoff:
        return wp.where(held(b, i, t) != 0 and not keeps_item(b, i, held(b, i, t), t, t), 6144, 0)
    if row == M.venoshock or row == M.barbbarrage:
        return wp.where(status(b, i, t) == PSN or status(b, i, t) == TOX, 8192, 0)
    if row == M.collisioncourse or row == M.electrodrift:
        return wp.where(effectiveness_now(b, i, t, mv(b, i, C.type)) > 0, 5461, 0)
    if row == M.ficklebeam:
        if roll(b, i, 10) < 3:
            note(b, i, FULL_POWER)
            say(b, i, T.active, u, what=FX.move + row)
            return 8192
        return 0
    if row == M.fusionbolt or row == M.fusionflare:
        return wp.where(b[0].last_success[i] == wp.where(row == M.fusionbolt, M.fusionflare, M.fusionbolt), 8192, 0)
    if row == M.gravapple:
        return wp.where(has(b, i, 0, V.gravity), 6144, 0)
    if row == M.expandingforce:
        return wp.where(b[0].terrain[i] == V.psychicterrain and grounded(b, i, u, False), 6144, 0)
    if row == M.mistyexplosion:
        return wp.where(b[0].terrain[i] == V.mistyterrain and grounded(b, i, u, False), 6144, 0)
    if row == M.psyblade:
        return wp.where(b[0].terrain[i] == V.electricterrain, 6144, 0)
    if row == M.lashout:
        return wp.where(b[0].lowered_now[u, i] != 0, 8192, 0)
    if row == M.retaliate:
        return wp.where(b[0].fainted_before[u, i] != 0, 8192, 0)
    return 0


@wp.func
def attack_factor(b: Batch, i: int, event: int, effect: int, s: int, target: int, by_effect: int, kind: int) -> int:
    """The handlers of ``ModifyAtk``, ``ModifySpA``, ``ModifyDef``, ``ModifySpD`` and ``ModifySpe`` that multiply. ``by_effect`` is 1 when a move's
    damage asks."""
    number = b[0].species_table[b[0].forme[s, i], 0]
    ill = status(b, i, s) != 0
    if event == EV.ModifySpe:
        if effect == V.par:
            return wp.where(has_ability(b, i, s, A.quickfeet), 0, 1024)
        if effect == I.choicescarf:
            return wp.where(has(b, i, s, V.dynamax), 0, 6144)
        if effect == V.protosynthesis or effect == V.quarkdrive:
            return wp.where(data(b, i, s, effect) == SPE and not ignores_ability(b, i, s), 6144, 0)
        if effect == A.chlorophyll:
            return wp.where(sky_for(b, i, s) == V.sunnyday, 8192, 0)
        if effect == A.swiftswim:
            return wp.where(sky_for(b, i, s) == V.raindance, 8192, 0)
        if effect == A.sandrush:
            return wp.where(weather(b, i) == V.sandstorm, 8192, 0)
        if effect == A.slushrush:
            return wp.where(weather(b, i) == V.hail or weather(b, i) == V.snowscape, 8192, 0)
        if effect == A.surgesurfer:
            return wp.where(b[0].terrain[i] == V.electricterrain, 8192, 0)
        if effect == A.quickfeet:
            return wp.where(ill, 6144, 0)
        if effect == A.slowstart:
            return wp.where(b[0].ability_data[s, i] > 0, 2048, 0)
        if effect == V.unburden:
            return wp.where(held(b, i, s) == 0 and not ignores_ability(b, i, s), 8192, 0)
        if effect == I.quickpowder:
            return wp.where(number == 132 and b[0].transformed[s, i] == 0, 8192, 0)
        if effect < CB:
            if b[0].item_table[effect, IC.halves_speed] != 0:
                return 2048
        return 0
    if b[0].gen == 3 and effect >= ITEM_BASE and effect < CB:
        if b[0].item_table[effect, IC.boosts_type] != b[0].no_type:
            return wp.where(b[0].item_table[effect, IC.boosts_type] == kind, wp.where(effect == I.seaincense, 4300, 4505), 0)
        if effect == I.lightball:
            return wp.where(b[0].forme[s, i] == S.pikachu, 8192, 0)
    if effect == A.plus or effect == A.minus:
        partner = wp.where(effect == A.plus, A.minus, A.plus)
        near = (not fainted(b, i, s) and has_ability(b, i, s, partner)) or (not fainted(b, i, 1 - s) and has_ability(b, i, 1 - s, partner))
        return wp.where(b[0].gen == 3 and near, 6144, 0)
    if effect == I.choiceband or effect == I.choicespecs:
        return wp.where(has(b, i, s, V.dynamax), 0, 6144)
    if effect == I.assaultvest:
        return 6144
    if effect == I.eviolite:
        return wp.where(b[0].species_table[b[0].species[s, active(b, i, s), i], 6] != 0, 6144, 0)
    if (effect == A.blaze and kind == b[0].fire or effect == A.overgrow and kind == b[0].grass or effect == A.torrent and kind == b[0].water
        or effect == A.swarm and kind == b[0].bug):
        return wp.where(3 * hp(b, i, s) <= max_hp(b, i, s), 6144, 0)
    if effect == V.flashfire:
        return wp.where(kind == b[0].fire and has_ability(b, i, s, A.flashfire), 6144, 0)
    if (effect == A.dragonsmaw and kind == b[0].dragon) or (effect == A.rockypayload and kind == b[0].rock) or (effect == A.steelworker
            and kind == b[0].steel):
        return 6144
    if effect == A.transistor:
        return wp.where(kind == b[0].electric, wp.where(b[0].gen == 8, 6144, 5325), 0)
    if effect == A.defeatist:
        return wp.where(2 * hp(b, i, s) <= max_hp(b, i, s), 2048, 0)
    if effect == A.gorillatactics:
        return wp.where(has(b, i, s, V.dynamax), 0, 6144)
    if effect == A.furcoat:
        return 8192
    if effect == A.grasspelt:
        return wp.where(b[0].terrain[i] == V.grassyterrain, 6144, 0)
    if effect == A.hadronengine:
        return wp.where(b[0].terrain[i] == V.electricterrain, 5461, 0)
    if effect == A.orichalcumpulse:
        return wp.where(sky_for(b, i, s) == V.sunnyday, 5461, 0)
    if effect == V.protosynthesis or effect == V.quarkdrive:
        best = data(b, i, s, effect)
        raised = wp.where(best == ATK, EV.ModifyAtk, wp.where(best == DEF, EV.ModifyDef, wp.where(best == SPA, EV.ModifySpA, EV.ModifySpD)))
        return wp.where(best != SPE and event == raised and not ignores_ability(b, i, s), 5325, 0)
    if effect == A.stakeout:
        return wp.where(b[0].active_turns[1 - s, i] == 0, 8192, 0)
    if effect == A.purifyingsalt:
        return wp.where(kind == b[0].ghost, 2048, 0)
    if effect == A.waterbubble:  # its own attacks, and those of others at it
        return wp.where(s == target, wp.where(kind == b[0].water, 8192, 0), wp.where(kind == b[0].fire, 2048, 0))
    if effect == A.swordofruin or effect == A.tabletsofruin or effect == A.vesselofruin or effect == A.beadsofruin:
        if b[0].absent[i] != 0 and target == b[0].user[i]:  # the one in the place of a user that has left spares nobody, but only one Pokemon counts
            return wp.where(s == target and has_ability(b, i, 1 - s, effect), 0, 3072)
        return wp.where(has_ability(b, i, target, effect), 0, 3072)
    if effect == A.thickfat:
        return wp.where(kind == b[0].fire or kind == b[0].ice, 2048, 0)
    if effect == A.heatproof:
        return wp.where(kind == b[0].fire, 2048, 0)
    if effect == I.lightball:
        return wp.where(number == 25, 8192, 0)
    if effect == A.hugepower or effect == A.purepower:
        return 8192
    if effect == A.guts or effect == A.marvelscale:
        return wp.where(ill, 6144, 0)
    if effect == A.flowergift and b[0].gen > 4 and base_number(b, i, s) != 421:
        return 0
    if effect == A.flowergift or effect == A.solarpower:
        return wp.where(sky_for(b, i, s) == V.sunnyday, 6144, 0)
    if effect == A.slowstart and b[0].gen > 4 and b[0].gen < 8 and event != EV.ModifySpe:
        row = mv(b, i, C.row)  # what counts is the category in the data, not what it has become
        if by_effect == 0 or row < 0:
            return 0
        return wp.where(b[0].ability_data[s, i] > 0 and b[0].move[row, C.category] == 0, 2048, 0)
    if effect == A.slowstart and b[0].gen > 4:
        return wp.where(b[0].ability_data[s, i] > 0, 2048, 0)
    if effect == A.slowstart:
        return wp.where(event == EV.ModifyAtk and b[0].ability_data[s, i] > 0 and by_effect != 0 and mv(b, i, C.row) >= 0, 2048, 0)
    if effect == I.thickclub:
        return wp.where(number == 104 or number == 105, 8192, 0)
    if effect == I.deepseatooth or effect == I.deepseascale:
        return wp.where(number == 366, 8192, 0)
    if effect == I.metalpowder:
        return wp.where(number == 132 and b[0].transformed[s, i] == 0, 8192, 0)
    if effect == I.souldew:
        base = b[0].species_table[b[0].species[s, active(b, i, s), i], 0]
        return wp.where(base == 380 or base == 381, 6144, 0)
    return 0


@wp.func(inline=False)
def power_event(b: Batch, i: int, event: int, target: int, source: int, value: int) -> int:
    """The events that multiply a stat, a base power or the damage and cause nothing else"""
    h = collect(b, i, event, target, source)
    own = mv(b, i, C.row)
    if event == EV.BasePower and b[0].moving[i] != 0 and mv(b, i, C.power_hook) != 0:
        # The move's own handler comes first in the list
        h = add_row(b, i, h, 0, ON, FX.move + own, target, b[0].speed[target, i])
        for j in range(h.n - 1, 0, -1):
            h = swap(h, j, j - 1)
    if h.n == 0:
        return value
    if h.n > 1:
        if event == EV.WeatherModifyDamage:
            h = sort_stable(b, h, True)
        else:
            h = sort(b, i, h)
    modifier = int(4096)
    now = int(value)
    kind = mv(b, i, C.type)
    for k in range(h.n):
        effect = effect_of(h, k)
        s = holder_of(h, k)
        if effect < FX.move:
            if skipped(b, i, effect, s):
                continue
        factor = int(0)
        if event == EV.BasePower:
            if effect >= FX.move:
                factor = own_power_factor(b, i, own, target, source)
            elif effect >= CB:
                touch(b, i, effect)
                if effect == V.charge:
                    factor = wp.where(kind == b[0].electric, 8192, 0)
                elif effect == V.gem:
                    factor = wp.where(b[0].gen == 5, 6144, 5325)
                elif effect == V.mefirst:
                    factor = 6144
                elif effect == V.mudsport:
                    factor = wp.where(kind == b[0].electric, wp.where(b[0].gen < 5, 2048, 1352), 0)
                elif effect == V.mudsportfield:
                    factor = wp.where(kind == b[0].electric, 1352, 0)
                elif is_terrain(effect):
                    factor = terrain_factor(b, i, effect, target, source, kind)
                elif effect == V.watersportfield:
                    factor = wp.where(kind == b[0].fire, 1352, 0)
                elif effect == V.watersport:
                    factor = wp.where(kind == b[0].fire, wp.where(b[0].gen < 5, 2048, 1352), 0)
                elif effect == V.dig:
                    factor = wp.where(own == M.earthquake or own == M.magnitude, 8192, 0)
                elif effect == V.bounce or effect == V.fly:
                    factor = wp.where(own == M.gust or own == M.twister, 8192, 0)
                elif effect == V.rolloutstorage:
                    now = wp.max(mv(b, i, C.power), 1) << data(b, i, s, V.rolloutstorage)
                    if has(b, i, s, V.defensecurl):
                        now *= 2
                    drop(b, i, s, V.rolloutstorage)
            elif effect == A.technician:
                factor = wp.where(modify(now, modifier) <= 60, 6144, 0)
            elif effect == I.lifeorb:
                if not has(b, i, source, V.substitute) and not has(b, i, target, V.lifeorb):
                    put(b, i, target, V.lifeorb, 1)
            else:
                factor = base_power_factor(b, i, effect, s, target, source, kind) + item_power_factor(b, i, effect, target, kind)
        elif event == EV.ModifyDamagePhase1:
            if effect == V.flashfire:
                factor = wp.where(kind == b[0].fire, 6144, 0)
            else:  # screens protect side s
                shields = wp.where(effect == V.reflect, 0, 1)
                factor = wp.where(source == s and target != source and mv(b, i, C.category) == shields and mv(b, i, C.crit) == 0
                                  and mv(b, i, C.infiltrates) == 0, 2048, 0)
        elif event == EV.WeatherModifyDamage:
            strong = effect == V.desolateland or effect == V.primordialsea
            if effect == V.sunnyday and own == M.hydrosteam and sky_for(b, i, target) == V.sunnyday:
                factor = 6144
            elif sky_for(b, i, source) == 0:
                factor = 0
            elif strong:
                factor = wp.where(kind == wp.where(effect == V.desolateland, b[0].fire, b[0].water), 6144, 0)
            elif effect == V.raindance:
                factor = wp.where(kind == b[0].water, 6144, 0) + wp.where(kind == b[0].fire, 2048, 0)
            elif effect == V.sunnyday:
                factor = wp.where(kind == b[0].fire, 6144, 0) + wp.where(kind == b[0].water, 2048, 0)
        elif effect == A.hustle:
            now = modify(now, 6144)
        elif effect == V.sandstorm:
            if has_type(b, i, target, b[0].rock):
                now = modify(now, 6144)
        elif effect == V.snowscape:
            if has_type(b, i, target, b[0].ice):
                now = modify(now, 6144)
        elif effect == V.tailwind and b[0].gen < 5:
            now *= 2
        elif effect == V.tailwind:
            factor = 8192
        elif effect == V.par and b[0].gen > 4:
            now = modify(now, modifier)
            modifier = 4096
            if not has_ability(b, i, s, A.quickfeet):
                now = now * wp.where(b[0].gen < 7, 25, 50) // 100
        elif effect == V.beatup:
            modifier = 4096
            if event == EV.ModifyAtk or event == EV.ModifySpA:
                now = beat_up_attack(b, i, s)
            else:
                now = b[0].species_table[b[0].start_species[target, active(b, i, target), i], 5]
        else:
            factor = attack_factor(b, i, event, effect, s, target, int(source >= 0), kind)
            if event == EV.ModifySpe and effect == V.par and factor == 0:
                continue
        if factor != 0:
            modifier = chain(modifier, factor)
        if now == 0:
            break
    return modify(now, modifier)


@wp.func
def beat_up_attack(b: Batch, i: int, s: int) -> int:
    """The base Attack of the party member whose turn it is: the k-th that was healthy when Beat Up began"""
    slot = beat_up_member(b, i, s)
    if slot < 0:
        return 0
    if b[0].gen < 5:
        write(b, i, T.beat_up, ref(b, i, s), 0, 16 * s + slot, 0, 0)
    return b[0].species_table[b[0].start_species[s, slot, i], 4]


@wp.func
def beat_up_member(b: Batch, i: int, s: int) -> int:
    left = int(mv(b, i, C.hit))
    for position in range(b[0].size[s, i]):
        slot = b[0].order[s, position, i]
        if (mv(b, i, C.allies) >> slot) & 1:
            left -= 1
            if left == 0:
                return slot
    return -1


@wp.func(inline=False)
def speed_stat(b: Batch, i: int, s: int) -> int:
    """``getStat('spe')``"""
    if b[0].gen == 1:
        return b[0].modified[s, SPE, i] + 0
    if b[0].gen < 3:
        return old_stat(b, i, s, SPE, False, False, False)
    speed = staged(b[0].stat[s, SPE, i], boost_event(b, i, s, SPE, b[0].boosts[s, SPE, i]))
    return power_event(b, i, EV.ModifySpe, s, -1, speed)


@wp.func
def action_speed(b: Batch, i: int, s: int) -> int:
    """``getActionSpeed``"""
    speed = speed_stat(b, i, s)
    if has(b, i, 0, V.trickroom):
        speed = wp.where(b[0].gen < 5, -speed, 10000 - speed)
    if b[0].claw[i] != 0 and has_item(b, i, s, I.quickclaw):
        return 65535
    return speed


@wp.func
def update_speed(b: Batch, i: int):
    for s in range(2):
        if not fainted(b, i, s):
            b[0].speed[s, i] = action_speed(b, i, s)


@wp.func(inline=False)
def first_active(b: Batch, i: int) -> int:
    """The order of ``eachEvent``: 0 or 1 for the side to go first when both Pokemon stand (ties draw), 2 or 3 if only side 0 or 1 does, else 4"""
    one = not fainted(b, i, 0)
    two = not fainted(b, i, 1)
    if one and two:
        if b[0].speed[0, i] == b[0].speed[1, i]:
            return roll(b, i, 2)
        return wp.where(b[0].speed[0, i] > b[0].speed[1, i], 0, 1)
    if one:
        return 2
    if two:
        return 3
    return 4


@wp.func
def next_active(first: int, k: int) -> int:
    """The side in place ``k`` of that order, -1 if there is none"""
    if first < 2:
        return wp.where(k == 0, first, 1 - first)
    if first < 4 and k == 0:
        return first - 2
    return -1


# Immunities


@wp.func
def type_shields(b: Batch, i: int, s: int, condition: int) -> bool:
    """Whether a type of this Pokemon keeps a condition away"""
    c = condition - CB
    if condition == V.tox:
        c = V.psn - CB
    return b[0].condition_immune[c, type_of(b, i, s, 0)] + b[0].condition_immune[c, type_of(b, i, s, 1)] + b[0].condition_immune[c,
        type_of(b, i, s, 2)] > 0


@wp.func(inline=False)
def condition_immune(b: Batch, i: int, s: int, condition: int) -> bool:
    """``runStatusImmunity`` for a condition or weather by its effect id"""
    if fainted(b, i, s):
        return True
    immune = condition
    if condition == V.tox:
        immune = V.psn
    if type_shields(b, i, s, immune):
        return True
    h = collect(b, i, EV.Immunity, s, -1)
    if h.n == 0:
        return False
    h = sort(b, i, h)
    for k in range(h.n):
        effect = effect_of(h, k)
        if skipped(b, i, effect, holder_of(h, k)):
            continue
        if immune == V.sandstorm and (effect == A.sandveil or effect == A.sandforce or effect == A.sandrush or effect == V.dig or effect == V.dive):
            return True
        if (effect == A.overcoat or effect == I.safetygoggles) and (immune == V.sandstorm or immune == V.hail
                or (immune == V.powder and b[0].gen > 5)):
            return True
        if immune == V.hail and (effect == A.snowcloak or effect == A.icebody or effect == V.dig or effect == V.dive):
            return True
        if immune == V.frz and (effect == A.magmaarmor or ((effect == V.sunnyday or effect == V.desolateland) and sky_for(b, i, s) == V.sunnyday)):
            return True
        if immune == V.attract and effect == A.oblivious:
            return True
    return False


@wp.func(inline=False)
def move_immune(b: Batch, i: int, s: int, kind: int, ignores: int) -> bool:
    """``runImmunity`` for a move of type ``kind``. ``ignores`` is the move's ``ignoreImmunity`` (2: Scrappy)."""
    if (ignores == 1 and (mv(b, i, C.row) != M.thousandarrows or kind == b[0].ground)) or kind == b[0].no_type:
        return False
    if b[0].gen < 5 and fainted(b, i, s) and not (ignores == 2 and (kind == b[0].normal or kind == b[0].fighting)):
        return True
    if ignores == 2 and (kind == b[0].normal or kind == b[0].fighting):
        return False
    seen = (has(b, i, s, V.foresight) and has_type(b, i, s, b[0].ghost) and (kind == b[0].normal or kind == b[0].fighting)) or (has(b, i, s,
            V.miracleeye) and has_type(b, i, s, b[0].dark) and kind == b[0].psychic) or has_item(b, i, s, I.ringtarget)
    if kind == b[0].ground:
        return not grounded(b, i, s, seen)
    if seen:
        return False
    return b[0].immune[kind, type_of(b, i, s, 0)] + b[0].immune[kind, type_of(b, i, s, 1)] + b[0].immune[kind, type_of(b, i, s, 2)] > 0
