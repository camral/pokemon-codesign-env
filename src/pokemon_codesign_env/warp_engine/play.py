"""How players act in the Showdown backend: what an action means, what the opponents choose, when Showdown refuses a choice, and the reward.

Everything is decided from what a player knows (``view``), as poke-env's players and ``SinglesEnv`` do. An ``order`` is what poke-env sends to
Showdown: a Pokemon's team-sheet slot to switch to, MOVE_ORDER + the place of an available move (+ four for Mega Evolution, eight for a Z-Move, 12 for
Dynamax or 16 for Terastallization), or NONE.
"""

import numpy as np
import warp as wp
from poke_env.battle import Move, MoveCategory, PokemonType, SideCondition
from poke_env.battle.move import DynamaxMove
from poke_env.data import GenData
from poke_env.player import SimpleHeuristicsPlayer

from .engine import SKIP
from .league import _copy_team, _deal, _next_battle, blank
from .random_teams import RandomTeams
from .state import MOVES, TEAM, Batch, only_move
from .tables import BOOSTS, MOVE_IDS, SIDE_CONDITIONS, SPECIES_IDS, STATS, Tables, rows
from .turn import DYNAMAX_WAY, NO_ACTION, WAIT, Z_WAY, legal, usable
from .view import FAINTED, N_SIDES, Observer, Views, as_max, code_of, fits_crystal, key_of, request, shown, type_id_of

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

NONE, MOVE_ORDER = -1, 8
RANDOM, MAX_BASE_POWER, SIMPLE_HEURISTICS = range(3)
OPPONENTS = dict(random=RANDOM, max_base_power=MAX_BASE_POWER, simple_heuristics=SIMPLE_HEURISTICS)
SWITCH_PROBABILITY = 0.2  # of ``SwitchWeightedRandomPlayer``
FAINTED_VALUE, HP_VALUE, VICTORY_VALUE = 2.0, 1.0, 10.0  # of ``HumanVisibleSinglesEnv.calc_reward``
SWITCH_THRESHOLD = float(SimpleHeuristicsPlayer.SWITCH_OUT_MATCHUP_THRESHOLD)
HP_WEIGHT, SPEED_WEIGHT = SimpleHeuristicsPlayer.HP_FRACTION_COEFICIENT, SimpleHeuristicsPlayer.SPEED_TIER_COEFICIENT
ATK, DEF, SPA, SPD, SPE = range(5)


@wp.struct
class Rules:
    """poke-env's data that only the heuristics need, by move code, species or type id"""
    physical: int
    power: wp.array(dtype=wp.float64)
    max_power: wp.array(dtype=wp.float64)  # as a Max Move
    accuracy: wp.array(dtype=wp.float64)
    hits: wp.array(dtype=wp.float64)
    hazard: wp.array(dtype=int)  # 1 + the side condition it sets
    clears: wp.array(dtype=int)
    setup: wp.array(dtype=int)  # bits of the stats it raises, if by two stages or more in all
    base_stats: wp.array2d(dtype=int)
    multiplier: wp.array3d(dtype=wp.float64)  # by the attack's type and the target's two


# Orders


@wp.func
def order_code(v: Views, i: int, order: int) -> int:
    """The move code of a move order"""
    return code_of(v, i, v[0].me, v[0].available[(order - MOVE_ORDER) % MOVES, i])


@wp.func(inline=False)
def listed(v: Views, i: int, n: int) -> int:
    """The code of the move that action 6 + ``n`` names, or -1: a known move, or the only one available if it is not known"""
    me = v[0].me
    now = v[0].active[me, i] + 0
    if v[0].available[0, i] >= 0 and v[0].available[1, i] < 0:
        only = code_of(v, i, me, v[0].available[0, i])
        there = bool(False)
        for place in range(MOVES):
            ref = shown(v, i, me, now, place)
            if ref < 0:
                break
            if code_of(v, i, me, ref) == only:
                there = True
        if not there:
            return wp.where(n == 0, only, -1)
    ref = shown(v, i, me, now, n)
    if ref < 0:
        return -1
    return code_of(v, i, me, ref)


@wp.func(inline=False)
def order_of(v: Views, i: int, action: int) -> int:
    """``action_to_order``, or NONE where that raises an error"""
    if v[0].wait[i] != 0:
        return NONE
    if action < TEAM:
        k = v[0].order[v[0].me, action, i]
        if k >= 0 and ((v[0].switches[i] >> k) & 1) != 0:
            return k
        return NONE
    if v[0].force_switch[i] != 0:
        return NONE
    way = (action - TEAM) // MOVES  # 0 plain, then Mega Evolution, Z-Move, Dynamax, Terastallization
    if v[0].available[0, i] >= 0:
        if order_code(v, i, MOVE_ORDER) == v[0].recharge:  # its order never tells the way
            way = 0
    if way > 0 and way != v[0].way[i]:
        return NONE
    code = listed(v, i, (action - TEAM) % MOVES)
    if code < 0:
        return NONE
    if way == Z_WAY and not fits_crystal(v, i, code):
        return NONE
    for n in range(MOVES):
        if v[0].available[n, i] >= 0 and order_code(v, i, MOVE_ORDER + n) == code:
            return MOVE_ORDER + MOVES * way + n
    return NONE


@wp.func(inline=False)
def played(v: Views, i: int, order: int) -> int:
    """What is left of an opponent's order after ``order_to_action`` and back: a move that no action names becomes the first legal action"""
    if order < MOVE_ORDER:
        return order
    code = order_code(v, i, order)
    for n in range(MOVES):
        if listed(v, i, n) == code:
            return order
    for action in range(v[0].actions):
        first = order_of(v, i, action)
        if first != NONE:
            return first
    return order


@wp.func
def count_moves(v: Views, i: int) -> int:
    """The orders to move among ``valid_orders``"""
    count = int(0)
    if v[0].force_switch[i] == 0:
        for n in range(MOVES):
            count += int(v[0].available[n, i] >= 0)
        if v[0].way[i] == Z_WAY:
            plain = count + 0
            for n in range(plain):
                count += int(fits_crystal(v, i, order_code(v, i, MOVE_ORDER + n)))
        elif v[0].way[i] != 0:
            count *= 2
    return count


@wp.func
def nth_move(v: Views, i: int, n: int, count: int) -> int:
    """The ``n``-th of the ``count`` orders to move"""
    if v[0].way[i] == Z_WAY:
        plain = int(0)
        for k in range(MOVES):
            plain += int(v[0].available[k, i] >= 0)
        left = n - plain
        if left >= 0:
            for k in range(plain):
                if fits_crystal(v, i, order_code(v, i, MOVE_ORDER + k)):
                    if left == 0:
                        return MOVE_ORDER + MOVES * Z_WAY + k
                    left -= 1
        return MOVE_ORDER + n
    if v[0].way[i] != 0 and n >= count // 2:
        return MOVE_ORDER + MOVES * v[0].way[i] + n - count // 2
    return MOVE_ORDER + n


@wp.func
def nth_switch(v: Views, b: Batch, i: int, n: int) -> int:
    """The ``n``-th of ``available_switches``, which are in the party's order, or NONE"""
    left = int(n)
    for position in range(b[0].size[v[0].me, i]):
        k = b[0].order[v[0].me, position, i]
        if ((v[0].switches[i] >> k) & 1) != 0:
            if left == 0:
                return k
            left -= 1
    return NONE


@wp.func
def count_switches(v: Views, i: int) -> int:
    count = int(0)
    for k in range(TEAM):
        count += (v[0].switches[i] >> k) & 1
    return count


@wp.func(inline=False)
def random_order(v: Views, b: Batch, i: int, draw: float) -> int:
    """``choose_random_singles_move``. ``draw`` is in [0, 1)."""
    if v[0].wait[i] != 0:
        return NONE
    switches = count_switches(v, i)
    moves = count_moves(v, i)
    pick = wp.min(int(draw * float(switches + moves)), switches + moves - 1)
    if pick < 0:
        return NONE
    if pick < switches:
        return nth_switch(v, b, i, pick)
    return nth_move(v, i, pick - switches, moves)


@wp.func(inline=False)
def choice_of(v: Views, b: Batch, i: int, order: int) -> int:
    """The engine's action for an order. Without one Showdown takes the first legal choice."""
    me = v[0].me
    if order == NONE:
        for action in range(MOVES + TEAM):
            if legal(b, i, me, action):
                return action
        return NO_ACTION
    if order < MOVE_ORDER:
        for position in range(b[0].size[me, i]):
            if b[0].order[me, position, i] == order:
                return MOVES + position
        return NO_ACTION
    if only_move(b, i, me) != -1:
        return 0
    if not (usable(b, i, me, 0) or usable(b, i, me, 1) or usable(b, i, me, 2) or usable(b, i, me, 3)):
        return 0
    row = key_of(v, order_code(v, i, order))
    for slot in range(MOVES):
        if b[0].slot_move[me, slot, i] == row:
            way = (order - MOVE_ORDER) // MOVES
            return wp.where(way > 0, TEAM + MOVES * way + slot, slot)
    return 0


@wp.func(inline=False)
def refuse(v: Views, b: Batch, i: int, choice: int):
    """Showdown refuses a choice for a reason the player was not told, and tells it with a new request"""
    if choice >= MOVES and choice < MOVES + TEAM:
        v[0].told_trapped[i] = 1
    else:
        v[0].told_disabled[i] = v[0].told_disabled[i] | (1 << wp.where(choice >= MOVES, (choice - MOVES - TEAM) % MOVES, choice))
    request(v, b, i)


# Opponents


@wp.func(inline=False)
def times(x: wp.float64, y: wp.float64) -> wp.float64:
    """A product rounded on its own, as in Python: the compiler would fuse it with a sum"""
    return x * y


@wp.func
def hp_share(v: Views, b: Batch, i: int, s: int, k: int) -> wp.float64:
    """``current_hp_fraction``"""
    if v[0].hp[s, k, i] == 0:
        return wp.float64(0.0)
    return wp.float64(v[0].hp[s, k, i]) / wp.float64(v[0].full_hp[s, k, i])


@wp.func
def multiplier(v: Views, r: Rules, i: int, kind: int, s: int, k: int) -> wp.float64:
    """``damage_multiplier`` of a type against a Pokemon"""
    both = r.multiplier[kind, type_id_of(v, i, s, k, 0), type_id_of(v, i, s, k, 1)]
    third = type_id_of(v, i, s, k, 2)
    if third == 0:
        return both
    return times(both, r.multiplier[kind, third, 0])


@wp.func
def base_stat(v: Views, r: Rules, i: int, s: int, k: int, stat: int) -> int:
    copied = v[0].stats_of[s, k, i]
    return r.base_stats[wp.where(copied != 0, copied - 1, v[0].shape[s, k, i]), stat]


@wp.func
def worst(v: Views, r: Rules, i: int, s: int, k: int, t: int, n: int) -> wp.float64:
    """The best multiplier of Pokemon ``k``'s types against ``n``"""
    most = multiplier(v, r, i, type_id_of(v, i, s, k, 0), t, n)
    for place in range(1, 3):
        kind = type_id_of(v, i, s, k, place)
        if kind != 0:
            most = wp.max(most, multiplier(v, r, i, kind, t, n))
    return most


@wp.func(inline=False)
def matchup(v: Views, b: Batch, r: Rules, i: int, k: int, n: int) -> wp.float64:
    """``_estimate_matchup`` of an own Pokemon against one of the opponent"""
    SPEED_WEIGHT  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    me = v[0].me
    foe = 1 - me
    score = worst(v, r, i, me, k, foe, n) - worst(v, r, i, foe, n, me, k)
    own = base_stat(v, r, i, me, k, SPE)
    theirs = base_stat(v, r, i, foe, n, SPE)
    if own > theirs:
        score = score + wp.float64(SPEED_WEIGHT)
    elif theirs > own:
        score = score - wp.float64(SPEED_WEIGHT)
    score = score + times(hp_share(v, b, i, me, k), wp.float64(HP_WEIGHT))
    return score - times(hp_share(v, b, i, foe, n), wp.float64(HP_WEIGHT))


@wp.func
def estimate(v: Views, r: Rules, i: int, s: int, k: int, stat: int) -> wp.float64:
    """``_stat_estimation``"""
    stage = v[0].boosts[s, k, stat, i]
    factor = wp.float64(2.0) / wp.float64(2 - wp.min(stage, 1))
    if stage > 1:
        factor = wp.float64(2 + stage) / wp.float64(2.0)
    return times(wp.float64(2 * base_stat(v, r, i, s, k, stat) + 36), factor)


@wp.func(inline=False)
def should_switch(v: Views, b: Batch, r: Rules, i: int, k: int, n: int) -> bool:
    """``_should_switch_out``"""
    me = v[0].me
    good = bool(False)
    for m in range(TEAM):
        if ((v[0].switches[i] >> m) & 1) != 0:
            if matchup(v, b, r, i, m, n) > wp.float64(0.0):
                good = True
    if not good:
        return False
    if v[0].boosts[me, k, DEF, i] <= -3 or v[0].boosts[me, k, SPD, i] <= -3:
        return True
    if v[0].boosts[me, k, ATK, i] <= -3 and v[0].stat[k, ATK, i] >= v[0].stat[k, SPA, i]:
        return True
    if v[0].boosts[me, k, SPA, i] <= -3 and v[0].stat[k, ATK, i] <= v[0].stat[k, SPA, i]:
        return True
    return matchup(v, b, r, i, k, n) < wp.float64(SWITCH_THRESHOLD)


@wp.func
def unhurt(v: Views, i: int, s: int, k: int) -> bool:
    return v[0].hp[s, k, i] > 0 and v[0].hp[s, k, i] == v[0].full_hp[s, k, i]


@wp.func
def should_dynamax(v: Views, b: Batch, r: Rules, i: int, k: int, n: int, standing: int) -> bool:
    """``_should_dynamax``"""
    me = v[0].me
    if standing == 1:
        return True
    if not unhurt(v, i, me, k):
        return False
    whole = int(0)
    for m in range(TEAM):
        whole += int(v[0].known[me, m, i] != 0 and unhurt(v, i, me, m))
    if whole == 1:
        return True
    return unhurt(v, i, 1 - me, n) and matchup(v, b, r, i, k, n) > wp.float64(0.0)


@wp.func(inline=False)
def heuristic_move(v: Views, b: Batch, r: Rules, i: int, k: int, n: int) -> int:
    """The move that ``choose_singles_move`` takes when it stays in"""
    me = v[0].me
    foe = 1 - me
    standing = int(0)
    left = int(TEAM)
    conditions = int(0)
    for m in range(TEAM):
        standing += int(v[0].known[me, m, i] != 0 and v[0].status[me, m, i] != FAINTED)
        left -= int(v[0].known[foe, m, i] != 0 and v[0].status[foe, m, i] == FAINTED)
    for side in range(N_SIDES):
        conditions += v[0].side[me, side, i]
    for m in range(MOVES):
        if v[0].available[m, i] < 0:
            break
        code = order_code(v, i, MOVE_ORDER + m)
        hazard = r.hazard[code]
        if left >= 3 and hazard != 0:
            if v[0].side[foe, hazard - 1, i] == 0:
                return MOVE_ORDER + m
        if conditions != 0 and r.clears[code] != 0 and standing >= 2:
            return MOVE_ORDER + m
    big = v[0].max_moves[i] != 0  # its moves are Max Moves, whose boosts poke-env reads another way
    if not big and v[0].hp[me, k, i] == v[0].full_hp[me, k, i] and matchup(v, b, r, i, k, n) > wp.float64(0.0):
        for m in range(MOVES):
            if v[0].available[m, i] < 0:
                break
            setup = r.setup[order_code(v, i, MOVE_ORDER + m)]
            if setup != 0:
                lowest = int(6)
                for stat in range(7):
                    if ((setup >> stat) & 1) != 0:
                        lowest = wp.min(lowest, v[0].boosts[me, k, stat, i])
                if lowest < 6:
                    return MOVE_ORDER + m
    physical = estimate(v, r, i, me, k, ATK) / estimate(v, r, i, foe, n, DEF)
    special = estimate(v, r, i, me, k, SPA) / estimate(v, r, i, foe, n, SPD)
    best = int(-1)
    top = wp.float64(0.0)
    for m in range(MOVES):
        if v[0].available[m, i] < 0:
            break
        code = order_code(v, i, MOVE_ORDER + m)
        kind = v[0].r_moves[code, 7]
        score = r.power[code]
        if as_max(v, i, m):
            score = r.max_power[code]
        if kind == type_id_of(v, i, me, k, 0) or kind == type_id_of(v, i, me, k, 1) or kind == type_id_of(v, i, me, k, 2):
            score = times(score, wp.float64(1.5))
        score = times(score, wp.where(v[0].r_moves[code, 6] == r.physical, physical, special))
        if not as_max(v, i, m):
            score = times(times(score, r.accuracy[code]), r.hits[code])
        score = times(score, multiplier(v, r, i, kind, foe, n))
        if best < 0 or score > top:
            best = m
            top = score
    if v[0].way[i] == DYNAMAX_WAY:
        if should_dynamax(v, b, r, i, k, n, standing):
            return MOVE_ORDER + MOVES * DYNAMAX_WAY + best
    return MOVE_ORDER + best


@wp.func(inline=False)
def heuristic_order(v: Views, b: Batch, r: Rules, i: int, draw: float) -> int:
    """``SimpleHeuristicsPlayer.choose_singles_move``. It never Terastallizes: poke-env does not tell it the Tera type of its Pokemon."""
    k = v[0].active[v[0].me, i] + 0
    n = v[0].active[1 - v[0].me, i] + 0
    if k < 0 or n < 0:
        return random_order(v, b, i, draw)
    switches = count_switches(v, i)
    if v[0].available[0, i] >= 0:
        leaves = switches != 0
        if leaves:
            leaves = should_switch(v, b, r, i, k, n)
        if not leaves:
            return heuristic_move(v, b, r, i, k, n)
    if switches == 0:
        return random_order(v, b, i, draw)
    best = int(NONE)
    top = wp.float64(0.0)
    for m in range(switches):
        other = nth_switch(v, b, i, m)
        score = matchup(v, b, r, i, other, n)
        if best == NONE or score > top:
            best = other
            top = score
    return best


@wp.func(inline=False)
def strongest_order(v: Views, b: Batch, r: Rules, i: int, draw: float) -> int:
    """``MaxBasePowerPlayer.choose_singles_move``"""
    best = int(NONE)
    top = wp.float64(0.0)
    for m in range(MOVES):
        if v[0].available[m, i] < 0:
            break
        power = r.power[order_code(v, i, MOVE_ORDER + m)]
        if as_max(v, i, m):
            power = r.max_power[order_code(v, i, MOVE_ORDER + m)]
        if best == NONE or power > top:
            best = MOVE_ORDER + m
            top = power
    if best == NONE:
        return random_order(v, b, i, draw)
    return best


@wp.func(inline=False)
def weighted_order(v: Views, b: Batch, i: int, first: float, second: float) -> int:
    """``SwitchWeightedRandomPlayer.choose_move``"""
    switches = count_switches(v, i)
    moves = count_moves(v, i)
    if switches + moves == 0:
        return NONE
    if moves == 0 or (switches > 0 and first < SWITCH_PROBABILITY):
        return nth_switch(v, b, i, wp.min(int(second * float(switches)), switches - 1))
    return nth_move(v, i, wp.min(int(second * float(moves)), moves - 1), moves)


@wp.func
def opponent_order(v: Views, b: Batch, r: Rules, i: int, policy: int, first: float, second: float) -> int:
    if v[0].wait[i] != 0:
        return NONE
    if policy == RANDOM:
        return weighted_order(v, b, i, first, second)
    if policy == MAX_BASE_POWER:
        return strongest_order(v, b, r, i, first)
    return heuristic_order(v, b, r, i, first)


# A step


@wp.func
def submit(v: Views, b: Batch, i: int, order: int, pending: wp.array2d(dtype=int)):
    """Send a choice to Showdown, which keeps it until the other side has chosen too, or refuses it"""
    choice = choice_of(v, b, i, order)
    if legal(b, i, v[0].me, choice):
        pending[v[0].me, i] = choice
    else:
        refuse(v, b, i, choice)


@wp.kernel
def _act(agent: Views, opponent: Views, b: Batch, r: Rules, policy: int, seeds: wp.array(dtype=int), ticks: wp.array(dtype=int),
         actions: wp.array(dtype=int), pending: wp.array2d(dtype=int), chosen: wp.array2d(dtype=int)):
    i = wp.tid()
    state = wp.rand_init(seeds[i], ticks[i])
    ticks[i] = ticks[i] + 1
    first = wp.randf(state)
    second = wp.randf(state)
    third = wp.randf(state)
    chosen[0, i] = SKIP
    chosen[1, i] = SKIP
    if b[0].ended[i] != 0:
        return
    if pending[0, i] == NO_ACTION and b[0].request[0, i] != WAIT:
        order = order_of(agent, i, actions[i])
        if order == NONE:
            order = random_order(agent, b, i, first)
        submit(agent, b, i, order, pending)
    if pending[1, i] == NO_ACTION and b[0].request[1, i] != WAIT:
        submit(opponent, b, i, played(opponent, i, opponent_order(opponent, b, r, i, policy, second, third)), pending)
    for s in range(2):
        if pending[s, i] == NO_ACTION and b[0].request[s, i] != WAIT:
            return
    for s in range(2):
        chosen[s, i] = pending[s, i]
        pending[s, i] = NO_ACTION


@wp.func(inline=False)
def state_value(v: Views, b: Batch, i: int) -> wp.float64:
    """The value whose change ``_state_reward`` pays"""
    VICTORY_VALUE  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    me = v[0].me
    value = wp.float64(0.0)
    for s in range(2):
        side = wp.where(s == 0, me, 1 - me)
        sign = wp.float64(1 - 2 * s)
        for place in range(v[0].seen[side, i]):
            k = v[0].order[side, place, i]
            own = hp_share(v, b, i, side, k)
            if v[0].status[side, k, i] == FAINTED:
                own = own - wp.float64(FAINTED_VALUE)
            value = value + sign * own
        value = value + sign * wp.float64(b[0].size[side, i] - v[0].seen[side, i])
    if b[0].ended[i] != 0:
        if b[0].winner[i] == me:
            value = value + wp.float64(VICTORY_VALUE)
        elif b[0].winner[i] == 1 - me:
            value = value - wp.float64(VICTORY_VALUE)
    return value


@wp.kernel
def _pay(v: Views, b: Batch, value: wp.array(dtype=wp.float64), reward: wp.array(dtype=wp.float64), terminated: wp.array(dtype=bool),
         truncated: wp.array(dtype=bool)):
    i = wp.tid()
    now = state_value(v, b, i)
    reward[i] = now - value[i]
    value[i] = now
    left = wp.vec2i(0, 0)
    unheard = b[0].size[v[0].me, i] + 0  # of the player's own: some only if the battle was over before the first request
    for s in range(2):
        left[s] = b[0].size[s, i]
        for k in range(b[0].size[s, i]):
            unheard = unheard - int(s == v[0].me and v[0].known[s, k, i] != 0)
            left[s] = left[s] - int(v[0].known[s, k, i] != 0 and v[0].status[s, k, i] == FAINTED)
    ended = b[0].ended[i] != 0
    terminated[i] = ended and ((left[0] == 0) != (left[1] == 0) or (unheard > 0 and b[0].winner[i] == 1 - v[0].me))
    truncated[i] = ended and not terminated[i]


@wp.kernel
def _refuse(v: Views, b: Batch, choices: wp.array(dtype=int)):
    """Refuse the choices given, NO_ACTION for none; for the tests"""
    i = wp.tid()
    if choices[i] != NO_ACTION:
        refuse(v, b, i, choices[i])


@wp.kernel
def _orders(v: Views, b: Batch, r: Rules, out: wp.array2d(dtype=int)):
    """What each action means, then the orders of the two opponents that do not draw; for the tests"""
    i = wp.tid()
    last = v[0].actions
    for action in range(last):
        out[action, i] = order_of(v, i, action)
    out[last, i] = NONE
    out[last + 1, i] = NONE
    if v[0].wait[i] == 0:
        out[last, i] = strongest_order(v, b, r, i, 0.0)
        out[last + 1, i] = heuristic_order(v, b, r, i, 0.0)


def rules_of(t: Tables, encoder, device) -> Rules:
    dex, codes = GenData.from_gen(t.gen), [*MOVE_IDS, *(f"hiddenpower{name.lower()}" for name in t.type_id), "recharge", "fight"]
    moves = [Move(name, gen=t.gen) if name in ("recharge", "fight") or name in dex.moves else None for name in codes]
    hazards = {name: SIDE_CONDITIONS.index(name) for name in SimpleHeuristicsPlayer.ENTRY_HAZARDS if name in SIDE_CONDITIONS}
    assert all(SimpleHeuristicsPlayer.ENTRY_HAZARDS[name] is SideCondition.from_data(name) for name in hazards)

    def setup(move) -> int:
        raises = move.boosts and sum(move.boosts.values()) >= 2 and move.target == "self"
        return sum(1 << BOOSTS.index(stat) for stat, by in move.boosts.items() if by > 0) if raises else 0
    kinds = [None, *(PokemonType[name.upper()] for name in encoder.types)]
    chart = np.ones((len(kinds),) * 3)
    for x, attack in enumerate(kinds[1:], 1):
        for y, first in enumerate(kinds[1:], 1):
            for z, second in enumerate(kinds):
                known = [kind for kind in (first, second) if kind and kind.name in dex.type_chart]
                if attack.name in dex.type_chart and first in known:  # poke-env fails on a second type "???", which Burn Up leaves
                    chart[x, y, z] = attack.damage_multiplier(*known, type_chart=dex.type_chart)
    r = Rules()
    r.physical = encoder.move_category_ids[MoveCategory.PHYSICAL.name.lower()]
    number = lambda values, dtype: wp.array(np.array(values), dtype=dtype, device=device)  # noqa: E731
    r.power = number([move.base_power if move else 0 for move in moves], wp.float64)
    r.max_power = number([DynamaxMove(move).base_power if move else 0 for move in moves], wp.float64)
    r.accuracy = number([move.accuracy if move else 0 for move in moves], wp.float64)
    r.hits = number([move.expected_hits if move else 1 for move in moves], wp.float64)
    r.hazard = number([hazards.get(name, -1) + 1 for name in codes], int)
    r.clears = number([name in SimpleHeuristicsPlayer.ANTI_HAZARDS_MOVES for name in codes], int)
    r.setup = number([setup(move) if move else 0 for move in moves], int)
    r.base_stats = number(rows(SPECIES_IDS, {name: [dex.pokedex[name]["baseStats"][stat] for stat in STATS] for name in t.species}), int)
    r.multiplier = number(chart, wp.float64)
    return r


@wp.kernel
def _new_battle(fresh: wp.array(dtype=bool), pending: wp.array2d(dtype=int), value: wp.array(dtype=wp.float64)):
    i = wp.tid()
    if fresh[i]:
        pending[0, i] = NO_ACTION
        pending[1, i] = NO_ACTION
        value[i] = wp.float64(0.0)


@wp.kernel
def _preview(b: Batch, fresh: wp.array(dtype=bool), seeds: wp.array(dtype=int), ticks: wp.array(dtype=int)):
    """``random_teampreview``: both players put their teams in a random order"""
    i = wp.tid()
    if fresh[i]:
        state = wp.rand_init(seeds[i], ticks[i])
        ticks[i] = ticks[i] + 1
        for s in range(2):
            for k in range(TEAM):
                b[0].start_order[s, k, i] = k
            for last in range(b[0].size[s, i] - 1, 0, -1):
                pick = wp.randi(state, 0, last + 1)
                kept = b[0].start_order[s, last, i] + 0
                b[0].start_order[s, last, i] = b[0].start_order[s, pick, i] + 0
                b[0].start_order[s, pick, i] = kept


class Match:
    """An engine's battles played as the environments play them: the agent is side 0 and acts through ``SinglesEnv``'s actions, a policy is side 1.

    An episode is one battle against a new random team, or with ``leagues`` (of each the trainers' teams) one of these Leagues: one battle after
    another until a loss, and with ``hard`` each starts as the one before ended. ``trainer`` counts through all Leagues. A lane whose battle ended starts the next one in the same step."""

    def __init__(self, engine, encoder, opponent: str, seeds: np.ndarray, leagues: list | None = None, hard: bool = False, designs=None):
        """The agent plays the teams that the engine holds, or those of ``designs`` (a ``TeamDesigns``)."""
        self.engine, self.policy, self.hard, self.designs, lanes, device = engine, OPPONENTS[opponent], hard, designs, engine.lanes, engine.device
        self.ticks, self.trainer = (wp.zeros(lanes, dtype=int, device=device) for _ in range(2))
        self.pending, self.chosen = (wp.full((2, lanes), start, dtype=int, device=device) for start in (NO_ACTION, SKIP))
        self.value, self.reward = (wp.zeros(lanes, dtype=wp.float64, device=device) for _ in range(2))
        self.terminated, self.truncated, self.done, self.fresh = (wp.zeros(lanes, dtype=bool, device=device) for _ in range(4))
        self.sheets, self.spare = blank(engine), blank(engine)
        if designs is None:
            wp.launch(_copy_team, dim=lanes, inputs=[engine._batch, 0, self.sheets, 0], device=device)
        sizes = [len(league) for league in leagues or ()]
        self.first_of = wp.array(np.cumsum([0, *sizes])[:len(sizes)], dtype=int, device=device)
        self.last_of = wp.array([int(k == size - 1) for size in sizes for k in range(size)], dtype=int, device=device)
        self.trainers = blank(engine, [team for league in leagues for team in league]) if leagues else self.spare
        self.teams = None if leagues else RandomTeams(engine, np.zeros((lanes, 4)))
        self.agent, self.opponent, self.rules = Observer(engine, encoder, 0), Observer(engine, encoder, 1), rules_of(engine.tables, encoder, device)
        self.before = lambda: None  # called when the teams of new battles are in place and ``fresh`` marks them
        self.reset(seeds)

    def reset(self, seeds: np.ndarray | None = None):
        """Start an episode in every lane. Each seed gives its lane streams for the choices, the opponent's teams, the battles and the own teams."""
        if seeds is not None:
            streams = np.array([np.random.SeedSequence(int(seed)).generate_state(13) for seed in seeds])
            self.seeds = wp.array(streams[:, 0] >> 1, dtype=int, device=self.engine.device)
            self.ticks.zero_()
            four = lambda first: streams[:, first:first + 4] & 0xFFFF  # noqa: E731
            if self.teams:
                self.teams.generator.seed.assign(four(1).astype(np.uint32))
            self.engine.battles.seed.assign(four(5).astype(np.uint32))
            if self.designs:
                self.designs.reseed(four(9))
        self.done.fill_(True)
        self.fresh.fill_(True)
        self._begin()

    def _begin(self):
        """Start the battles that ``fresh`` marks. ``done`` marks those that begin an episode."""
        engine = self.engine
        if self.designs:
            self.designs.fill(self.sheets, 0, self.done)
        wp.launch(_deal, dim=engine.lanes, device=engine.device,
                  inputs=[self.agent._views, engine._batch, self.sheets, self.trainers, self.first_of, self.trainer, self.fresh, self.done,
                  self.seeds, self.ticks])
        if self.teams:
            self.teams.fill(1, self.fresh)
        if engine.preview:
            wp.launch(_preview, dim=engine.lanes, inputs=[engine._batch, self.fresh, self.seeds, self.ticks], device=engine.device)
        self.before()
        engine.reset(self.fresh)
        wp.launch(_new_battle, dim=engine.lanes, inputs=[self.fresh, self.pending, self.value], device=engine.device)
        self.agent.follow(self.fresh)
        self.opponent.follow(self.fresh)

    def play(self, actions: wp.array):
        """One step of the environment: ``reward``, ``terminated`` and ``truncated`` of the battles, before any restarts"""
        engine = self.engine
        wp.launch(_act, dim=engine.lanes, device=engine.device,
                  inputs=[self.agent._views, self.opponent._views, engine._batch, self.rules, self.policy, self.seeds, self.ticks, actions,
                          self.pending, self.chosen])
        engine.step(self.chosen)
        self.agent.follow()
        self.opponent.follow()
        wp.launch(_pay, dim=engine.lanes, device=engine.device,
                  inputs=[self.agent._views, engine._batch, self.value, self.reward, self.terminated, self.truncated])

    def restart(self):
        """Start the next battle where one ended. ``done`` tells where the episode ended with it."""
        wp.launch(_next_battle, dim=self.engine.lanes, device=self.engine.device,
                  inputs=[self.agent._views, self.engine._batch, self.spare, self.last_of, self.hard, self.terminated, self.truncated, self.trainer,
                          self.fresh, self.done])
        self._begin()
