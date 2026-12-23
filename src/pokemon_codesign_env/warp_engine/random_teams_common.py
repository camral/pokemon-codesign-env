"""What the generators of random teams for Gens 5 to 9 share (data/random-battles/gen5 to gen9/teams.ts).

Each generation's file has its own rules and names Showdown's functions; this one has the parts that are the same in all of them. A Pokemon that
the generator can choose is a "mon" (a species with its sets), a move is its row in ``MOVE_IDS``, and typed Hidden Powers come after those.
As in ``random_teams``, every draw and the order of every list decide what comes next.
"""

from types import SimpleNamespace

import numpy as np
import warp as wp

from .rng import Seed, below, draw, next_seed
from .state import MOVES, TEAM, Batch
from .tables import ABILITY_IDS, CATEGORIES, CONDITION_BASE, GENDERS, HIDDEN_TYPES, ITEM_IDS, MOVE_IDS, STATS, A, I, M

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

ROLES = ("Fast Attacker", "Setup Sweeper", "Wallbreaker", "Bulky Attacker", "Bulky Setup", "Bulky Support", "Fast Support", "Staller", "AV Pivot",
         "Fast Bulky Setup", "Tera Blast user", "Dynamax User", "Z-Move user")
(FAST_ATTACKER, SETUP_SWEEPER, WALLBREAKER, BULKY_ATTACKER, BULKY_SETUP, BULKY_SUPPORT, FAST_SUPPORT, STALLER, AV_PIVOT, FAST_BULKY_SETUP, TERA_BLAST,
 DYNAMAX, Z_MOVE) = range(len(ROLES))
TYPES = ("Normal", *HIDDEN_TYPES, "Fairy", "Stellar")
KINDS = len(TYPES)
FIRST_HIDDEN = len(MOVE_IDS)  # Hidden Power of type k is move FIRST_HIDDEN + k
HIDDEN_FLYING = FIRST_HIDDEN + TYPES.index("Flying")
POOL, ABILITIES, SET_TYPES = 12, 3, 8  # the most moves, abilities and types in a set
COUNTED = ("technician", "skilllink", "recoil", "ironfist", "sheerforce", "physicalsetup", "speedsetup", "setup", "hazards", "recovery")
# ``own`` marks moves of the user's first type; ``called_...`` are the facts of the move that Nature Power calls, else the move's own
FACTS = ("row", "type", "category", "power", "priority", "fixed", "called_type", "called_category", "called_power", "no_stab", "own", "in_recovery",
         "in_setup", "in_second_setup", *COUNTED)
MON = ("species", "base", "level", "first_set", "sets", "item", "item_2", "required", "first_forme", "formes", "drawn", "type_1", "type_2", "hp",
       "atk", "def_", "spa", "spd", "spe", "gender", "nfe", "mega", "gigantamax", "wants_priority", "dry", "freezes", "clash_1", "clash_2",
       "signature")
SET = ("role", "types", "abilities", "moves", "rules", "ate", "filler")
PHYSICAL, SPECIAL, STATUS_MOVE = (CATEGORIES[name] for name in ("Physical", "Special", "Status"))
MALE, FEMALE = GENDERS["M"], GENDERS["F"]
F, N, X = (type(name, (), {key: k for k, key in enumerate(keys)}) for name, keys in dict(F=FACTS, N=MON, X=SET).items())
T = type("T", (), {name.lower(): k for k, name in enumerate(TYPES)})
Slots = wp.types.vector(length=TEAM, dtype=int)
Stats = wp.types.vector(length=6, dtype=int)  # HP, then STATS


@wp.struct
class Generator:
    gen: int
    monotypes: int  # the types that a Monotype team is drawn from
    # Data
    move: wp.array2d(dtype=int)  # [move, FACTS]
    mon: wp.array2d(dtype=int)  # [mon, MON]
    weak: wp.array2d(dtype=int)  # [mon, type]: doublings of the damage
    burns: wp.array(dtype=int)  # [type]: doublings of Fire's damage
    formes: wp.array2d(dtype=int)  # [forme, (species, base HP, whether it always has 1 HP)]
    bases: wp.array2d(dtype=int)  # [base species, first member and number of members]
    members: wp.array(dtype=int)  # the mons by base species
    start: wp.array(dtype=int)  # the base species to draw from
    sets: wp.array2d(dtype=int)  # [set, SET]
    set_moves: wp.array2d(dtype=int)
    set_abilities: wp.array2d(dtype=int)
    set_traits: wp.array2d(dtype=int)  # the abilities that its moves are chosen for: a Mega Evolution's own
    set_types: wp.array2d(dtype=int)
    set_rules: wp.array2d(dtype=int)  # the incompatible lists that matter to the set
    pairs: wp.array2d(dtype=int)
    rules: wp.array2d(dtype=int)  # incompatible lists: length and moves of the first, then of the second, a row each
    listed: wp.array2d(dtype=int)  # [2 * rule + side, move]
    unless: wp.array(dtype=int)  # [rule]: the preferred type that lifts it, or -1
    types: wp.array(dtype=int)  # the engine's id of each type above
    hidden_ivs: wp.array2d(dtype=int)  # [type, Stats]
    zero_attack_ivs: wp.array2d(dtype=int)
    type_crystals: wp.array(dtype=int)
    crystal: wp.array(dtype=int)  # [item]: whether it is a Z-Crystal
    # Work, per lane
    seed: wp.array(dtype=Seed)
    bag: wp.array2d(dtype=wp.int16)
    pool: wp.array2d(dtype=int)
    pool_size: wp.array(dtype=int)
    moves: wp.array2d(dtype=int)
    size: wp.array(dtype=int)
    pick: wp.array2d(dtype=int)
    failed: wp.array(dtype=int)


Gen = wp.array(dtype=Generator)


@wp.struct
class Team:
    """``teamDetails``"""
    rain: int
    sun: int
    sand: int
    snow: int
    status_cure: int
    spikes: int
    toxic_spikes: int
    stealth_rock: int
    sticky_web: int
    defog: int
    rapid_spin: int
    screens: int
    special: int  # the team has its Tera Blast, Dynamax or Z-Move user


@wp.struct
class Choice:
    """The set being made. ``kind`` is its preferred or Tera type, or -1."""
    mon: int
    chosen: int
    role: int
    kind: int


@wp.struct
class Count:
    """``MoveCounter``"""
    physical: int
    special: int
    status: int
    stab: int
    tera: int
    damaging: int
    first_type: int  # of the first damaging move
    priority: int
    technician: int
    skilllink: int
    recoil: int
    ironfist: int
    sheerforce: int
    physicalsetup: int
    speedsetup: int
    setup: int
    hazards: int
    recovery: int


@wp.func
def random(g: Gen, i: int, n: int) -> int:
    seed = next_seed(g[0].seed[i])
    g[0].seed[i] = seed
    return below(draw(seed), n)


@wp.func(inline=False)
def draw_bit(g: Gen, i: int, bits: int) -> int:
    """The place of a random one among the bits that are set"""
    total = int(0)
    for k in range(8):
        total += (bits >> k) & 1
    if total == 0:
        g[0].failed[i] = 1  # Showdown raises an error here
        return 0
    left = random(g, i, total)
    for k in range(8):
        if ((bits >> k) & 1) != 0:
            if left == 0:
                return k
            left -= 1
    return 0


@wp.func(inline=False)
def find(g: Gen, i: int, move: int) -> int:
    """The place of a move in the pool, or -1"""
    for k in range(g[0].pool_size[i]):
        if g[0].pool[k, i] == move:
            return k
    return -1


@wp.func
def offers(g: Gen, i: int, move: int) -> bool:
    return find(g, i, move) >= 0


@wp.func(inline=False)
def knows(g: Gen, i: int, move: int) -> bool:
    for k in range(g[0].size[i]):
        if g[0].moves[k, i] == move:
            return True
    return False


@wp.func
def has_type(g: Gen, mon: int, kind: int) -> bool:
    return kind >= 0 and (g[0].mon[mon, N.type_1] == kind or g[0].mon[mon, N.type_2] == kind)


@wp.func(inline=False)
def has_trait(g: Gen, x: Choice, ability: int) -> bool:
    for k in range(ABILITIES):
        if g[0].set_traits[x.chosen, k] == ability:
            return True
    return False


@wp.func(inline=False)
def pop(g: Gen, i: int, move: int):
    """Take a move out of the pool, if it is there"""
    at = find(g, i, move)
    if at >= 0:
        last = g[0].pool_size[i] - 1
        g[0].pool[at, i] = g[0].pool[last, i] + 0
        g[0].pool_size[i] = last


@wp.func
def full(g: Gen, i: int) -> bool:
    """Whether all that is left of the pool fits"""
    return g[0].size[i] + g[0].pool_size[i] <= MOVES


@wp.func(inline=False)
def typed(g: Gen, x: Choice, move: int, kind: int) -> int:
    """``getMoveType`` of a move whose own type is ``kind``"""
    if g[0].move[move, F.own] != 0:
        return g[0].mon[x.mon, N.type_1]
    if move == M.terablast:
        return x.kind
    if (move == M.ragingbull or move == M.ivycudgel) and g[0].mon[x.mon, N.signature] >= 0:
        return g[0].mon[x.mon, N.signature]
    if kind == T.normal and g[0].sets[x.chosen, X.ate] >= 0:
        return g[0].sets[x.chosen, X.ate]
    return kind


@wp.func(inline=False)
def counts(g: Gen, x: Choice, move: int) -> bool:
    """Whether ``MoveCounter`` counts the type of a move with power"""
    if g[0].move[move, F.called_power] == 0:
        return False
    return g[0].move[move, F.no_stab] == 0 or (g[0].mon[x.mon, N.wants_priority] != 0 and g[0].move[move, F.priority] > 0)


@wp.func(inline=False)
def count_type(g: Gen, i: int, x: Choice, kind: int) -> int:
    """``counter.get`` of a type"""
    total = int(0)
    for k in range(g[0].size[i]):
        move = g[0].moves[k, i]
        if counts(g, x, move):
            total += int(typed(g, x, move, g[0].move[move, F.called_type]) == kind)
    return total


@wp.func(inline=False)
def count(g: Gen, i: int, x: Choice) -> Count:
    """``queryMoves``"""
    c = Count()
    c.first_type = -1
    for k in range(g[0].size[i]):
        move = g[0].moves[k, i]
        fixed = g[0].move[move, F.fixed] != 0
        if not fixed:
            category = g[0].move[move, F.called_category]
            c.physical += int(category == PHYSICAL)
            c.special += int(category == SPECIAL)
            c.status += int(category == STATUS_MOVE)
        attacks = counts(g, x, move)
        if attacks:
            kind = typed(g, x, move, g[0].move[move, F.called_type])
            c.stab += int(has_type(g, x.mon, kind))
            c.tera += int(kind == x.kind)
        if fixed or attacks:
            c.damaging += 1
            if c.first_type < 0:
                c.first_type = g[0].move[move, F.called_type] + 0
        quick = g[0].move[move, F.priority] > 0
        if move == M.grassyglide:
            quick = quick or has_trait(g, x, A.grassysurge)
        c.priority += int(quick and g[0].move[move, F.called_power] != 0)
        c.technician += g[0].move[move, F.technician]
        c.skilllink += g[0].move[move, F.skilllink]
        c.recoil += g[0].move[move, F.recoil]
        c.ironfist += g[0].move[move, F.ironfist]
        c.sheerforce += g[0].move[move, F.sheerforce]
        c.physicalsetup += g[0].move[move, F.physicalsetup]
        c.speedsetup += g[0].move[move, F.speedsetup]
        c.setup += g[0].move[move, F.setup]
        c.hazards += g[0].move[move, F.hazards]
        c.recovery += g[0].move[move, F.recovery]
    return c


@wp.func(inline=False)
def incompatible(g: Gen, i: int, rule: int):
    """``incompatibleMoves``"""
    if full(g, i):
        return
    for k in range(g[0].size[i]):
        known = g[0].moves[k, i]
        for side in range(2):  # a known move of the second list bars the first list, then the other way round
            if g[0].listed[2 * rule + 1 - side, known] != 0:
                row = 2 * rule + side
                for m in range(g[0].rules[row, 0]):
                    barred = g[0].rules[row, 1 + m]
                    if barred != known and find(g, i, barred) >= 0:
                        pop(g, i, barred)
                        if full(g, i):
                            return


@wp.func
def first_hidden(g: Gen, i: int) -> int:
    """The first Hidden Power in the pool, or -1"""
    for k in range(g[0].pool_size[i]):
        if g[0].pool[k, i] >= FIRST_HIDDEN:
            return g[0].pool[k, i] + 0
    return -1


@wp.func
def hidden_power(g: Gen, i: int) -> int:
    """The type of the set's Hidden Power, or -1"""
    for k in range(g[0].size[i]):
        if g[0].moves[k, i] >= FIRST_HIDDEN:
            return g[0].moves[k, i] - FIRST_HIDDEN
    return -1


@wp.func(inline=False)
def cull_pairs(g: Gen, i: int):
    """The part of ``cullMovePool`` about moves that belong together"""
    if g[0].size[i] == MOVES - 2:
        paired = int(0)
        for p in range(g[0].pairs.shape[0]):
            first = find(g, i, g[0].pairs[p, 0])
            second = find(g, i, g[0].pairs[p, 1])
            if first >= 0 and second >= 0:
                if ((paired >> first) & 1) != 0 or ((paired >> second) & 1) != 0:
                    g[0].failed[i] = 1  # Showdown raises an error here
                paired = paired | (1 << first) | (1 << second)
        alone = int(-1)
        total = int(0)
        for k in range(g[0].pool_size[i]):
            if ((paired >> k) & 1) == 0:
                alone = g[0].pool[k, i] + 0
                total += 1
        if total == 1:
            pop(g, i, alone)
    if g[0].size[i] == MOVES - 1:
        for p in range(g[0].pairs.shape[0]):
            if find(g, i, g[0].pairs[p, 0]) >= 0 and find(g, i, g[0].pairs[p, 1]) >= 0:
                pop(g, i, g[0].pairs[p, 0])
                pop(g, i, g[0].pairs[p, 1])


@wp.func(inline=False)
def cull(g: Gen, i: int, team: Team, x: Choice):
    """``cullMovePool``"""
    if hidden_power(g, i) >= 0:
        while first_hidden(g, i) >= 0:
            pop(g, i, first_hidden(g, i))
    if full(g, i):
        return
    cull_pairs(g, i)
    if team.screens != 0:
        if g[0].gen == 9:
            pop(g, i, M.auroraveil)
        if g[0].pool_size[i] >= MOVES + 2:
            pop(g, i, M.reflect)
            pop(g, i, M.lightscreen)
            if g[0].gen < 9 and full(g, i):
                return
    if team.sticky_web != 0:
        pop(g, i, M.stickyweb)
        if full(g, i):
            return
    if team.stealth_rock != 0:
        pop(g, i, M.stealthrock)
        if full(g, i):
            return
    if team.defog != 0 or team.rapid_spin != 0:
        pop(g, i, M.defog)
        pop(g, i, M.rapidspin)
        if full(g, i):
            return
    if team.toxic_spikes != 0:
        pop(g, i, M.toxicspikes)
        if full(g, i):
            return
    if team.spikes >= 2:
        pop(g, i, M.spikes)
        if full(g, i):
            return
    if team.status_cure != 0:
        pop(g, i, M.aromatherapy)
        pop(g, i, M.healbell)
        if full(g, i):
            return
    for k in range(g[0].sets[x.chosen, X.rules]):
        rule = g[0].set_rules[x.chosen, k]
        if g[0].unless[rule] < 0 or g[0].unless[rule] != x.kind:
            incompatible(g, i, rule)
    if team.stealth_rock == 0 and g[0].sets[x.chosen, X.filler] >= 0:
        pop(g, i, g[0].sets[x.chosen, X.filler])


@wp.func(inline=False)
def add(g: Gen, i: int, move: int, team: Team, x: Choice):
    """``addMove``"""
    size = g[0].size[i] + 0
    if find(g, i, move) < 0 or size >= MOVES:
        g[0].failed[i] = 1  # Showdown raises an error, or gives a fifth move
        return
    g[0].moves[size, i] = move
    g[0].size[i] = size + 1
    pop(g, i, move)
    cull(g, i, team, x)


@wp.func(inline=False)
def want(g: Gen, i: int, move: int, team: Team, x: Choice):
    """Add a move if the pool has it"""
    if find(g, i, move) >= 0:
        add(g, i, move, team, x)


# Which moves of the pool ``gather`` lists
PRIORITY, STAB, OWN_TYPE, HAZARD, HEALING, BOOSTING, BEST_BOOSTING, PIVOT, ATTACKING, COVERAGE = range(10)


@wp.func(inline=False)
def gather(g: Gen, i: int, x: Choice, wanted: int, kind: int) -> int:
    """List the moves of the pool that one step chooses among in ``pick``, and return how many there are"""
    total = int(0)
    for k in range(g[0].pool_size[i]):
        move = g[0].pool[k, i]
        attacks = g[0].move[move, F.power] != 0
        plain = attacks and g[0].move[move, F.no_stab] == 0
        own = typed(g, x, move, g[0].move[move, F.type])
        yes = bool(False)
        if wanted == PRIORITY:
            yes = attacks and g[0].move[move, F.priority] > 0 and has_type(g, x.mon, own)
            if move == M.grassyglide and g[0].gen == 9:
                yes = has_type(g, x.mon, own) and has_trait(g, x, A.grassysurge)
        elif wanted == STAB:
            yes = plain and own == kind
        elif wanted == OWN_TYPE:
            yes = plain and has_type(g, x.mon, own)
        elif wanted == HAZARD:
            yes = move == M.spikes or move == M.toxicspikes
        elif wanted == HEALING:
            yes = g[0].move[move, F.in_recovery] != 0
        elif wanted == BOOSTING:
            yes = g[0].move[move, F.in_setup] != 0
        elif wanted == BEST_BOOSTING:
            yes = g[0].move[move, F.in_setup] != 0 and g[0].move[move, F.in_second_setup] == 0
        elif wanted == PIVOT:
            yes = move == M.uturn or move == M.voltswitch
        elif wanted == ATTACKING:
            yes = g[0].move[move, F.no_stab] == 0 and g[0].move[move, F.category] != STATUS_MOVE
        elif wanted == COVERAGE:
            yes = plain and own != kind
        if yes:
            g[0].pick[total, i] = move
            total += 1
    return total


@wp.func(inline=False)
def enforce(g: Gen, i: int, wanted: int, kind: int, team: Team, x: Choice) -> bool:
    """Add one of the moves that ``gather`` lists, if there are any"""
    total = gather(g, i, x, wanted, kind)
    if total > 0:
        drawn = random(g, i, total)
        add(g, i, g[0].pick[drawn, i] + 0, team, x)
    return total > 0


@wp.func
def take(g: Gen, i: int, left: int) -> int:
    """Draw one of the first ``left`` listed moves and move the last one into its place"""
    drawn = random(g, i, left)
    move = g[0].pick[drawn, i] + 0
    g[0].pick[drawn, i] = g[0].pick[left - 1, i] + 0
    return move


@wp.func(inline=False)
def pour(g: Gen, i: int):
    """Add all that is left of the pool, in its order (Gen 9)"""
    size = g[0].size[i] + 0
    for k in range(g[0].pool_size[i]):
        g[0].moves[size + k, i] = g[0].pool[k, i] + 0
    g[0].size[i] = size + g[0].pool_size[i]
    g[0].pool_size[i] = 0


@wp.func(inline=False)
def add_all(g: Gen, i: int, team: Team, x: Choice) -> bool:
    """The start of ``randomMoveset`` before Gen 9: whether the pool was so small that all of it is in the set now"""
    cull(g, i, team, x)
    if g[0].pool_size[i] > MOVES:
        return False
    while g[0].pool_size[i] > 0 and g[0].failed[i] == 0:
        drawn = random(g, i, g[0].pool_size[i])
        add(g, i, g[0].pool[drawn, i] + 0, team, x)
    return True


@wp.func(inline=False)
def add_attacks(g: Gen, i: int, covers: bool, attacks: bool, team: Team, x: Choice):
    """A damaging move if there is none (unless it ``attacks`` anyway), and for a role that ``covers`` one of another type if there is only one"""
    c = count(g, i, x)
    if c.damaging == 0 and not attacks:
        enforce(g, i, ATTACKING, 0, team, x)
        c = count(g, i, x)
    if covers and c.damaging == 1:
        enforce(g, i, COVERAGE, c.first_type, team, x)


@wp.func(inline=False)
def add_rest(g: Gen, i: int, team: Team, x: Choice):
    """The end of ``randomMoveset``"""
    while g[0].size[i] < MOVES and g[0].pool_size[i] > 0 and g[0].failed[i] == 0:
        if g[0].gen == 9 and full(g, i):
            pour(g, i)
            return
        drawn = random(g, i, g[0].pool_size[i])
        move = g[0].pool[drawn, i] + 0
        add(g, i, move, team, x)
        for p in range(g[0].pairs.shape[0]):
            if move == g[0].pairs[p, 0]:
                want(g, i, g[0].pairs[p, 1], team, x)
            if move == g[0].pairs[p, 1]:
                want(g, i, g[0].pairs[p, 0], team, x)


@wp.func(inline=False)
def add_own_type(g: Gen, i: int, team: Team, x: Choice) -> bool:
    """Before Gen 9: a move of the preferred type if there is none, then one of the user's types if there is none. Returns whether it finds none."""
    if x.kind >= 0:
        if count_type(g, i, x, x.kind) == 0:
            enforce(g, i, STAB, x.kind, team, x)
    c = count(g, i, x)
    if c.stab != 0:
        return False
    return not enforce(g, i, OWN_TYPE, 0, team, x)


@wp.func(inline=False)
def draw_ability(g: Gen, i: int, x: Choice, allowed: int, weather: int) -> int:
    """The end of ``getAbility``: one of the allowed abilities, else of those for a weather, else any"""
    bits = allowed
    if bits == 0:
        bits = weather
    if bits == 0:
        bits = (1 << g[0].sets[x.chosen, X.abilities]) - 1
    return g[0].set_abilities[x.chosen, draw_bit(g, i, bits)]


@wp.func(inline=False)
def helmet(g: Gen, i: int, x: Choice, ability: int, regenerates: bool, c: Count) -> bool:
    """Whether a set gets a Rocky Helmet. ``regenerates``: a Pokemon with Regenerator may."""
    bulk = g[0].mon[x.mon, N.hp] + g[0].mon[x.mon, N.def_]
    if ability == A.roughskin:
        return True
    if ability == A.regenerator:
        if regenerates and bulk >= 180:
            return random(g, i, 2) == 0
        return False
    if c.setup == 0 and c.recovery != 0 and g[0].weak[x.mon, T.fighting] < 1 and bulk > 200:
        return random(g, i, 2) == 0
    return False


@wp.func(inline=False)
def draw_forme(g: Gen, i: int, mon: int) -> int:
    """``getForme``"""
    forme = g[0].mon[mon, N.first_forme] + 0
    if g[0].mon[mon, N.drawn] != 0:
        forme += random(g, i, g[0].mon[mon, N.formes])
    return forme


@wp.func(inline=False)
def begin_set(g: Gen, i: int, mon: int, allowed: int) -> Choice:
    """Draw one of the allowed sets of a mon and its preferred type, and lay out its pool of moves"""
    x = Choice()
    x.mon = mon
    x.chosen = g[0].mon[mon, N.first_set] + draw_bit(g, i, allowed)
    x.role = g[0].sets[x.chosen, X.role] + 0
    x.kind = -1
    if g[0].sets[x.chosen, X.types] > 0:
        x.kind = g[0].set_types[x.chosen, random(g, i, g[0].sets[x.chosen, X.types])] + 0
    g[0].size[i] = 0
    g[0].pool_size[i] = g[0].sets[x.chosen, X.moves]
    for k in range(g[0].sets[x.chosen, X.moves]):
        g[0].pool[k, i] = g[0].set_moves[x.chosen, k]
    return x


@wp.func
def hit_points(base: int, iv: int, ev: int, level: int) -> int:
    return (2 * base + iv + ev // 4 + 100) * level // 100 + 10


@wp.func(inline=False)
def health_ev(g: Gen, i: int, x: Choice, item: int, ability: int, iv: int, rock: int) -> int:
    """The HP EVs that give the best number of hit points, before Gen 9. ``rock`` is how weak it is to Stealth Rock."""
    sludge = item == I.leftovers or item == I.blacksludge
    substitute = knows(g, i, M.substitute) and not sludge
    drum = knows(g, i, M.bellydrum) and (item == I.sitrusberry or ability == A.gluttony)
    crashes = knows(g, i, M.highjumpkick) or knows(g, i, M.jumpkick)
    ev = int(85)
    while ev > 1:
        hp = hit_points(g[0].mon[x.mon, N.hp], iv, ev, g[0].mon[x.mon, N.level])
        if substitute:
            if (hp % 4 == 0) == (item == I.sitrusberry or item == I.salacberry or ability == A.powerconstruct):
                break
        elif drum:
            if hp % 2 == 0:
                break
        elif crashes:
            if hp % 2 > 0:
                break
        else:
            if rock <= 0 or ability == A.regenerator or (rock == 1 and (sludge or item == I.lifeorb)):
                break
            if (hp % (4 // rock) == 0) == (item == I.sitrusberry):
                break
        ev -= 4
    return ev


@wp.func(inline=False)
def nihilego_ev(g: Gen, mon: int, iv: Stats, special_ev: int) -> int:
    """The Special Defense EVs with which Nihilego's Beast Boost raises its Special Attack"""
    ev = int(85)
    level = g[0].mon[mon, N.level]
    special = (2 * g[0].mon[mon, N.spa] + iv[3] + special_ev // 4) * level // 100 + 5
    while ev > 1:
        if special >= (2 * g[0].mon[mon, N.spd] + iv[4] + ev // 4) * level // 100 + 5:
            break
        ev -= 4
    return ev


@wp.func(inline=False)
def shuffle(g: Gen, i: int):
    size = g[0].size[i] + 0
    for k in range(size - 1):
        other = k + random(g, i, size - k)
        move = g[0].moves[k, i] + 0
        g[0].moves[k, i] = g[0].moves[other, i] + 0
        g[0].moves[other, i] = move


@wp.func(inline=False)
def write_set(g: Gen, b: Batch, i: int, s: int, slot: int, x: Choice, forme: int, item: int, ability: int, iv: Stats, ev: Stats):
    """Write the set to the battle's team, with the last draws of ``randomSet`` (gender and shiny)"""
    level = g[0].mon[x.mon, N.level]
    kind_bits = int(0)
    power_bits = int(0)
    for stat in range(6):
        place = stat + int(stat == 3 or stat == 4) - 2 * int(stat == 5)  # Hidden Power reads Speed before the special stats
        kind_bits += (iv[stat] & 1) << place
        power_bits += ((iv[stat] >> 1) & 1) << place
        if stat > 0:
            b[0].spread[s, slot, stat - 1, i] = iv[stat] + ev[stat] // 4
    hidden = hidden_power(g, i)
    if hidden < 0:
        hidden = 1 + kind_bits * 15 // 63
    b[0].hidden_type[s, slot, i] = g[0].types[hidden]
    b[0].hidden_power[s, slot, i] = power_bits * 40 // 63 + 30
    b[0].max_hp[s, slot, i] = hit_points(g[0].formes[forme, 1], iv[0], ev[0], level)
    if g[0].formes[forme, 2] != 0:
        b[0].max_hp[s, slot, i] = 1

    gender = g[0].mon[x.mon, N.gender] + 0
    if gender < 0 and g[0].gen > 5:  # a battle draws it in Gen 5
        gender = MALE
        if random(g, i, 2) != 0:
            gender = FEMALE
    b[0].start_gender[s, slot, i] = gender
    b[0].shiny[s, slot, i] = int(random(g, i, 1024) == 0)
    for k in range(MOVES):
        b[0].start_moves[s, slot, k, i] = -1
        if k < g[0].size[i]:
            b[0].start_moves[s, slot, k, i] = g[0].move[g[0].moves[k, i], F.row]
        b[0].start_pp[s, slot, k, i] = -1
    b[0].start_hp[s, slot, i] = -1
    b[0].start_status[s, slot, i] = 0
    b[0].start_species[s, slot, i] = g[0].formes[forme, 0]
    b[0].start_item[s, slot, i] = item
    b[0].start_ability[s, slot, i] = ability
    b[0].level[s, slot, i] = level
    b[0].happiness[s, slot, i] = 255
    b[0].raised[s, slot, i] = 0
    b[0].lowered[s, slot, i] = 0
    b[0].gigantamax[s, slot, i] = g[0].mon[x.mon, N.gigantamax]
    b[0].tera_type[s, slot, i] = 0
    if g[0].gen == 9:
        b[0].tera_type[s, slot, i] = g[0].types[x.kind]


@wp.func(inline=False)
def fits(g: Gen, mon: int, chosen: Slots, dry: Slots, size: int, doubly_weak: int) -> bool:
    """Whether a mon keeps the team within the limits on types and weaknesses, and gets on with its members (``getPokemonCompatibility``).
    ``dry`` marks members whose ability makes Fire a weakness. A mon with ``doubly_weak`` doublings cannot join another one with two."""
    frozen = int(0)
    best = int(0)
    for k in range(size):
        other = chosen[k]
        frozen += g[0].mon[other, N.freezes]
        best += int(g[0].mon[other, N.level] == 100)
        if (g[0].mon[mon, N.clash_1] & g[0].mon[other, N.clash_2]) != 0 or (g[0].mon[mon, N.clash_2] & g[0].mon[other, N.clash_1]) != 0:
            return False
    if (g[0].mon[mon, N.freezes] != 0 and frozen >= 4) or (g[0].mon[mon, N.level] == 100 and best >= 1):
        return False
    for kind in range(KINDS):
        alike = int(0)
        weak = int(0)
        doubly = int(0)
        for k in range(size):
            other = chosen[k]
            alike += int(has_type(g, other, kind))
            weak += int(g[0].weak[other, kind] > 0)
            doubly += int(g[0].weak[other, kind] > 1)
            if kind == T.fire:
                weak += dry[k]
        if has_type(g, mon, kind) and alike >= 2:
            return False
        if g[0].weak[mon, kind] > 0 and weak >= 3:
            return False
        if g[0].weak[mon, kind] >= doubly_weak and doubly >= 1:
            return False
        if kind == T.fire and g[0].mon[mon, N.dry] != 0 and weak >= 3:
            return False
    return True


@wp.func
def dries(g: Gen, mon: int, ability: int) -> int:
    return int((ability == A.dryskin or ability == A.fluffy) and g[0].weak[mon, T.fire] == 0)


@wp.func
def draw_base(g: Gen, i: int, left: int) -> int:
    """Take a random base species out of the ``left`` ones in the bag"""
    drawn = random(g, i, left)
    base = int(g[0].bag[drawn, i])
    g[0].bag[drawn, i] = wp.int16(int(g[0].bag[left - 1, i]))
    return base


@wp.func(inline=False)
def excluded(g: Gen, mon: int, names: Slots, size: int) -> bool:
    for k in range(size):
        if g[0].mon[mon, N.species] == names[k]:
            return True
    return False


@wp.func(inline=False)
def fill_bag(g: Gen, i: int, names: Slots, size: int) -> int:
    """The base species to draw from (``getPokemonPool``) for a team that has the species in ``names``. Returns how many there are."""
    total = int(0)
    if size == 0:
        total = int(g[0].start.shape[0])
        for k in range(total):
            g[0].bag[k, i] = wp.int16(g[0].start[k])
        return total
    for mon in range(g[0].mon.shape[0]):
        if excluded(g, mon, names, size):
            continue
        base = g[0].mon[mon, N.base]
        formes = int(0)
        first = int(-1)
        for k in range(g[0].bases[base, 1]):
            other = g[0].members[g[0].bases[base, 0] + k]
            if not excluded(g, other, names, size):
                formes += 1
                if first < 0:
                    first = other
        if first == mon:
            for copy in range(wp.min((formes + 2) // 3, 3)):
                g[0].bag[total, i] = wp.int16(base)
                total += 1
    return total


@wp.func(inline=False)
def draw_member(g: Gen, i: int, base: int, has_mega: bool, names: Slots, size: int) -> int:
    """A random forme of a base species in Gens 6 and 7: one that Mega Evolves if the team has none and there is one"""
    can_mega = bool(False)
    for k in range(g[0].bases[base, 1]):
        mon = g[0].members[g[0].bases[base, 0] + k]
        can_mega = can_mega or (not has_mega and g[0].mon[mon, N.mega] != 0 and not excluded(g, mon, names, size))
    total = int(0)
    for k in range(g[0].bases[base, 1]):
        mon = g[0].members[g[0].bases[base, 0] + k]
        if (g[0].mon[mon, N.mega] != 0) == can_mega and not excluded(g, mon, names, size):
            g[0].pick[total, i] = mon
            total += 1
    if total == 0:
        g[0].failed[i] = 1  # Showdown raises an error here
        return 0
    drawn = random(g, i, total)
    return g[0].pick[drawn, i] + 0


@wp.func(inline=False)
def on_team(g: Gen, base: int, chosen: Slots, size: int) -> bool:
    for k in range(size):
        if g[0].mon[chosen[k], N.base] == base:
            return True
    return False


@wp.func(inline=False)
def track(g: Gen, i: int, ability: int, before: Team) -> Team:
    """What the team has with the set just made, before Gen 9. A weather counts in Gens 5 to 7 only, where abilities ask for it."""
    team = before
    team.rain = wp.max(team.rain, int(ability == A.drizzle or knows(g, i, M.raindance)))
    team.sun = wp.max(team.sun, int(ability == A.drought or knows(g, i, M.sunnyday)))
    team.sand = wp.max(team.sand, int(ability == A.sandstream))
    team.snow = wp.max(team.snow, int(ability == A.snowwarning or knows(g, i, M.hail)))
    team.status_cure = wp.max(team.status_cure, int(knows(g, i, M.aromatherapy) or knows(g, i, M.healbell)))
    team.spikes += int(knows(g, i, M.spikes))
    team.toxic_spikes = wp.max(team.toxic_spikes, int(knows(g, i, M.toxicspikes)))
    team.stealth_rock = wp.max(team.stealth_rock, int(knows(g, i, M.stealthrock)))
    team.sticky_web = wp.max(team.sticky_web, int(knows(g, i, M.stickyweb)))
    team.defog = wp.max(team.defog, int(knows(g, i, M.defog)))
    team.rapid_spin = wp.max(team.rapid_spin, int(knows(g, i, M.rapidspin)))
    team.screens = wp.max(team.screens, int(knows(g, i, M.auroraveil) or (knows(g, i, M.reflect) and knows(g, i, M.lightscreen))))
    return team


def prepare(engine, seeds: np.ndarray, *, recovery: str, setup: str, second_setup: str, pairs: tuple, rules: tuple, clashes: tuple,
            filler=lambda s: "") -> Generator:
    """The data of a generation's generator. The arguments are its lists: names of moves or species separated by spaces. ``second_setup`` are
    the setup moves that a set takes only if it can have no other. A rule is two lists of incompatible moves ("status" stands for every status
    move), when it holds for a set, and the preferred type that lifts it. ``filler`` names the move that a set drops until the team has
    Stealth Rock."""
    t, lanes, device = engine.tables, engine.lanes, engine.device
    g, data = Generator(), t.random
    g.gen, g.monotypes = t.gen, data["monotypes"]
    at, mons = MOVE_IDS | {f"hiddenpower{name.lower()}": FIRST_HIDDEN + k for k, name in enumerate(TYPES)}, data["mons"]
    number = lambda values, dtype=int: wp.array(np.array(values), dtype=dtype, device=device)  # noqa: E731
    zeros = lambda *shape, dtype=int: wp.zeros((*shape, lanes), dtype=dtype, device=device)  # noqa: E731
    padded = lambda values, size: [*values, *[0] * (size - len(values))]  # noqa: E731
    order = list(mons)

    move_table = np.zeros((FIRST_HIDDEN + KINDS, len(FACTS)), np.int32)
    for name, move in data["moves"].items():
        called = move.get("called", move)
        row = dict(row=MOVE_IDS["hiddenpower" if name.startswith("hiddenpower") else name], type=TYPES.index(move["type"]),
                   category=CATEGORIES[move["category"]], power=move["power"], priority=move["priority"], fixed=called["damaging"],
                   called_type=TYPES.index(called["type"]), called_category=CATEGORIES[called["category"]], called_power=called["power"],
                   no_stab=name in data["noStab"], own=name in ("judgment", "multiattack", "revelationdance"), in_recovery=name in recovery.split(),
                   in_setup=name in setup.split(), in_second_setup=name in second_setup.split()) | move["counts"]
        move_table[at[name]] = [int(row[column]) for column in FACTS]
    g.move = number(move_table)

    def weakness(attack: str, name: str) -> int:
        """``getEffectiveness``, 0 for types that the generation does not have"""
        return sum(int(t.effect[t.type_id[attack], t.type_id[kind]]) for kind in t.species[name]["types"]) if attack in t.type_id else 0
    bases = list(data["formes"])
    g.members = number([order.index(name) for base in bases for name in data["formes"][base]])
    g.bases = number([[sum(len(data["formes"][base]) for base in bases[:k]), len(data["formes"][bases[k]])] for k in range(len(bases))])
    g.start = number([bases.index(base) for base in data["start"]])
    signatures = dict(taurospaldeacombat="Fighting", taurospaldeablaze="Fire", taurospaldeaaqua="Water", ogerponwellspring="Water",
                      ogerponhearthflame="Fire", ogerponcornerstone="Rock")  # the types of Raging Bull and Ivy Cudgel
    sided = lambda name, side: sum((name in pair[side].split()) << k for k, pair in enumerate(clashes))  # noqa: E731
    rows, sets, formes = [], [], []
    for name, mon in mons.items():
        species, items = t.species[name], [*(ITEM_IDS.get(item, 0) for item in mon["items"]), 0, 0]
        kinds, stats, ice = [TYPES.index(kind) for kind in species["types"]] + [-1], species["baseStats"], weakness("Ice", name)
        gender = "M" if species["baseSpecies"] == "Greninja" and t.gen in (7, 9) else species["gender"]
        rows.append(dict(
            species=t.species_id[name], base=bases.index(species["baseSpecies"]), level=mon["level"], first_set=len(sets), sets=len(mon["sets"]),
            item=items[0], item_2=items[1], required=at[mon["move"]] if mon["move"] else -1, first_forme=len(formes), formes=len(mon["formes"]),
            drawn=mon["drawn"], type_1=kinds[0], type_2=kinds[1], hp=stats["hp"], atk=stats["atk"], def_=stats["def"], spa=stats["spa"],
            spd=stats["spd"], spe=stats["spe"], gender=GENDERS[gender] if gender else -1, nfe=mon["nfe"], mega=mon["mega"],
            gigantamax=mon["gigantamax"], wants_priority=name in data["priorityPokemon"],
            dry=weakness("Fire", name) == 0 and bool({"dryskin", "fluffy"} & set(species["abilities"])),
            freezes=t.gen > 5 and (ice > 0 or ice > -2 and "Water" in species["types"]), clash_1=sided(name, 0), clash_2=sided(name, 1),
            signature=TYPES.index(signatures[name]) if name in signatures else -1))
        sets += [SimpleNamespace(id=name, base=species["baseSpecies"], kinds=species["types"], **x) for x in mon["sets"]]
        formes += [[t.species_id[forme], t.species[forme]["baseStats"]["hp"], t.species[forme].get("maxHP") == 1] for forme in mon["formes"]]
    g.mon, g.formes = number([[int(row[column]) for column in MON] for row in rows]), number(formes)
    g.weak = number([[weakness(attack, name) for attack in TYPES] for name in mons])
    g.burns = number([int(t.effect[t.type_id["Fire"], t.type_id[kind]]) if kind in t.type_id else 0 for kind in TYPES])
    g.types = number([t.type_id.get(name, 0) for name in TYPES])

    rules = [(*rule, None, None)[:4] for rule in rules]
    lists = [[at[name] for name in (data["statusMoves"] if side == "status" else side.split()) if name in data["moves"]]
             for rule in rules for side in rule[:2]]
    g.rules = number([padded([len(x), *x], 1 + max(map(len, lists))) for x in lists])
    listed = np.zeros((len(lists), len(move_table)), np.int32)
    for k, x in enumerate(lists):
        listed[k, x] = 1
    g.listed, g.unless = number(listed), number([TYPES.index(rule[3]) if rule[3] else -1 for rule in rules])

    def holds(k: int, x) -> bool:
        """Whether a rule can take a move out of a set's pool"""
        pool = {at[name] for name in x.movepool}
        first, second = pool & set(lists[2 * k]), pool & set(lists[2 * k + 1])
        return bool(first and second) and len(first | second) > 1 and (rules[k][2] is None or rules[k][2](x))
    ruled = [[k for k in range(len(rules)) if holds(k, x)] for x in sets]
    changed = dict(aerilate="Flying", galvanize="Electric", pixilate="Fairy", refrigerate="Ice")  # what an ability makes of Normal moves
    ate = [next((TYPES.index(kind) for ability, kind in changed.items() if ability in x.traits), -1) for x in sets]
    g.sets = number([[ROLES.index(x.role), len(x.types), len(x.abilities), len(x.movepool), len(ruled[k]), ate[k],
                      at[filler(x)] if filler(x) else -1] for k, x in enumerate(sets)])
    g.set_moves = number([padded([at[name] for name in x.movepool], POOL) for x in sets])
    g.set_abilities = number([padded([ABILITY_IDS[name] for name in x.abilities], ABILITIES) for x in sets])
    g.set_traits = number([padded([ABILITY_IDS[name] for name in x.traits], ABILITIES) for x in sets])
    g.set_types = number([padded([TYPES.index(name) for name in x.types], SET_TYPES) for x in sets])
    g.set_rules = number([padded(x, max(map(len, ruled))) for x in ruled])
    g.pairs = number([[at[name] for name in pair.split()] for pair in pairs])
    g.hidden_ivs = number([[data["hiddenIvs"].get(name, {}).get(stat, 31) for stat in ("hp", *STATS)] for name in TYPES])
    g.zero_attack_ivs = number([[data["zeroAttackIvs"].get(name, {}).get(stat, 0 if stat == "atk" else 31) for stat in ("hp", *STATS)]
                                for name in TYPES])
    g.type_crystals = number([ITEM_IDS.get(data["typeCrystals"].get(name), 0) for name in TYPES])
    crystal = np.zeros(CONDITION_BASE, np.int32)
    crystal[[ITEM_IDS[name] for name in data["crystals"]]] = 1
    g.crystal = number(crystal)

    g.seed = wp.array(np.asarray(seeds, np.uint32), dtype=Seed, device=device)
    g.bag, g.pool, g.pick = zeros(len(data["start"]), dtype=wp.int16), zeros(POOL), zeros(max(POOL, *map(len, data["formes"].values())))
    g.moves, g.pool_size, g.size, g.failed = zeros(MOVES), zeros(), zeros(), zeros()
    return g
