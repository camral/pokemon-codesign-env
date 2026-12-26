"""Showdown's generators of random teams as kernels: the same seed gives the same team. This file has ``RandomTeams`` for every generation, and the
Gen 4 generator (data/random-battles/gen4/teams.ts); those of Gens 1 to 3 are in ``random_teams_1`` to ``random_teams_3``, those of Gens 5 to 9 are in ``random_teams_5`` to
``random_teams_9``.

Its data is the ``random`` part of the generation's JSON. The code keeps the names and the order of the original, because every draw and the order
of every list decide what comes next. A list that ``fastPop`` shortens moves its last member into the gap.
"""

from importlib import import_module

import numpy as np
import warp as wp

from ..showdown import _poke_env_can_represent
from .rng import Seed, below, draw, next_seed
from .state import MOVES, TEAM, Batch, old_hidden_power, old_hidden_type
from .tables import ABILITY_IDS, CATEGORIES, GENDERS, HIDDEN_TYPES, ITEM_IDS, MOVE_IDS, STATS, M, Tables

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

ROLES = ("Fast Attacker", "Setup Sweeper", "Wallbreaker", "Bulky Attacker", "Bulky Setup", "Bulky Support", "Fast Support", "Staller", "Berry Sweeper", "Generalist",
         "Thief user")
FAST_ATTACKER, SETUP_SWEEPER, WALLBREAKER, BULKY_ATTACKER, BULKY_SETUP, BULKY_SUPPORT, FAST_SUPPORT, STALLER, BERRY_SWEEPER, GENERALIST, THIEF_USER = range(len(ROLES))
POOL, ABILITIES = 16, 3  # the most moves in a pool and abilities in a set

# The lists of the original
RECOVERY = "healorder milkdrink moonlight morningsun recover roost slackoff softboiled synthesis"
PHYSICAL_SETUP = "bellydrum bulkup curse dragondance howl meditate screech swordsdance"
SETUP = ("acidarmor agility bellydrum bulkup calmmind curse dragondance growth howl irondefense meditate nastyplot raindance rockpolish sunnyday "
         "swordsdance tailglow")
HAZARDS = "spikes stealthrock toxicspikes"
STATUS_INFLICTING = "hypnosis stunspore thunderwave toxic willowisp yawn"
MOVE_PAIRS = ("lightscreen reflect", "sleeptalk rest", "protect wish", "leechseed substitute", "focuspunch substitute", "raindance rest")
INCOMPATIBLE = (  # "status" stands for every status move
    ("status", "healingwish switcheroo trick"), (SETUP, "uturn"), (SETUP, HAZARDS), (SETUP, "pursuit toxic"), (PHYSICAL_SETUP, PHYSICAL_SETUP),
    ("fakeout uturn", "switcheroo trick"), ("substitute", "uturn"), ("rest", "substitute"), ("explosion", "destinybond painsplit rest trick"),
    ("surf", "hydropump"), ("bodyslam return", "bodyslam doubleedge"), ("energyball leafstorm", "leafblade leafstorm powerwhip"),
    ("lavaplume", "fireblast overheat"), ("closecombat", "drainpunch"), ("discharge", "thunderbolt"), ("gunkshot", "poisonjab"),
    ("payback", "pursuit"), ("protect", "swordsdance"), ("flamethrower", "overheat"), ("encore", "roar"), ("explosion", "whirlwind"),
    ("switcheroo", "suckerpunch"), ("bodyslam", "healingwish"), ("agility", "vacuumwave"),
    (STATUS_INFLICTING, STATUS_INFLICTING))  # the last pair counts for every role but Staller
NAMED = ("aromatherapy bellydrum calmmind counter explosion facade fakeout focuspunch gyroball hail healbell healingwish judgment "
         "leafstorm lightscreen megahorn metalburst outrage protect pursuit raindance rapidspin reflect rest seismictoss selfdestruct "
         "sleeptalk solarbeam spikes spore stealthrock substitute suckerpunch sunnyday switcheroo toxic toxicspikes transform trick "
         "trickroom uturn volttackle waterspout wish batonpass bulkup dragondance endure flail hypnosis reversal swordsdance agility destinybond present thief").split()
MONS = ("aerodactyl cloyster delibird dewgong ditto farfetchd giratinaorigin groudon honchkrow jirachi latias latios marowak metagross "
         "palkia parasect pikachu rampardos shedinja shuckle smeargle toxicroak tyranitar hippowdon abomasnow wobbuffet yanmega "
        "armaldo blaziken crobat deoxys deoxysattack dodrio forretress furret heracross hitmonlee linoone medicham primeape raticate unown "
        "yanma gligar magcargo murkrow qwilfish starmie xatu").split()
FACTS = ("row", "hidden", "type", "category", "power", "priority", "no_stab", "damaging", "in_recovery", "in_setup",
         "skilllink", "recoil", "setup", "hazards", "recovery")  # the last five as ``MoveCounter`` counts them
MON = ("species", "base", "level", "first_set", "sets", "item", "cosmetic", "cosmetics", "type_1", "type_2", "hp", "atk", "def_", "spa",
       "spd", "spe", "gender", "one_hp", "wants_priority", "dry_skin")
PHYSICAL, SPECIAL, STATUS_MOVE = (CATEGORIES[name] for name in ("Physical", "Special", "Status"))
TYPES = ("Normal", *HIDDEN_TYPES)
ATTEMPTS = 25  # ``max_attempts`` of ``ShowdownRandomTeam``
GMAX = 14  # the column of ``species_table`` with a species' G-Max Move


def _constants(name: str, values: dict):
    """An object whose attributes are Warp integer constants"""
    return type(name, (), values)


I = _constants("I", ITEM_IDS)  # noqa: E741
A = _constants("A", ABILITY_IDS)
R = _constants("R", {name: k for k, name in enumerate(NAMED)})  # moves that the code names come first in the generator's own move ids
P = _constants("P", {name: k + 1 for k, name in enumerate(MONS)})
F = _constants("F", {name: k for k, name in enumerate(FACTS)})
N = _constants("N", {name: k for k, name in enumerate(MON)})
T = _constants("T", {name.lower(): k for k, name in enumerate(TYPES)})
Slots = wp.types.vector(length=TEAM, dtype=int)


@wp.struct
class Generator:
    # Data
    move: wp.array2d(dtype=int)  # [move, FACTS]
    mon: wp.array2d(dtype=int)  # [mon, MON]
    named: wp.array(dtype=int)  # a mon's number in MONS, or 0
    weak: wp.array2d(dtype=int)  # [mon, type]: doublings of the damage
    bases: wp.array2d(dtype=int)  # [base species, first mon and number of mons]
    formes: wp.array(dtype=int)  # the mons by base species
    start: wp.array(dtype=int)  # the base species to draw from
    sets: wp.array2d(dtype=int)  # [set, (role, preferred type, number of abilities, number of moves, second preferred type)]
    set_moves: wp.array2d(dtype=int)
    set_abilities: wp.array2d(dtype=int)
    pairs: wp.array2d(dtype=int)
    rules: wp.array2d(dtype=int)  # incompatible lists: length and moves of the first, then of the second, a row each
    listed: wp.array2d(dtype=int)  # [2 * rule + side, move]
    spared: int  # bits of the roles that the last of these rules does not count for
    types: wp.array(dtype=int)  # the engine's id of each type above
    hidden_ivs: wp.array2d(dtype=int)  # [type, (HP, *STATS)]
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
    status_cure: int
    spikes: int
    toxic_spikes: int
    rapid_spin: int
    screens: int
    one_spikes: int  # the same in Gen 2, where nobody else needs Spikes then


@wp.struct
class Count:
    """``MoveCounter``"""
    physical: int
    special: int
    status: int
    stab: int
    damaging: int
    first_type: int  # of the first damaging move
    skilllink: int
    recoil: int
    priority: int
    setup: int
    hazards: int
    recovery: int


@wp.func
def random(g: Gen, i: int, n: int) -> int:
    seed = next_seed(g[0].seed[i])
    g[0].seed[i] = seed
    return below(draw(seed), n)


@wp.func
def find(g: Gen, i: int, move: int) -> int:
    """The place of a move in the pool, or -1"""
    for k in range(g[0].pool_size[i]):
        if g[0].pool[k, i] == move:
            return k
    return -1


@wp.func
def knows(g: Gen, i: int, move: int) -> bool:
    for k in range(g[0].size[i]):
        if g[0].moves[k, i] == move:
            return True
    return False


@wp.func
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


@wp.func
def move_type(g: Gen, mon: int, move: int) -> int:
    """``getMoveType``"""
    if move == R.judgment:
        return g[0].mon[mon, N.type_1]
    return g[0].move[move, F.type]


@wp.func
def has_type(g: Gen, mon: int, kind: int) -> bool:
    return kind >= 0 and (g[0].mon[mon, N.type_1] == kind or g[0].mon[mon, N.type_2] == kind)


@wp.func
def counts(g: Gen, mon: int, move: int) -> bool:
    """Whether ``MoveCounter`` counts the type of a move with power"""
    if g[0].move[move, F.power] == 0:
        return False
    return g[0].move[move, F.no_stab] == 0 or (g[0].mon[mon, N.wants_priority] != 0 and g[0].move[move, F.priority] > 0)


@wp.func(inline=False)
def count_type(g: Gen, i: int, mon: int, kind: int) -> int:
    """``counter.get`` of a type"""
    total = int(0)
    for k in range(g[0].size[i]):
        move = g[0].moves[k, i]
        if move_type(g, mon, move) == kind and counts(g, mon, move):
            total += 1
    return total


@wp.func(inline=False)
def count(g: Gen, i: int, mon: int) -> Count:
    """``queryMoves``"""
    c = Count()
    c.first_type = -1
    for k in range(g[0].size[i]):
        move = g[0].moves[k, i]
        fixed = g[0].move[move, F.damaging] != 0
        if not fixed:
            category = g[0].move[move, F.category]
            c.physical += int(category == PHYSICAL)
            c.special += int(category == SPECIAL)
            c.status += int(category == STATUS_MOVE)
        typed = counts(g, mon, move)
        if typed and has_type(g, mon, move_type(g, mon, move)):
            c.stab += 1
        if fixed or typed:
            c.damaging += 1
            if c.first_type < 0:
                c.first_type = g[0].move[move, F.type]
        c.skilllink += g[0].move[move, F.skilllink]
        c.recoil += g[0].move[move, F.recoil]
        c.priority += int(g[0].move[move, F.power] != 0 and g[0].move[move, F.priority] > 0)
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
        if g[0].move[g[0].pool[k, i], F.hidden] != 0:
            return g[0].pool[k, i] + 0
    return -1


@wp.func(inline=False)
def cull(g: Gen, i: int, team: Team, role: int):
    """``cullMovePool``"""
    hidden = bool(False)
    for k in range(g[0].size[i]):
        if g[0].move[g[0].moves[k, i], F.hidden] != 0:
            hidden = True
    if hidden:
        while first_hidden(g, i) >= 0:
            pop(g, i, first_hidden(g, i))
    if full(g, i):
        return
    if g[0].size[i] == MOVES - 2:
        paired = int(0)
        for p in range(g[0].pairs.shape[0]):
            first = find(g, i, g[0].pairs[p, 0])
            second = find(g, i, g[0].pairs[p, 1])
            if first >= 0 and second >= 0:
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
    if team.screens != 0 and g[0].pool_size[i] >= MOVES + 2:
        pop(g, i, R.reflect)
        pop(g, i, R.lightscreen)
        if full(g, i):
            return
    if team.one_spikes != 0:
        pop(g, i, R.spikes)
        if full(g, i):
            return
    if team.rapid_spin != 0:
        pop(g, i, R.rapidspin)
        if full(g, i):
            return
    if team.toxic_spikes != 0:
        pop(g, i, R.toxicspikes)
        if full(g, i):
            return
    if team.spikes >= 2:
        pop(g, i, R.spikes)
        if full(g, i):
            return
    if team.status_cure != 0:
        pop(g, i, R.aromatherapy)
        pop(g, i, R.healbell)
        if full(g, i):
            return
    last = g[0].rules.shape[0] // 2 - 1
    for rule in range(last + 1 - ((g[0].spared >> role) & 1)):
        incompatible(g, i, rule)


@wp.func(inline=False)
def add(g: Gen, i: int, move: int, team: Team, role: int):
    """``addMove``"""
    size = g[0].size[i] + 0
    if find(g, i, move) < 0 or size >= MOVES:
        g[0].failed[i] = 1  # Showdown raises an error here
        return
    g[0].moves[size, i] = move
    g[0].size[i] = size + 1
    pop(g, i, move)
    cull(g, i, team, role)


# Which moves of the pool ``gather`` lists
PRIORITY, STAB, OWN_TYPE, HAZARD, HEALING, BOOSTING, ATTACKING, COVERAGE = range(8)


@wp.func(inline=False)
def gather(g: Gen, i: int, mon: int, wanted: int, kind: int) -> int:
    """List the moves of the pool that one step chooses among in ``pick``, and return how many there are"""
    total = int(0)
    for k in range(g[0].pool_size[i]):
        move = g[0].pool[k, i]
        attacks = g[0].move[move, F.power] != 0
        plain = attacks and g[0].move[move, F.no_stab] == 0
        own = move_type(g, mon, move)
        yes = bool(False)
        if wanted == PRIORITY:
            yes = attacks and g[0].move[move, F.priority] > 0 and has_type(g, mon, own)
        elif wanted == STAB:
            yes = plain and own == kind
        elif wanted == OWN_TYPE:
            yes = plain and has_type(g, mon, own)
        elif wanted == HAZARD:
            yes = move == R.spikes or move == R.toxicspikes
        elif wanted == HEALING:
            yes = g[0].move[move, F.in_recovery] != 0
        elif wanted == BOOSTING:
            yes = g[0].move[move, F.in_setup] != 0
        elif wanted == ATTACKING:
            yes = g[0].move[move, F.no_stab] == 0 and g[0].move[move, F.category] != STATUS_MOVE
        elif wanted == COVERAGE:
            yes = plain and own != kind
        if yes:
            g[0].pick[total, i] = move
            total += 1
    return total


@wp.func(inline=False)
def enforce(g: Gen, i: int, mon: int, wanted: int, kind: int, team: Team, role: int):
    """Add one of the moves that ``gather`` lists, if there are any"""
    total = gather(g, i, mon, wanted, kind)
    if total > 0:
        drawn = random(g, i, total)
        add(g, i, g[0].pick[drawn, i], team, role)


@wp.func(inline=False)
def needs_type(g: Gen, i: int, mon: int, kind: int) -> bool:
    """``moveEnforcementCheckers``"""
    if kind == T.normal or count_type(g, i, mon, kind) != 0:
        return False
    if kind == T.bug:
        return find(g, i, R.megahorn) >= 0
    if kind == T.flying:
        return g[0].named[mon] != P.aerodactyl
    if kind == T.grass:
        return g[0].mon[mon, N.atk] >= 100 or find(g, i, R.leafstorm) >= 0 or find(g, i, R.solarbeam) >= 0
    if kind == T.poison:
        return has_type(g, mon, T.ghost) or has_type(g, mon, T.grass) or has_type(g, mon, T.ground)
    if kind == T.psychic:
        return has_type(g, mon, T.fighting) or find(g, i, R.calmmind) >= 0
    if kind == T.rock:
        return g[0].mon[mon, N.atk] >= 80
    if kind == T.steel:
        return g[0].named[mon] == P.metagross
    return True


@wp.func(inline=False)
def moveset(g: Gen, i: int, mon: int, role: int, preferred: int, guts: bool, team: Team):
    """``randomMoveset``"""
    cull(g, i, team, role)
    if g[0].pool_size[i] <= MOVES:
        while g[0].pool_size[i] > 0 and g[0].failed[i] == 0:
            drawn = random(g, i, g[0].pool_size[i])
            add(g, i, g[0].pool[drawn, i] + 0, team, role)
        return
    if guts and find(g, i, R.facade) >= 0:
        add(g, i, R.facade, team, role)
    if find(g, i, R.seismictoss) >= 0:
        add(g, i, R.seismictoss, team, role)
    if find(g, i, R.spore) >= 0:
        add(g, i, R.spore, team, role)
    if find(g, i, R.volttackle) >= 0:
        add(g, i, R.volttackle, team, role)
    if role == BULKY_SUPPORT and team.rapid_spin == 0:
        if find(g, i, R.rapidspin) >= 0:
            add(g, i, R.rapidspin, team, role)
    if role == BULKY_ATTACKER or role == BULKY_SETUP or g[0].mon[mon, N.wants_priority] != 0:
        enforce(g, i, mon, PRIORITY, 0, team, role)
    for slot in range(2):
        kind = g[0].mon[mon, N.type_1 + slot]
        if kind < 0:
            break
        left = gather(g, i, mon, STAB, kind)
        while left > 0 and g[0].failed[i] == 0:
            if not needs_type(g, i, mon, kind):
                break
            drawn = random(g, i, left)
            move = g[0].pick[drawn, i] + 0
            left -= 1
            g[0].pick[drawn, i] = g[0].pick[left, i] + 0
            add(g, i, move, team, role)
    if preferred >= 0:
        if count_type(g, i, mon, preferred) == 0:
            enforce(g, i, mon, STAB, preferred, team, role)
    c = count(g, i, mon)
    if c.stab == 0:
        enforce(g, i, mon, OWN_TYPE, 0, team, role)
    if team.spikes != 0 and find(g, i, R.toxicspikes) >= 0:
        add(g, i, R.toxicspikes, team, role)
    else:
        enforce(g, i, mon, HAZARD, 0, team, role)
    if role == BULKY_SUPPORT or role == BULKY_ATTACKER or role == BULKY_SETUP or role == STALLER:
        enforce(g, i, mon, HEALING, 0, team, role)
    if role == STALLER:
        if find(g, i, R.protect) >= 0:
            add(g, i, R.protect, team, role)
        if find(g, i, R.toxic) >= 0:
            add(g, i, R.toxic, team, role)
        if find(g, i, R.wish) >= 0:
            add(g, i, R.wish, team, role)
    if role == SETUP_SWEEPER or role == BULKY_SETUP:
        enforce(g, i, mon, BOOSTING, 0, team, role)
    c = count(g, i, mon)
    if c.damaging == 0:
        enforce(g, i, mon, ATTACKING, 0, team, role)
    if role == FAST_ATTACKER or role == SETUP_SWEEPER or role == BULKY_ATTACKER or role == WALLBREAKER:
        c = count(g, i, mon)
        if c.damaging == 1:
            enforce(g, i, mon, COVERAGE, c.first_type, team, role)
    while g[0].size[i] < MOVES and g[0].pool_size[i] > 0 and g[0].failed[i] == 0:
        drawn = random(g, i, g[0].pool_size[i])
        move = g[0].pool[drawn, i] + 0
        add(g, i, move, team, role)
        for p in range(g[0].pairs.shape[0]):
            if move == g[0].pairs[p, 0] and find(g, i, g[0].pairs[p, 1]) >= 0:
                add(g, i, g[0].pairs[p, 1], team, role)
            if move == g[0].pairs[p, 1] and find(g, i, g[0].pairs[p, 0]) >= 0:
                add(g, i, g[0].pairs[p, 0], team, role)


@wp.func(inline=False)
def choose_ability(g: Gen, i: int, mon: int, chosen: int, team: Team) -> int:
    """``getAbility``"""
    total = g[0].sets[chosen, 2]
    if total <= 1:
        return g[0].set_abilities[chosen, 0]
    c = count(g, i, mon)
    if g[0].named[mon] == P.dewgong:
        return wp.where(knows(g, i, R.raindance), A.hydration, A.thickfat)
    if g[0].named[mon] == P.cloyster and c.skilllink != 0:
        return A.skilllink
    allowed = int(0)
    weather = int(0)
    for k in range(total):
        ability = g[0].set_abilities[chosen, k]
        bad = (ability == A.chlorophyll or ability == A.leafguard) and team.sun == 0
        bad = bad or (ability == A.swiftswim and team.rain == 0) or (ability == A.rockhead and c.recoil == 0)
        bad = bad or (ability == A.skilllink and c.skilllink == 0)
        allowed += int(not bad) << k
        weather += int(ability == A.chlorophyll or ability == A.leafguard or ability == A.swiftswim) << k
    if allowed == 0:
        allowed = weather
    if allowed == 0:
        allowed = (1 << total) - 1
    left = random(g, i, (allowed & 1) + ((allowed >> 1) & 1) + ((allowed >> 2) & 1))
    for k in range(total):
        if ((allowed >> k) & 1) != 0:
            if left == 0:
                return g[0].set_abilities[chosen, k]
            left -= 1
    return 0


@wp.func(inline=False)
def priority_item(g: Gen, i: int, mon: int, ability: int, role: int, c: Count) -> int:
    """``getPriorityItem``, or 0"""
    name = g[0].named[mon]
    speed = g[0].mon[mon, N.spe]
    if g[0].mon[mon, N.item] != 0:
        random(g, i, 1)
        return g[0].mon[mon, N.item]
    if name == P.latias or name == P.latios:
        return I.souldew
    if name == P.marowak:
        return I.thickclub
    if name == P.pikachu:
        return I.lightball
    if name == P.shedinja or name == P.smeargle or (name == P.delibird and knows(g, i, R.counter)):
        return I.focussash
    if name == P.wobbuffet:
        return I.custapberry
    if name == P.ditto:
        drawn = random(g, i, 3)
        return wp.where(drawn == 0, I.choicescarf, wp.where(drawn == 1, I.quickpowder, I.sitrusberry))
    if name == P.rampardos and role == FAST_ATTACKER:
        return I.choicescarf
    if name == P.honchkrow:
        return I.lifeorb
    if name == P.shuckle:
        return I.leftovers
    if ability == A.poisonheal or knows(g, i, R.facade):
        return I.toxicorb
    if ability == A.speedboost and name == P.yanmega:
        return I.lifeorb
    if knows(g, i, R.healingwish) or knows(g, i, R.switcheroo) or knows(g, i, R.trick):
        if speed >= 60 and speed <= 108 and role != WALLBREAKER and c.priority == 0:
            return I.choicescarf
        return wp.where(c.physical > c.special, I.choiceband, I.choicespecs)
    if knows(g, i, R.bellydrum):
        return I.sitrusberry
    if knows(g, i, R.waterspout):
        return I.choicescarf
    if ability == A.magicguard:
        return I.lifeorb
    if knows(g, i, R.lightscreen) and knows(g, i, R.reflect):
        return I.lightclay
    if knows(g, i, R.rest) and not knows(g, i, R.sleeptalk) and ability != A.naturalcure and ability != A.shedskin:
        return wp.where(knows(g, i, R.raindance) and ability == A.hydration, I.damprock, I.chestoberry)
    if ability == A.unburden:
        return I.sitrusberry
    if role == STALLER:
        return I.leftovers
    return 0


@wp.func(inline=False)
def other_item(g: Gen, i: int, mon: int, ability: int, role: int, lead: bool, c: Count) -> int:
    """``getItem``"""
    name = g[0].named[mon]
    speed = g[0].mon[mon, N.spe]
    bulk = g[0].mon[mon, N.hp] + g[0].mon[mon, N.def_] + g[0].mon[mon, N.spd]
    scarf = role != WALLBREAKER and speed >= 60 and speed <= 108 and c.priority == 0 and not knows(g, i, R.pursuit)
    if knows(g, i, R.pursuit) and knows(g, i, R.suckerpunch):
        if count_type(g, i, mon, T.dark) >= 1 + int(g[0].mon[mon, N.wants_priority] != 0):
            return I.blackglasses
    if c.special == 4:
        if scarf and g[0].mon[mon, N.spa] >= 90:
            if random(g, i, 2) < 1:
                return I.choicescarf
        return I.choicespecs
    if c.special == 3 and role == FAST_ATTACKER and (knows(g, i, R.explosion) or knows(g, i, R.selfdestruct)):
        return I.choicescarf
    if c.special == 3 and knows(g, i, R.uturn):
        return I.choicespecs
    if c.physical == 4 and name != P.jirachi and not knows(g, i, R.fakeout) and not knows(g, i, R.rapidspin):
        if scarf and (g[0].mon[mon, N.atk] >= 100 or ability == A.purepower or ability == A.hugepower):
            if random(g, i, 2) < 1:
                return I.choicescarf
        return I.choiceband
    if has_type(g, mon, T.normal) and knows(g, i, R.fakeout) and count_type(g, i, mon, T.normal) != 0:
        return I.silkscarf
    if name == P.palkia:
        return I.lustrousorb
    if name == P.farfetchd:
        return I.stick
    if knows(g, i, R.outrage) and c.setup != 0 and not knows(g, i, R.sleeptalk):
        return I.lumberry
    if knows(g, i, R.protect) or knows(g, i, R.substitute):
        return I.leftovers
    if role == FAST_SUPPORT and lead and bulk < 255 and c.recovery == 0 and (c.hazards != 0 or c.setup != 0):
        if c.recoil == 0 or ability == A.rockhead:
            return I.focussash
    if role == FAST_SUPPORT:
        return wp.where(c.physical + c.special >= 3 and not knows(g, i, R.rapidspin) and not knows(g, i, R.uturn), I.lifeorb, I.leftovers)
    if c.status == 0 and role == FAST_ATTACKER:
        belt = count_type(g, i, mon, T.dragon) == 0 and count_type(g, i, mon, T.normal) == 0 and count_type(g, i, mon, T.poison) == 0
        for k in range(g[0].size[i]):
            move = g[0].moves[k, i]
            kind = g[0].move[move, F.type]
            if g[0].move[move, F.no_stab] != 0 and (kind == T.dragon or kind == T.normal or kind == T.poison):
                belt = False
        if belt:
            return I.expertbelt
    if (role == FAST_ATTACKER or role == SETUP_SWEEPER or role == WALLBREAKER) and not knows(g, i, R.rapidspin):
        return I.lifeorb
    return I.leftovers


@wp.func
def hit_points(base: int, iv: int, ev: int, level: int) -> int:
    return (2 * base + iv + ev // 4 + 100) * level // 100 + 10


@wp.func(inline=False)
def random_set(g: Gen, b: Batch, i: int, s: int, slot: int, mon: int, team: Team):
    """``randomSet``, written to the battle's team"""
    species = g[0].mon[mon, N.species] + 0
    if g[0].mon[mon, N.cosmetics] > 0:
        drawn = random(g, i, 1 + g[0].mon[mon, N.cosmetics])
        if drawn > 0:
            species = g[0].mon[mon, N.cosmetic] + drawn - 1
    chosen = g[0].mon[mon, N.first_set] + random(g, i, g[0].mon[mon, N.sets])
    role = g[0].sets[chosen, 0]
    preferred = g[0].sets[chosen, 1]
    if preferred >= 0:
        random(g, i, 1)
    g[0].size[i] = 0
    g[0].pool_size[i] = g[0].sets[chosen, 3]
    for k in range(g[0].sets[chosen, 3]):
        g[0].pool[k, i] = g[0].set_moves[chosen, k]
    guts = bool(False)
    for k in range(g[0].sets[chosen, 2]):
        guts = guts or g[0].set_abilities[chosen, k] == A.guts
    moveset(g, i, mon, role, preferred, guts, team)
    ability = choose_ability(g, i, mon, chosen, team)
    c = count(g, i, mon)
    item = priority_item(g, i, mon, ability, role, c)
    if item == 0:
        item = other_item(g, i, mon, ability, role, slot == 0, c)
    if item == I.leftovers and has_type(g, mon, T.poison):
        item = I.blacksludge
    level = g[0].mon[mon, N.level]
    size = g[0].size[i] + 0

    hidden = int(-1)
    for k in range(size):
        if g[0].move[g[0].moves[k, i], F.hidden] != 0:
            hidden = g[0].move[g[0].moves[k, i], F.type]
    hp_ev = int(85)
    if item == I.sitrusberry and (knows(g, i, R.substitute) or knows(g, i, R.bellydrum)):
        part = wp.where(knows(g, i, R.substitute), 4, 2)
        hp_iv = int(31)
        if hidden >= 0:
            hp_iv = g[0].hidden_ivs[hidden, 0]
        while hp_ev > 1:
            if hit_points(g[0].mon[mon, N.hp], hp_iv, hp_ev, level) % part == 0:
                break
            hp_ev -= 4
    write_set(g, b, i, s, slot, mon, species, ability, item, hidden, hp_ev, c)


@wp.func(inline=False)
def write_set(g: Gen, b: Batch, i: int, s: int, slot: int, mon: int, species: int, ability: int, item: int, hidden: int, hp_ev: int, c: Count):
    """The end of ``randomSet``: the spreads, the order of the moves and the rest. ``hidden`` is the type of a Hidden Power, or -1."""
    size = g[0].size[i] + 0
    level = g[0].mon[mon, N.level]
    kind_bits = int(0)
    power_bits = int(0)
    old = b[0].gen < 3
    for stat in range(6):  # HP, then STATS
        iv = wp.where(old, 30, 31)
        ev = wp.where(old, 255, 85)
        if hidden >= 0:
            iv = g[0].hidden_ivs[hidden, stat]
        weakest = (stat == 1 and c.physical == 0 and not knows(g, i, R.transform)) or (
            stat == 5 and (knows(g, i, R.gyroball) or knows(g, i, R.metalburst) or knows(g, i, R.trickroom)))
        if weakest and not old:
            ev = 0
            iv = wp.where(hidden >= 0, wp.where(iv == 0, 31, iv) - 28, 0)
        place = wp.where(stat == 5, 3, wp.where(stat >= 3, stat + 1, stat))  # Hidden Power reads Speed before the special stats
        kind_bits += (iv & 1) << place
        power_bits += ((iv >> 1) & 1) << place
        if stat == 0:
            b[0].hp_spread[s, slot, i] = iv + hp_ev // 4
        else:
            b[0].spread[s, slot, stat - 1, i] = iv + ev // 4
    b[0].hidden_type[s, slot, i] = g[0].types[1 + kind_bits * 15 // 63]
    b[0].hidden_power[s, slot, i] = power_bits * 40 // 63 + 30
    if old:
        attack = b[0].spread[s, slot, 0, i] - 255 // 4
        defense = b[0].spread[s, slot, 1, i] - 255 // 4
        b[0].hidden_type[s, slot, i] = g[0].types[1 + old_hidden_type(attack, defense)]
        b[0].hidden_power[s, slot, i] = old_hidden_power(attack, defense, 30, 30)

    for k in range(size - 1):
        other = k + random(g, i, size - k)
        move = g[0].moves[k, i] + 0
        g[0].moves[k, i] = g[0].moves[other, i] + 0
        g[0].moves[other, i] = move
    b[0].shiny[s, slot, i] = 0
    if not old:
        b[0].shiny[s, slot, i] = int(random(g, i, 1024) == 0)
    for k in range(MOVES):
        b[0].start_moves[s, slot, k, i] = -1
        if k < size:
            b[0].start_moves[s, slot, k, i] = g[0].move[g[0].moves[k, i], F.row]
        b[0].start_pp[s, slot, k, i] = -1
    b[0].start_hp[s, slot, i] = -1
    b[0].start_status[s, slot, i] = 0
    b[0].start_species[s, slot, i] = species
    b[0].start_item[s, slot, i] = item
    b[0].start_ability[s, slot, i] = ability
    b[0].level[s, slot, i] = level
    b[0].start_gender[s, slot, i] = g[0].mon[mon, N.gender]
    b[0].happiness[s, slot, i] = 255
    b[0].raised[s, slot, i] = 0
    b[0].lowered[s, slot, i] = 0


@wp.func
def clash(first: int, second: int) -> bool:
    """``getPokemonCompatibility``, one way round"""
    if first == P.parasect or first == P.toxicroak:
        return second == P.groudon
    if first == P.shedinja:
        return second == P.tyranitar or second == P.hippowdon or second == P.abomasnow
    return False


@wp.func(inline=False)
def crowded(g: Gen, b: Batch, i: int, s: int, mon: int, chosen: Slots, size: int, level_100: int) -> bool:
    """Whether the team has too many of its types, weaknesses or Pokemon of level 100 already"""
    skip = bool(False)
    for kind in range(g[0].types.shape[0]):
        alike = int(0)
        weak = int(0)
        doubly = int(0)
        for k in range(size):
            other = chosen[k]
            alike += int(has_type(g, other, kind))
            weak += int(g[0].weak[other, kind] > 0)
            doubly += int(g[0].weak[other, kind] > 1)
            if kind == T.fire and g[0].weak[other, kind] == 0 and b[0].start_ability[s, k, i] == A.dryskin:
                weak += 1
        if has_type(g, mon, kind) and alike >= 2:
            skip = True
        if g[0].weak[mon, kind] > 0 and weak >= 3:
            skip = True
        if g[0].weak[mon, kind] > 1 and doubly >= 1:
            skip = True
        if kind == T.fire and g[0].weak[mon, kind] == 0 and g[0].mon[mon, N.dry_skin] != 0 and weak >= 3:
            skip = True
    return skip or (g[0].mon[mon, N.level] == 100 and level_100 >= 1)


@wp.func(inline=False)
def random_team(g: Gen, b: Batch, i: int, s: int):
    """``randomTeam``"""
    random(g, i, g[0].types.shape[0])  # the type of a Monotype team
    left = int(g[0].start.shape[0])
    for k in range(left):
        g[0].bag[k, i] = wp.int16(g[0].start[k])
    team = Team()
    level_100 = int(0)
    size = int(0)
    chosen = Slots()
    g[0].failed[i] = 0
    while left > 0 and size < TEAM and g[0].failed[i] == 0:
        drawn = random(g, i, left)
        base = int(g[0].bag[drawn, i])
        left -= 1
        g[0].bag[drawn, i] = wp.int16(int(g[0].bag[left, i]))
        mon = g[0].formes[g[0].bases[base, 0] + random(g, i, g[0].bases[base, 1])]
        skip = bool(False)
        for k in range(size):
            other = chosen[k]
            if g[0].mon[other, N.base] == base or clash(g[0].named[mon], g[0].named[other]) or clash(g[0].named[other], g[0].named[mon]):
                skip = True
        if skip or crowded(g, b, i, s, mon, chosen, size, level_100):
            continue
        random_set(g, b, i, s, size, mon, team)
        chosen[size] = mon
        size += 1
        level_100 += int(g[0].mon[mon, N.level] == 100)
        ability = b[0].start_ability[s, size - 1, i]
        team.rain = wp.max(team.rain, int(ability == A.drizzle or knows(g, i, R.raindance)))
        team.sun = wp.max(team.sun, int(ability == A.drought or knows(g, i, R.sunnyday)))
        team.status_cure = wp.max(team.status_cure, int(knows(g, i, R.aromatherapy) or knows(g, i, R.healbell)))
        team.spikes += int(knows(g, i, R.spikes))
        team.toxic_spikes = wp.max(team.toxic_spikes, int(knows(g, i, R.toxicspikes)))
        team.rapid_spin = wp.max(team.rapid_spin, int(knows(g, i, R.rapidspin)))
        team.screens = wp.max(team.screens, int(knows(g, i, R.reflect) and knows(g, i, R.lightscreen)))
    if size < TEAM:
        g[0].failed[i] = 1
    b[0].size[s, i] = size


@wp.kernel
def generate(g: Gen, b: Batch, side: int, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        random_team(g, b, i, side)


def build(engine, seeds: np.ndarray, recovery: str = RECOVERY, setup: str = SETUP, pairs=MOVE_PAIRS, incompatible=INCOMPATIBLE) -> Generator:
    """The data of the Gen 4 generator, or of an older one with its own lists"""
    t, lanes, device = engine.tables, engine.lanes, engine.device
    g, data = Generator(), t.random
    g.spared = 1 << STALLER
    moves = [*NAMED, *(name for name in data["moves"] if name not in NAMED)]
    at, mons = {name: k for k, name in enumerate(moves)}, data["mons"]
    number = lambda values, dtype=int: wp.array(np.array(values), dtype=dtype, device=device)  # noqa: E731
    zeros = lambda *shape, dtype=int: wp.zeros((*shape, lanes), dtype=dtype, device=device)  # noqa: E731

    def facts(name: str) -> list[int]:
        if name not in data["moves"]:
            return [0] * len(FACTS)
        move = data["moves"][name]
        hidden = name.startswith("hiddenpower")
        row = dict(row=MOVE_IDS["hiddenpower" if hidden else name], hidden=hidden,
                   type=TYPES.index(move["type"]) if move["type"] in TYPES else -1,
                   category=CATEGORIES[move["category"]], power=move["power"], priority=move["priority"], no_stab=name in data["noStab"],
                   damaging=move["damaging"], in_recovery=name in recovery.split(), in_setup=name in setup.split()) | move["counts"]
        return [int(row.get(column, 0)) for column in FACTS]
    g.move = number([facts(name) for name in moves])
    bases = list(dict.fromkeys(t.species[name]["baseSpecies"] for name in mons))
    members = [[k for k, name in enumerate(mons) if t.species[name]["baseSpecies"] == base] for base in bases]
    g.formes = number([k for ks in members for k in ks])
    g.bases = number([[sum(map(len, members[:k])), len(ks)] for k, ks in enumerate(members)])
    g.start = number([k for k, ks in enumerate(members) for _ in range(min(-(-len(ks) // 3), 3))])
    rows, sets = [], []
    for name, mon in mons.items():
        species = t.species[name]
        kinds, stats = [TYPES.index(kind) for kind in species["types"]] + [-1], species["baseStats"]
        rows.append([t.species_id[name], bases.index(species["baseSpecies"]), mon["level"], len(sets), len(mon["sets"]),
                     ITEM_IDS.get(mon["item"], 0),
                     t.species_id[mon["cosmetic"][0]] if mon["cosmetic"] else 0, len(mon["cosmetic"]), *kinds[:2], stats["hp"],
                     *(stats[stat] for stat in STATS), GENDERS[species["gender"]] if species["gender"] else -1, species.get("maxHP") == 1,
                     name in data["priorityPokemon"], "dryskin" in species["abilities"]])
        sets += mon["sets"]
    padded = lambda values, size: [*values, *[0] * (size - len(values))]  # noqa: E731
    g.mon, g.named = number(rows), number([MONS.index(name) + 1 if name in MONS else 0 for name in mons])
    g.types = number([t.type_id[name] for name in TYPES])
    g.weak = number([[sum(t.effect[t.type_id[attack], t.type_id[kind]] for kind in t.species[name]["types"]) for attack in TYPES]
                     for name in mons])
    preferred = [[*(TYPES.index(kind) for kind in x.get("preferredTypes", ())), -1, -1] for x in sets]
    g.sets = number([[ROLES.index(x["role"]), kinds[0], len(x["abilities"]), len(x["movepool"]), kinds[1]] for x, kinds in zip(sets, preferred)])
    assert all(len(kinds) <= (4 if t.gen < 4 else 3) for kinds in preferred)
    g.set_moves = number([padded([at[move] for move in x["movepool"]], POOL) for x in sets])
    g.set_abilities = number([padded([ABILITY_IDS[ability] for ability in x["abilities"]], ABILITIES) for x in sets])
    g.pairs = number([[at[name] if name in at else -2 for name in pair.split()] for pair in pairs])
    lists = [[at[name] for name in (data["statusMoves"] if side == "status" else side.split()) if name in data["moves"]]
             for rule in incompatible for side in rule]
    g.rules = number([padded([len(x), *x], 1 + max(map(len, lists))) for x in lists])
    g.listed = number([[int(k in x) for k in range(len(moves))] for x in lists])
    g.hidden_ivs = number([[data["hiddenIvs"].get(name, {}).get(stat, 31) for stat in ("hp", *STATS)] for name in TYPES])
    g.seed = wp.array(np.asarray(seeds, np.uint32), dtype=Seed, device=device)
    g.bag, g.pool, g.pick = zeros(len(g.start), dtype=wp.int16), zeros(POOL), zeros(POOL)
    g.moves, g.pool_size, g.size, g.failed = zeros(MOVES), zeros(), zeros(), zeros()
    return g


# Showdown's validator


@wp.struct
class Known:
    """What a team may hold. A species also has to be one that poke-env can show."""
    species: wp.array(dtype=bool)
    items: wp.array(dtype=bool)
    abilities: wp.array(dtype=bool)
    moves: wp.array(dtype=bool)
    hidden_types: wp.array(dtype=bool)
    types: int  # 0 without Tera types


def known_by(tables, device) -> Known:
    known = Known()

    def flags(names, ids: dict, size: int, extra=()) -> wp.array:
        out = np.zeros(size, dtype=bool)
        out[[*(ids[name] for name in names), *extra]] = True
        return wp.array(out, dtype=bool, device=device)
    species = [name for name, mon in tables.species.items() if _poke_env_can_represent(mon["name"], tables.gen)]
    known.species = flags(species, tables.species_id, max(tables.species_id.values()) + 1)
    known.items = flags(tables.items, ITEM_IDS, max(ITEM_IDS.values()) + 1, [0])
    known.abilities = flags(tables.abilities, ABILITY_IDS, max(ABILITY_IDS.values()) + 1, [0, ABILITY_IDS["noability"]])
    known.moves = flags(tables.move_names, MOVE_IDS, len(MOVE_IDS))
    known.hidden_types = flags([name for name in HIDDEN_TYPES if name in tables.type_id], tables.type_id, len(tables.type_id))
    known.types = len(tables.type_id) if tables.gen == 9 else 0
    return known


@wp.func
def has(known: wp.array(dtype=bool), k: int) -> bool:
    if k < 0 or k >= known.shape[0]:
        return False
    return known[k]


@wp.func(inline=False)
def valid(b: Batch, known: Known, i: int, s: int) -> bool:
    """``validateTeam`` of a Custom Game: the team has Pokemon, and all they are and hold exists. What can be obtained does not matter there."""
    TEAM; MOVES; GMAX  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    hidden_power = int(M.hiddenpower)
    size = b[0].size[s, i]
    if size < 1 or size > TEAM:
        return False
    for slot in range(size):
        if not (has(known.species, b[0].start_species[s, slot, i]) and has(known.items, b[0].start_item[s, slot, i])
                and has(known.abilities, b[0].start_ability[s, slot, i])):
            return False
        if b[0].level[s, slot, i] < 1 or b[0].level[s, slot, i] > 9999:
            return False
        tera = b[0].tera_type[s, slot, i]
        if known.types > 0 and (tera < 0 or tera >= known.types):
            return False
        if b[0].gigantamax[s, slot, i] != 0 and b[0].species_table[b[0].start_species[s, slot, i], GMAX] == 0:
            return False
        moves = int(0)
        for k in range(MOVES):
            move = b[0].start_moves[s, slot, k, i] + 0
            if move != -1:
                moves += 1
                if not has(known.moves, move):
                    return False
                if move == hidden_power and not has(known.hidden_types, b[0].hidden_type[s, slot, i]):
                    return False
        if moves == 0:
            return False
    return True


@wp.kernel
def _refuse(b: Batch, known: Known, failed: wp.array(dtype=int), s: int, drawn: wp.array(dtype=bool), refused: wp.array(dtype=bool)):
    i = wp.tid()
    bad = bool(False)
    if drawn[i]:
        bad = failed[i] != 0 or not valid(b, known, i, s)
    refused[i] = bad


class RandomTeams:
    """Fills one side of an engine's battles with teams of its generation's random battles. ``seeds`` are four 16-bit numbers per lane. As in the
    Showdown backend, a team that Showdown's validator would refuse is drawn again."""

    def __init__(self, engine, seeds: np.ndarray):
        module = import_module(".random_teams" + ("" if engine.tables.gen == 4 else f"_{engine.tables.gen}"), __package__)
        self.engine, self.generator, self._generate = engine, module.build(engine, seeds), module.generate
        self._gen = wp.array([self.generator], dtype=module.Generator, device=engine.device)
        self.known, self.refused = known_by(engine.tables, engine.device), wp.zeros(engine.lanes, dtype=bool, device=engine.device)

    def fill(self, side: int = 1, mask: wp.array | None = None):
        mask = wp.ones(self.engine.lanes, dtype=bool, device=self.engine.device) if mask is None else mask
        for _ in range(ATTEMPTS):
            wp.launch(self._generate, dim=self.engine.lanes, inputs=[self._gen, self.engine._batch, side, mask], device=self.engine.device)
            wp.launch(_refuse, dim=self.engine.lanes, device=self.engine.device,
                      inputs=[self.engine._batch, self.known, self.generator.failed, side, mask, self.refused])
            if not self.refused.numpy().any():
                return
            mask = self.refused
        raise ValueError(f"Could not generate a valid random team in {ATTEMPTS} attempts")
