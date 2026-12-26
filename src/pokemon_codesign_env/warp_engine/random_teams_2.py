"""Showdown's generator of random teams for Gen 2 (data/random-battles/gen2/teams.ts) as a kernel. It shares most of its parts with that of Gen 4."""

import warp as wp

from . import random_teams as gen4
from .random_teams import (ATTACKING, BOOSTING, BULKY_ATTACKER, BULKY_SETUP, BULKY_SUPPORT, COVERAGE, FAST_ATTACKER, GENDERS, HEALING, MOVES,
                           OWN_TYPE, SETUP_SWEEPER, STAB, STATS, TEAM, THIEF_USER, TYPES, A, Batch, Count, F, Gen, Generator, I, N, P, R, Slots, T,
                           Team, add, count, count_type, crowded, cull, enforce, find, gather, hit_points, knows, random, write_set)

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

# The lists of the original
RECOVERY = "milkdrink moonlight morningsun painsplit recover softboiled synthesis"
PHYSICAL_SETUP = "bellydrum curse meditate swordsdance"
SLOW_SETUP = "bellydrum curse growth meditate raindance sunnyday swordsdance"  # without Agility, which is the second choice
MOVE_PAIRS = ("sleeptalk rest", "meanlook perishsong")
INCOMPATIBLE = ((PHYSICAL_SETUP, PHYSICAL_SETUP), ("agility " + SLOW_SETUP, "haze"), ("bodyslam", "thunderwave"), ("stunspore thunderwave", "toxic"),
                ("surf", "hydropump"), ("bodyslam return", "bodyslam doubleedge"), ("fireblast", "flamethrower"), ("thunder", "thunderbolt"),
                ("rest sleeptalk", "roar"))  # the last pair counts for every role that is not bulky
# Attack and Defense for each type of Hidden Power
HIDDEN_IVS = dict(dragon=(30, 28), ice=(30, 26), psychic=(30, 24), electric=(28, 30), grass=(28, 28), water=(28, 26), fire=(28, 24),
                  steel=(26, 30), ghost=(26, 28), bug=(26, 26), rock=(26, 24), ground=(24, 30), poison=(24, 28), flying=(24, 26), fighting=(24, 24))
MALE = GENDERS["M"]


@wp.func(inline=False)
def needs_type(g: Gen, i: int, mon: int, kind: int) -> bool:
    """``moveEnforcementCheckers``"""
    if count_type(g, i, mon, kind) != 0:
        return False
    name = g[0].named[mon]
    if kind == T.flying:
        return name == P.gligar or name == P.murkrow or name == P.xatu
    if kind == T.psychic:
        return name != P.starmie
    if kind == T.rock:
        return name != P.magcargo
    return kind == T.electric or kind == T.fire or kind == T.ground or kind == T.ice or kind == T.normal or kind == T.poison or kind == T.water


@wp.func(inline=False)
def add_known(g: Gen, i: int, move: int, team: Team, role: int):
    """Add a move if the pool has it"""
    if find(g, i, move) >= 0:
        add(g, i, move, team, role)


@wp.func(inline=False)
def moveset(g: Gen, i: int, mon: int, chosen: int, team: Team):
    """``randomMoveset``"""
    role = g[0].sets[chosen, 0]
    cull(g, i, team, role)
    if g[0].pool_size[i] <= MOVES:
        while g[0].pool_size[i] > 0 and g[0].failed[i] == 0:
            drawn = random(g, i, g[0].pool_size[i])
            add(g, i, g[0].pool[drawn, i] + 0, team, role)
        return
    add_known(g, i, R.destinybond, team, role)
    add_known(g, i, R.explosion, team, role)
    add_known(g, i, R.present, team, role)
    add_known(g, i, R.spikes, team, role)
    add_known(g, i, R.spore, team, role)
    if g[0].named[mon] == P.smeargle:
        add_known(g, i, R.batonpass, team, role)
    for place in range(2):
        preferred = g[0].sets[chosen, 1 + 3 * place]
        if preferred >= 0:
            if count_type(g, i, mon, preferred) == 0:
                enforce(g, i, mon, STAB, preferred, team, role)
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
    c = count(g, i, mon)
    if c.stab == 0:
        enforce(g, i, mon, OWN_TYPE, 0, team, role)
    if role == BULKY_SUPPORT or role == BULKY_ATTACKER or role == BULKY_SETUP:
        enforce(g, i, mon, HEALING, 0, team, role)
        add_known(g, i, R.rest, team, role)
        add_known(g, i, R.sleeptalk, team, role)
    if role == SETUP_SWEEPER or role == BULKY_SETUP:
        if gather(g, i, mon, BOOSTING, 0) > 0:
            enforce(g, i, mon, BOOSTING, 0, team, role)
        else:
            add_known(g, i, R.agility, team, role)
    if role == THIEF_USER:
        add_known(g, i, R.thief, team, role)
    c = count(g, i, mon)
    if c.damaging == 0 and not knows(g, i, R.present):
        enforce(g, i, mon, ATTACKING, 0, team, role)
    if role == FAST_ATTACKER or role == SETUP_SWEEPER or role == BULKY_ATTACKER:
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
def choose_item(g: Gen, i: int, mon: int, role: int, c: Count) -> int:
    """``getItem``"""
    name = g[0].named[mon]
    if name == P.ditto:
        return I.metalpowder
    if name == P.marowak:
        return I.thickclub
    if name == P.pikachu:
        return I.lightball
    if knows(g, i, R.thief):
        return 0
    if knows(g, i, R.flail):
        return I.pinkbow
    if knows(g, i, R.reversal):
        return I.blackbelt
    if knows(g, i, R.rest) and not knows(g, i, R.sleeptalk) and role != BULKY_SUPPORT and role != BULKY_ATTACKER and role != BULKY_SETUP:
        return I.mintberry
    if knows(g, i, R.bellydrum) and c.recovery == 0:
        if random(g, i, 2) < 1:
            return I.miracleberry
    return I.leftovers


@wp.func(inline=False)
def health_ev(g: Gen, i: int, mon: int, item: int, hp_iv: int) -> int:
    """The HP effort: enough for four Substitutes, or for exactly half the HP after Belly Drum"""
    ev = int(255)
    while ev > 1:
        points = hit_points(g[0].mon[mon, N.hp], hp_iv, ev, g[0].mon[mon, N.level])
        if knows(g, i, R.substitute) and item != I.leftovers:
            if points % 4 > 0:
                break
        elif knows(g, i, R.bellydrum) and item != I.leftovers:
            if points % 2 == 0:
                break
        else:
            break
        ev -= 4
    return ev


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
    g[0].size[i] = 0
    g[0].pool_size[i] = g[0].sets[chosen, 3]
    for k in range(g[0].sets[chosen, 3]):
        g[0].pool[k, i] = g[0].set_moves[chosen, k]
    moveset(g, i, mon, chosen, team)
    c = count(g, i, mon)
    item = choose_item(g, i, mon, role, c)
    hidden = int(-1)
    hp_iv = int(30)
    for k in range(g[0].size[i]):
        if g[0].move[g[0].moves[k, i], F.hidden] != 0:
            hidden = g[0].move[g[0].moves[k, i], F.type]
            hp_iv = g[0].hidden_ivs[hidden, 0]
    write_set(g, b, i, s, slot, mon, species, A.noability, item, hidden, health_ev(g, i, mon, item, hp_iv), c)
    if b[0].start_gender[s, slot, i] < 0:
        b[0].start_gender[s, slot, i] = MALE


@wp.func
def lays_spikes(name: int) -> bool:
    return name == P.cloyster or name == P.delibird or name == P.qwilfish or name == P.forretress or name == P.smeargle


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
            if g[0].mon[chosen[k], N.base] == base or (lays_spikes(g[0].named[mon]) and lays_spikes(g[0].named[chosen[k]])):
                skip = True
        if skip or crowded(g, b, i, s, mon, chosen, size, level_100):
            continue
        random_set(g, b, i, s, size, mon, team)
        chosen[size] = mon
        size += 1
        level_100 += int(g[0].mon[mon, N.level] == 100)
        team.status_cure = wp.max(team.status_cure, int(knows(g, i, R.healbell)))
        team.one_spikes = wp.max(team.one_spikes, int(knows(g, i, R.spikes)))
        team.rapid_spin = wp.max(team.rapid_spin, int(knows(g, i, R.rapidspin)))
    if size < TEAM:
        g[0].failed[i] = 1
    b[0].size[s, i] = size


@wp.kernel
def generate(g: Gen, b: Batch, side: int, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        random_team(g, b, i, side)


def build(engine, seeds) -> Generator:
    g = gen4.build(engine, seeds, RECOVERY, SLOW_SETUP, MOVE_PAIRS, INCOMPATIBLE)
    g.spared = 1 << BULKY_SUPPORT | 1 << BULKY_ATTACKER | 1 << BULKY_SETUP
    rows = []
    for name in TYPES:
        attack, defense = HIDDEN_IVS.get(name.lower(), (30, 30))
        ivs = dict(atk=attack, spa=30, spd=30, spe=30) | {"def": defense}
        rows.append([(14 if attack in (28, 24) else 30) - 8 * (defense in (28, 24)), *(ivs[stat] for stat in STATS)])
    g.hidden_ivs = wp.array(rows, dtype=int, device=engine.device)
    return g
