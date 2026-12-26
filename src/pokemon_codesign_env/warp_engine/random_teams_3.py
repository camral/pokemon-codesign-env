"""Showdown's generator of random teams for Gen 3 (data/random-battles/gen3/teams.ts) as a kernel. It shares most of its parts with that of Gen 4."""

import warp as wp

from . import random_teams as gen4
from .random_teams import (ATTACKING, BERRY_SWEEPER, BOOSTING, BULKY_ATTACKER, BULKY_SETUP, BULKY_SUPPORT, COVERAGE, FAST_ATTACKER, HEALING,
                           MOVES, OWN_TYPE, SETUP_SWEEPER, STAB, STALLER, TEAM, WALLBREAKER, A, Batch, Count, F, Gen, Generator, I, N, P, R,
                           Slots, T, Team, add, count, count_type, crowded, cull, enforce, find, gather, hit_points, knows, random,
                           write_set)

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

# The lists of the original
RECOVERY = "milkdrink moonlight morningsun recover slackoff softboiled synthesis"
SETUP = "acidarmor agility bellydrum bulkup calmmind curse dragondance growth howl irondefense meditate raindance sunnyday swordsdance tailglow"
STATUS_INFLICTING = "stunspore thunderwave toxic willowisp yawn"
MOVE_PAIRS = ("sleeptalk rest", "protect wish", "leechseed substitute", "focuspunch substitute", "batonpass spiderweb")
INCOMPATIBLE = (("status", "trick"), (SETUP, "knockoff rapidspin toxic"), ("rest", "protect substitute"),
                ("selfdestruct explosion", "destinybond painsplit rest"), ("surf", "hydropump"), ("bodyslam return", "bodyslam doubleedge"),
                ("fireblast", "flamethrower"), ("bulkup", "overheat"), ("endure", "substitute"),
                (STATUS_INFLICTING, STATUS_INFLICTING))  # the last pair counts for every role but Staller


@wp.func(inline=False)
def needs_type(g: Gen, i: int, mon: int, kind: int) -> bool:
    """``moveEnforcementCheckers``"""
    if kind == T.grass or kind == T.dragon or count_type(g, i, mon, kind) != 0:
        return False
    name = g[0].named[mon]
    if kind == T.bug:
        return name == P.armaldo or name == P.heracross or name == P.parasect
    if kind == T.flying:
        return name != P.crobat
    if kind == T.psychic:
        return g[0].mon[mon, N.spa] >= 100
    if kind == T.steel:
        return name != P.forretress
    return True


@wp.func(inline=False)
def add_one_of(g: Gen, i: int, first: int, second: int, team: Team, role: int):
    """Add one of two moves, drawn if the pool has both"""
    one = find(g, i, first)
    two = find(g, i, second)
    if one >= 0 and two >= 0:
        drawn = random(g, i, 2)
        add(g, i, wp.where((drawn == 0) == (one < two), first, second), team, role)
    elif one >= 0 or two >= 0:
        random(g, i, 1)
        add(g, i, wp.where(one >= 0, first, second), team, role)


@wp.func(inline=False)
def moveset(g: Gen, i: int, mon: int, chosen: int, team: Team):
    """``randomMoveset``"""
    role = g[0].sets[chosen, 0]
    cull(g, i, team, role)
    if g[0].pool_size[i] <= MOVES or g[0].named[mon] == P.unown:
        while g[0].pool_size[i] > 0 and g[0].failed[i] == 0:
            drawn = random(g, i, g[0].pool_size[i])
            add(g, i, g[0].pool[drawn, i] + 0, team, role)
        return
    if find(g, i, R.seismictoss) >= 0:
        add(g, i, R.seismictoss, team, role)
    if find(g, i, R.spikes) >= 0:
        add(g, i, R.spikes, team, role)
    if find(g, i, R.spore) >= 0:
        add(g, i, R.spore, team, role)
    if role != SETUP_SWEEPER and role != BULKY_SETUP and find(g, i, R.batonpass) >= 0 and find(g, i, R.substitute) >= 0:
        add(g, i, R.substitute, team, role)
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
    if role == BULKY_SUPPORT or role == BULKY_ATTACKER or role == BULKY_SETUP or role == STALLER:
        enforce(g, i, mon, HEALING, 0, team, role)
    if role == STALLER:
        if find(g, i, R.protect) >= 0:
            add(g, i, R.protect, team, role)
        if find(g, i, R.toxic) >= 0:
            add(g, i, R.toxic, team, role)
        if find(g, i, R.wish) >= 0:
            add(g, i, R.wish, team, role)
    if role == SETUP_SWEEPER or role == BULKY_SETUP or role == BERRY_SWEEPER:
        enforce(g, i, mon, BOOSTING, 0, team, role)
    if role == BERRY_SWEEPER:
        if find(g, i, R.flail) >= 0:
            add(g, i, R.flail, team, role)
        if find(g, i, R.reversal) >= 0:
            add(g, i, R.reversal, team, role)
        add_one_of(g, i, R.endure, R.substitute, team, role)
    c = count(g, i, mon)
    if c.damaging == 0:
        enforce(g, i, mon, ATTACKING, 0, team, role)
    if role == FAST_ATTACKER or role == SETUP_SWEEPER or role == BULKY_ATTACKER or role == WALLBREAKER or role == BERRY_SWEEPER:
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
def choose_ability(g: Gen, i: int, mon: int, chosen: int, team: Team, c: Count) -> int:
    """``getAbility``. No Pokemon has more than two."""
    first = g[0].set_abilities[chosen, 0]
    second = g[0].set_abilities[chosen, 1]
    if g[0].sets[chosen, 2] <= 1:
        return first
    if g[0].named[mon] == P.yanma:
        return wp.where(knows(g, i, R.hypnosis) or knows(g, i, R.toxic), A.compoundeyes, A.speedboost)
    allowed = int(0)
    weather = int(0)
    for k in range(2):
        ability = g[0].set_abilities[chosen, k]
        bad = (ability == A.chlorophyll and team.sun == 0) or (ability == A.swiftswim and team.rain == 0) or (ability == A.rockhead and c.recoil == 0)
        allowed += int(not bad) << k
        weather += int(ability == A.chlorophyll or ability == A.swiftswim) << k
    if allowed == 0:
        allowed = weather
    if allowed == 0:
        allowed = 3
    if allowed == 3:
        return wp.where(random(g, i, 2) == 0, first, second)
    random(g, i, 1)
    return wp.where(allowed == 1, first, second)


@wp.func(inline=False)
def choose_item(g: Gen, i: int, mon: int, ability: int, role: int, c: Count) -> int:
    """``getItem``"""
    name = g[0].named[mon]
    speed = g[0].mon[mon, N.spe]
    doll = knows(g, i, R.substitute)
    if name == P.latias or name == P.latios:
        return I.souldew
    if name == P.linoone and role == SETUP_SWEEPER:
        return I.silkscarf
    if name == P.marowak:
        return I.thickclub
    if name == P.pikachu:
        return I.lightball
    if name == P.unown:
        return wp.where(c.physical != 0, I.choiceband, I.twistedspoon)
    if name == P.deoxys or name == P.deoxysattack:
        return I.whiteherb
    if knows(g, i, R.trick) or c.physical >= 4:
        return I.choiceband
    if c.physical >= 3 and (knows(g, i, R.batonpass) or (role == WALLBREAKER and c.special != 0)):
        return I.choiceband
    if name == P.shedinja:
        return I.lumberry
    if knows(g, i, R.dragondance) and ability != A.naturalcure and not knows(g, i, R.healbell) and not doll:
        return I.lumberry
    if knows(g, i, R.bellydrum):
        return wp.where(doll, I.salacberry, I.lumberry)
    if knows(g, i, R.raindance) and c.special >= 3:
        return I.petayaberry
    if role == BERRY_SWEEPER:
        if knows(g, i, R.endure):
            return I.salacberry
        if knows(g, i, R.flail) or knows(g, i, R.reversal):
            return wp.where(speed >= 90, I.liechiberry, I.salacberry)
        if doll and c.physical >= 3:
            return I.liechiberry
        if doll and c.special >= 3:
            return I.petayaberry
    if name == P.farfetchd:
        return I.stick
    salac = speed >= 60 and speed <= 100 and c.priority == 0
    if knows(g, i, R.bulkup) and doll and c.status == 2 and salac:
        return I.salacberry
    if knows(g, i, R.swordsdance) and doll and c.status == 2:
        if salac:
            return I.salacberry
        if speed > 100 and c.physical >= 2:
            return I.liechiberry
    if knows(g, i, R.swordsdance) and c.status == 1:
        if salac:
            return I.salacberry
        if speed > 100:
            if c.physical >= 3:
                if random(g, i, 2) < 1:
                    return I.liechiberry
            return I.lumberry
    return I.leftovers


@wp.func(inline=False)
def health_ev(g: Gen, i: int, mon: int, item: int, hp_iv: int) -> int:
    """The HP effort: enough for four Substitutes, for a Berry after three, or for two Belly Drums"""
    base = g[0].mon[mon, N.hp]
    level = g[0].mon[mon, N.level]
    flails = knows(g, i, R.flail) or knows(g, i, R.reversal)
    doll = knows(g, i, R.substitute)
    berry = doll and not flails and (item == I.salacberry or item == I.petayaberry or item == I.liechiberry)
    ev = int(85)
    while ev > 1:
        points = hit_points(base, hp_iv, ev, level)
        if doll and flails:
            if points % 4 > 0:
                break
        elif berry:
            if points % 4 == 0:
                break
        elif knows(g, i, R.bellydrum):
            if points % 2 > 0:
                break
        else:
            break
        ev -= 4
    if doll and flails:
        if hit_points(base, hp_iv, ev, level) % 4 == 0:
            ev -= 4
    elif berry:
        while hit_points(base, hp_iv, ev, level) % 4 > 0:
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
    ability = choose_ability(g, i, mon, chosen, team, c)
    item = choose_item(g, i, mon, ability, role, c)
    hidden = int(-1)
    hp_iv = int(31)
    for k in range(g[0].size[i]):
        if g[0].move[g[0].moves[k, i], F.hidden] != 0:
            hidden = g[0].move[g[0].moves[k, i], F.type]
            hp_iv = g[0].hidden_ivs[hidden, 0]
    write_set(g, b, i, s, slot, mon, species, ability, item, hidden, health_ev(g, i, mon, item, hp_iv), c)


@wp.func
def clash(first: int, second: int) -> bool:
    """``getPokemonCompatibility``, one way round"""
    if second != P.tyranitar:
        return False
    return (first == P.shedinja or first == P.dodrio or first == P.farfetchd or first == P.raticate or first == P.primeape or first == P.hitmonlee
            or first == P.furret or first == P.yanma or first == P.heracross or first == P.blaziken or first == P.medicham)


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
        team.spikes = wp.max(team.spikes, int(knows(g, i, R.spikes)))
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
    return gen4.build(engine, seeds, RECOVERY, SETUP, MOVE_PAIRS, INCOMPATIBLE)
