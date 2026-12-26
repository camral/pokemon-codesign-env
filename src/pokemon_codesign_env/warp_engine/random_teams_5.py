"""Showdown's generator of random teams for Gen 5 singles (data/random-battles/gen5/teams.ts) as a kernel. See ``random_teams_common``."""

import warp as wp

from .random_teams_common import (BEST_BOOSTING, BOOSTING, BULKY_ATTACKER, BULKY_SETUP, BULKY_SUPPORT, FAST_ATTACKER, FAST_SUPPORT, HAZARD, HEALING,
                                  HIDDEN_FLYING, PRIORITY, SETUP_SWEEPER, STAB, STALLER, WALLBREAKER, Choice, Count, Gen, Generator, N, Slots, Stats,
                                  T, Team, X, add, add_all, add_attacks, add_own_type, add_rest, begin_set, count, count_type, draw_ability,
                                  draw_base, draw_forme, dries, enforce, fill_bag, fits, gather, has_trait, has_type, health_ev, helmet, hidden_power,
                                  knows, offers, on_team, prepare, random, shuffle, take, track, want, write_set)
from .state import TEAM, Batch
from .tables import A, I, M, S

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

# The lists of the original
RECOVERY = "healorder milkdrink moonlight morningsun recover roost slackoff softboiled synthesis"
PHYSICAL_SETUP = "bellydrum bulkup coil curse dragondance honeclaws howl meditate screech swordsdance"
SPEED_SETUP = "agility autotomize flamecharge rockpolish"
SETUP = ("acidarmor agility autotomize bellydrum bulkup calmmind coil curse dragondance flamecharge growth honeclaws howl irondefense meditate "
         "nastyplot quiverdance raindance rockpolish shellsmash shiftgear sunnyday swordsdance tailglow workup")
PIVOTS = "uturn voltswitch"
STATUS_INFLICTING = "stunspore thunderwave toxic willowisp yawn"
PAIRS = ("lightscreen reflect", "sleeptalk rest", "protect wish", "leechseed substitute")
RULES = (
    ("status", "healingwish switcheroo trick"), (SETUP, PIVOTS), (SETUP, "spikes stealthrock toxicspikes"), (SETUP, "healbell pursuit toxic"),
    (PHYSICAL_SETUP, PHYSICAL_SETUP), ("fakeout uturn", "switcheroo trick"), ("substitute", PIVOTS), ("rest", "substitute"),
    ("toxic", "toxicspikes"),
    ("psychic", "psyshock"), ("scald surf", "hydropump"), ("bodyslam return", "bodyslam doubleedge"),
    ("gigadrain leafstorm", "leafstorm petaldance powerwhip"), ("drainpunch focusblast", "closecombat highjumpkick superpower"),
    ("payback", "pursuit"),
    ("wildcharge", "thunderbolt"), ("flamethrower", "overheat"), ("leechseed", "dragontail"),
    ("fierydance lavaplume", "fireblast magmastorm overheat"), ("encore", "roar"), ("moonlight", "rockpolish"), ("memento", "whirlwind"),
    ("switcheroo", "suckerpunch"), ("bodyslam", "healingwish"),
    (STATUS_INFLICTING, STATUS_INFLICTING, lambda s: "prankster" not in s.traits and s.role != "Staller"),
    ("protect", "swordsdance", lambda s: "guts" in s.traits), ("stoneedge superpower", "superpower toxic", lambda s: s.id == "mamoswine"))
CLASHES = (("blissey", "chansey"), ("illumise", "volbeat"), ("parasect jynx toxicroak", "ninetales groudon"),
           ("shedinja", "tyranitar hippowdon abomasnow"))


@wp.func(inline=False)
def needs_type(g: Gen, i: int, x: Choice, kind: int) -> bool:
    """``moveEnforcementCheckers``"""
    name = g[0].mon[x.mon, N.species]
    if kind == T.normal or count_type(g, i, x, kind) != 0:
        return False
    if kind == T.bug:
        return offers(g, i, M.megahorn) or has_trait(g, x, A.tintedlens)
    if kind == T.flying:
        if name == S.aerodactyl or name == S.mandibuzz or name == S.mantine or name == S.murkrow:
            return False
        return not offers(g, i, HIDDEN_FLYING)
    if kind == T.grass:
        return g[0].mon[x.mon, N.atk] >= 100 or offers(g, i, M.leafstorm)
    if kind == T.poison:
        return has_type(g, x.mon, T.grass) or has_type(g, x.mon, T.ground)
    if kind == T.psychic:
        return has_type(g, x.mon, T.fighting) or offers(g, i, M.calmmind)
    if kind == T.rock:
        return g[0].mon[x.mon, N.atk] >= 80
    if kind == T.steel:
        return name == S.aggron or name == S.metagross
    return True


@wp.func(inline=False)
def moveset(g: Gen, i: int, team: Team, x: Choice):
    """``randomMoveset``"""
    if add_all(g, i, team, x):
        return
    if g[0].mon[x.mon, N.required] >= 0:
        add(g, i, g[0].mon[x.mon, N.required], team, x)
    if has_trait(g, x, A.guts):
        want(g, i, M.facade, team, x)
    want(g, i, M.seismictoss, team, x)
    want(g, i, M.spore, team, x)
    if has_trait(g, x, A.prankster):
        want(g, i, M.thunderwave, team, x)
    if x.role == BULKY_SUPPORT and team.rapid_spin == 0:
        want(g, i, M.rapidspin, team, x)
    if x.role == BULKY_ATTACKER or x.role == BULKY_SETUP or g[0].mon[x.mon, N.wants_priority] != 0:
        enforce(g, i, PRIORITY, 0, team, x)
    for slot in range(2):
        kind = g[0].mon[x.mon, N.type_1 + slot]
        if kind < 0:
            break
        left = gather(g, i, x, STAB, kind)
        while left > 0 and g[0].failed[i] == 0:
            if not needs_type(g, i, x, kind):
                break
            move = take(g, i, left)
            left -= 1
            add(g, i, move, team, x)
    add_own_type(g, i, team, x)
    if team.spikes != 0 and offers(g, i, M.toxicspikes):
        want(g, i, M.toxicspikes, team, x)
    else:
        enforce(g, i, HAZARD, 0, team, x)
    if x.role == BULKY_SUPPORT or x.role == BULKY_ATTACKER or x.role == BULKY_SETUP or x.role == STALLER:
        enforce(g, i, HEALING, 0, team, x)
    if x.role == STALLER:
        want(g, i, M.protect, team, x)
        want(g, i, M.toxic, team, x)
    if x.role == SETUP_SWEEPER or x.role == BULKY_SETUP:
        if not enforce(g, i, BEST_BOOSTING, 0, team, x):
            enforce(g, i, BOOSTING, 0, team, x)
    covers = x.role == FAST_ATTACKER or x.role == SETUP_SWEEPER or x.role == BULKY_ATTACKER or x.role == WALLBREAKER
    add_attacks(g, i, covers, False, team, x)
    add_rest(g, i, team, x)


@wp.func(inline=False)
def culled(g: Gen, i: int, x: Choice, ability: int, team: Team, c: Count) -> bool:
    """``shouldCullAbility``"""
    if ability == A.chlorophyll or ability == A.leafguard or ability == A.solarpower:
        return team.sun == 0
    if ability == A.hydration or ability == A.swiftswim:
        return team.rain == 0
    if ability == A.ironfist:
        return c.ironfist == 0
    if ability == A.sheerforce:
        return c.sheerforce == 0
    if ability == A.overgrow:
        return count_type(g, i, x, T.grass) == 0
    if ability == A.rockhead:
        return c.recoil == 0
    if ability == A.sandforce or ability == A.sandrush:
        return team.sand == 0
    return False


@wp.func(inline=False)
def choose_ability(g: Gen, i: int, x: Choice, team: Team, c: Count) -> int:
    """``getAbility``"""
    total = g[0].sets[x.chosen, X.abilities]
    if total <= 1:
        return g[0].set_abilities[x.chosen, 0]
    name = g[0].mon[x.mon, N.species]
    if name == S.marowak and c.recoil != 0:
        return A.rockhead
    if name == S.kingler and c.sheerforce != 0:
        return A.sheerforce
    if name == S.golduck and team.rain != 0:
        return A.swiftswim
    allowed = int(0)
    weather = int(0)
    for k in range(total):
        ability = g[0].set_abilities[x.chosen, k]
        allowed += int(not culled(g, i, x, ability, team, c)) << k
        weather += int(ability == A.chlorophyll or ability == A.hydration or ability == A.leafguard or ability == A.sandforce
                       or ability == A.sandrush or ability == A.solarpower or ability == A.swiftswim) << k
    return draw_ability(g, i, x, allowed, weather)


@wp.func(inline=False)
def priority_item(g: Gen, i: int, x: Choice, ability: int, c: Count) -> int:
    """``getPriorityItem``: -1 if it does not choose, 0 for no item"""
    name = g[0].mon[x.mon, N.species]
    speed = g[0].mon[x.mon, N.spe]
    if g[0].mon[x.mon, N.item] != 0:
        random(g, i, 1)
        return g[0].mon[x.mon, N.item]
    if name == S.farfetchd:
        return I.stick
    if name == S.latias or name == S.latios:
        return I.souldew
    if name == S.marowak:
        return I.thickclub
    if name == S.pikachu:
        return I.lightball
    if name == S.shedinja or name == S.smeargle or (name == S.delibird and knows(g, i, M.counter)):
        return I.focussash
    if name == S.wobbuffet:
        return I.custapberry
    if ability == A.harvest:
        return I.sitrusberry
    if name == S.ditto:
        return I.choicescarf
    if name == S.honchkrow:
        return I.lifeorb
    if name == S.exploud and x.role == BULKY_ATTACKER:
        return I.choiceband
    if ability == A.poisonheal or (knows(g, i, M.facade) and name != S.stoutland):
        return I.toxicorb
    if ability == A.speedboost and name != S.ninjask:
        return I.lifeorb
    if g[0].mon[x.mon, N.nfe] != 0:
        return wp.where(name == S.scyther and x.role == WALLBREAKER, I.choiceband, I.eviolite)
    if knows(g, i, M.healingwish) or knows(g, i, M.memento) or knows(g, i, M.switcheroo) or knows(g, i, M.trick):
        if speed >= 60 and speed <= 108 and x.role != WALLBREAKER and c.priority == 0:
            return I.choicescarf
        return wp.where(c.physical > c.special, I.choiceband, I.choicespecs)
    if knows(g, i, M.bellydrum):
        return I.sitrusberry
    if knows(g, i, M.waterspout):
        return I.choicescarf
    if knows(g, i, M.shellsmash) and ability != A.weakarmor:
        return I.whiteherb
    if knows(g, i, M.psychoshift):
        return I.flameorb
    if ability == A.magicguard:
        return wp.where(knows(g, i, M.counter), I.focussash, I.lifeorb)
    if name == S.rampardos and x.role == FAST_ATTACKER:
        return I.choicescarf
    if ability == A.sheerforce and c.sheerforce != 0:
        return I.lifeorb
    if knows(g, i, M.acrobatics):
        return I.flyinggem
    if name == S.hitmonlee and ability == A.unburden:
        return I.fightinggem
    if knows(g, i, M.lightscreen) and knows(g, i, M.reflect):
        return I.lightclay
    if knows(g, i, M.rest) and not knows(g, i, M.sleeptalk) and ability != A.naturalcure and ability != A.shedskin:
        return wp.where(knows(g, i, M.raindance) and ability == A.hydration, I.damprock, I.chestoberry)
    if x.role == STALLER:
        return I.leftovers
    return -1


@wp.func(inline=False)
def other_item(g: Gen, i: int, x: Choice, ability: int, lead: bool, c: Count) -> int:
    """``getItem``"""
    name = g[0].mon[x.mon, N.species]
    speed = g[0].mon[x.mon, N.spe]
    bulk = g[0].mon[x.mon, N.hp] + g[0].mon[x.mon, N.def_] + g[0].mon[x.mon, N.spd]
    spins = knows(g, i, M.rapidspin)
    scarf = x.role != WALLBREAKER and speed >= 60 and speed <= 108 and c.priority == 0 and not knows(g, i, M.pursuit)
    dark = count_type(g, i, x, T.dark)
    if knows(g, i, M.pursuit) and knows(g, i, M.suckerpunch) and dark != 0 and (g[0].mon[x.mon, N.wants_priority] == 0 or dark >= 2):
        return I.blackglasses
    if c.special == 4:
        if scarf and g[0].mon[x.mon, N.spa] >= 90:
            if random(g, i, 2) == 0:
                return I.choicescarf
        return I.choicespecs
    if c.special == 3 and knows(g, i, M.uturn):
        return I.choicespecs
    if c.physical == 4 and name != S.jirachi and name != S.spinda and not spins and not knows(g, i, M.dragontail):
        if not knows(g, i, M.fakeout):
            if scarf and (g[0].mon[x.mon, N.atk] >= 100 or ability == A.purepower or ability == A.hugepower):
                if random(g, i, 2) == 0:
                    return I.choicescarf
            return I.choiceband
    if ability == A.sturdy and knows(g, i, M.explosion) and c.speedsetup == 0:
        return I.custapberry
    if has_type(g, x.mon, T.normal) and knows(g, i, M.fakeout) and count_type(g, i, x, T.normal) != 0:
        return I.silkscarf
    if name == S.palkia:
        return I.lustrousorb
    if knows(g, i, M.outrage) and c.setup != 0:
        return I.lumberry
    if helmet(g, i, x, ability, name != S.hooh, c):
        return I.rockyhelmet
    if knows(g, i, M.protect) or knows(g, i, M.substitute):
        return I.leftovers
    if x.role == FAST_SUPPORT:
        if lead and bulk < 255 and c.recovery == 0 and (c.hazards != 0 or c.setup != 0) and (c.recoil == 0 or ability == A.rockhead):
            return I.focussash
        orb = c.physical + c.special >= 3 and not spins and not knows(g, i, M.uturn) and not knows(g, i, M.voltswitch)
        return wp.where(orb, I.lifeorb, I.leftovers)
    if c.status == 0 and x.role == FAST_ATTACKER:
        plain = knows(g, i, M.explosion) or knows(g, i, M.fakeout) or knows(g, i, M.quickattack) or knows(g, i, M.selfdestruct) or spins
        if not plain and not knows(g, i, M.clearsmog) and not knows(g, i, M.dragontail) and count_type(g, i, x, T.dragon) == 0:
            if count_type(g, i, x, T.normal) == 0 and count_type(g, i, x, T.poison) == 0:
                return I.expertbelt
    if (x.role == FAST_ATTACKER or x.role == SETUP_SWEEPER or x.role == WALLBREAKER) and ability != A.sturdy:
        return I.lifeorb
    return I.leftovers


@wp.func(inline=False)
def random_set(g: Gen, b: Batch, i: int, s: int, slot: int, mon: int, lead: bool, team: Team) -> Choice:
    """``randomSet``, written to the battle's team"""
    forme = draw_forme(g, i, mon)
    x = begin_set(g, i, mon, (1 << g[0].mon[mon, N.sets]) - 1)
    moveset(g, i, team, x)
    c = count(g, i, x)
    ability = choose_ability(g, i, x, team, c)
    item = priority_item(g, i, x, ability, c)
    if item < 0:
        item = other_item(g, i, x, ability, lead, c)
    if item == I.leftovers and has_type(g, mon, T.poison):
        item = I.blacksludge
    iv = Stats(31, 31, 31, 31, 31, 31)
    ev = Stats(85, 85, 85, 85, 85, 85)
    hidden = hidden_power(g, i)
    kind = wp.where(g[0].mon[mon, N.species] == S.ditto, T.ice, hidden)  # Ditto gets the IVs to copy Hidden Power Ice
    if kind >= 0:
        for stat in range(6):
            iv[stat] = g[0].hidden_ivs[kind, stat]
    ev[0] = health_ev(g, i, x, item, ability, iv[0], 0)  # Stealth Rock does not count in this generation
    if (c.physical == 0 or (c.physical <= 1 and (knows(g, i, M.foulplay) or knows(g, i, M.rapidspin)))) and not knows(g, i, M.transform):
        iv[1] = wp.where(hidden >= 0, iv[1] - 28, 0)
        ev[1] = 0
    if knows(g, i, M.gyroball) or knows(g, i, M.metalburst) or knows(g, i, M.trickroom):
        iv[5] = wp.where(hidden >= 0, iv[5] - 28, 0)
        ev[5] = 0
    shuffle(g, i)
    write_set(g, b, i, s, slot, x, forme, item, ability, iv, ev)
    return x


@wp.func(inline=False)
def random_team(g: Gen, b: Batch, i: int, s: int):
    """``randomTeam``"""
    random(g, i, g[0].monotypes)  # the type of a Monotype team
    team = Team()
    size = int(0)
    chosen = Slots()
    dry = Slots()
    g[0].failed[i] = 0
    left = fill_bag(g, i, chosen, 0)
    while left > 0 and size < TEAM and g[0].failed[i] == 0:
        base = draw_base(g, i, left)
        left -= 1
        mon = g[0].members[g[0].bases[base, 0] + random(g, i, g[0].bases[base, 1])]
        if on_team(g, base, chosen, size) or (g[0].mon[mon, N.species] == S.zoroark and size >= TEAM - 1):
            continue
        if not fits(g, mon, chosen, dry, size, 2):
            continue
        random_set(g, b, i, s, size, mon, size == 0, team)
        ability = b[0].start_ability[s, size, i]
        chosen[size] = mon
        dry[size] = dries(g, mon, ability)
        size += 1
        team = track(g, i, ability, team)
        team.stealth_rock = 0  # several Pokemon may have it in this generation
    if size < TEAM:
        g[0].failed[i] = 1
    b[0].size[s, i] = size


@wp.kernel
def generate(g: Gen, b: Batch, side: int, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        random_team(g, b, i, side)


def build(engine, seeds) -> Generator:
    return prepare(engine, seeds, recovery=RECOVERY, setup=SETUP, second_setup=SPEED_SETUP, pairs=PAIRS, rules=RULES, clashes=CLASHES)
