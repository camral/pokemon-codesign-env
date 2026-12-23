"""Showdown's generator of random teams for Gen 8 singles (data/random-battles/gen8/teams.ts) as a kernel. See ``random_teams_common``."""

import warp as wp

from .random_teams_common import (AV_PIVOT, BOOSTING, BULKY_ATTACKER, BULKY_SETUP, BULKY_SUPPORT, DYNAMAX, FAST_ATTACKER, FAST_SUPPORT, HEALING,
                                  PHYSICAL, PIVOT, PRIORITY, SETUP_SWEEPER, BEST_BOOSTING, STAB, STALLER, WALLBREAKER, Choice, Count, F, Gen,
                                  Generator, N, Slots, Stats, T, Team, X, add, add_all, add_attacks, add_own_type, add_rest, begin_set, count,
                                  count_type, draw_ability, draw_base, draw_forme, dries, enforce, fits, gather, has_trait, has_type, health_ev,
                                  helmet, knows, nihilego_ev, offers, on_team, prepare, random, shuffle, take, track, want, write_set)
from .state import TEAM, Batch
from .tables import A, I, M, S

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

# The lists of the original
RECOVERY = "healorder milkdrink moonlight morningsun recover recycle roost shoreup slackoff softboiled strengthsap synthesis"
PHYSICAL_SETUP = "bellydrum bulkup coil curse dragondance honeclaws howl meditate poweruppunch swordsdance"
SPEED_SETUP = "agility autotomize flamecharge rockpolish"
SETUP = ("acidarmor agility autotomize bellydrum bulkup calmmind clangoroussoul coil cosmicpower curse dragondance flamecharge growth honeclaws howl "
         "irondefense meditate meteorbeam nastyplot noretreat poweruppunch quiverdance raindance rockpolish shellsmash shiftgear swordsdance "
         "tailglow workup")
HAZARDS = "spikes stealthrock stickyweb toxicspikes"
PIVOTS = "flipturn partingshot teleport uturn voltswitch"
STATUS_INFLICTING = "nuzzle thunderwave toxic willowisp yawn"
PAIRS = ("lightscreen reflect", "sleeptalk rest", "protect wish", "spikyshield wish", "leechseed substitute", "focuspunch substitute")
RULES = (
    ("status", "healingwish switcheroo trick"), (PIVOTS, PIVOTS), (SETUP, PIVOTS), (SETUP, HAZARDS), (SETUP, "defog haze toxic"),
    (PHYSICAL_SETUP, PHYSICAL_SETUP), (SPEED_SETUP, "quickattack"), ("curse", "irondefense rapidspin"), ("defog", HAZARDS), ("uturn", "trick"),
    ("substitute", PIVOTS),
    ("psychic", "psyshock"), ("scald surf", "hydropump originpulse"), ("flamethrower lavaplume", "fireblast magmastorm overheat"),
    ("hornleech", "woodhammer"), ("gigadrain", "leafstorm"), ("airslash", "hurricane"), ("thunderbolt", "discharge"),
    ("dracometeor", "dragonpulse"), ("dragonclaw", "outrage"),
    ("taunt", "encore"), (STATUS_INFLICTING, "toxicspikes"),
    ("bodyslam", "healingwish"), ("glare", "suckerpunch"), ("stompingtantrum", "throatchop"),
    ("knockoff", "suckerpunch", lambda s: "Dark" not in s.kinds, "Dark"),
    (STATUS_INFLICTING, STATUS_INFLICTING, lambda s: s.role != "Staller"), ("haze", "stealthrock", lambda s: s.id == "corsolagalar"))
WEB_SETTERS = "shuckle galvantula vikavolt ribombee araquanid orbeetle"
SCREEN_SETTERS = "meowstic grimmsnarlgmax ninetalesalola abomasnow vanilluxe aurorus"
CLASHES = (("blissey", "chansey"), (WEB_SETTERS, WEB_SETTERS), (SCREEN_SETTERS, SCREEN_SETTERS), ("mrrime", SCREEN_SETTERS),
           ("jynx toxicroak heliolisk", "ninetales torkoal groudon"),
           ("shedinja", "tyranitar hippowdon gigalith ninetalesalola abomasnow vanilluxe aurorus"),
           ("zoroark", "zacian zaciancrowned zamazenta zamazentacrowned eternatus"))


@wp.func(inline=False)
def needs_type(g: Gen, i: int, x: Choice, kind: int) -> bool:
    """``moveEnforcementCheckers``"""
    if (kind == T.bug and offers(g, i, M.megahorn)) or (kind == T.normal and offers(g, i, M.hypervoice)):
        return True
    if count_type(g, i, x, kind) != 0:
        return False
    mon = x.mon
    if kind == T.bug:
        return has_type(g, mon, T.electric) or has_type(g, mon, T.psychic)
    if kind == T.grass:
        return g[0].mon[mon, N.atk] >= 100 or offers(g, i, M.leafstorm) or has_type(g, mon, T.ghost)
    if kind == T.normal:
        return has_type(g, mon, T.ground)
    if kind == T.psychic:
        return offers(g, i, M.calmmind) or has_type(g, mon, T.bug) or has_type(g, mon, T.electric) or has_type(g, mon, T.fairy) or has_type(
            g, mon, T.fighting) or has_type(g, mon, T.flying) or has_type(g, mon, T.poison)
    if kind == T.rock:
        return g[0].mon[mon, N.atk] >= 80
    if kind == T.steel:
        return g[0].mon[mon, N.atk] >= 100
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
    want(g, i, M.auroraveil, team, x)
    want(g, i, M.blizzard, team, x)
    want(g, i, M.nightshade, team, x)
    want(g, i, M.seismictoss, team, x)
    want(g, i, M.spore, team, x)
    want(g, i, M.stickyweb, team, x)
    if x.role == BULKY_SUPPORT and team.defog == 0 and team.rapid_spin == 0:
        want(g, i, M.rapidspin, team, x)
        want(g, i, M.defog, team, x)
    if g[0].mon[x.mon, N.type_2] < 0 and (has_type(g, x.mon, T.normal) or has_type(g, x.mon, T.fighting)):
        want(g, i, M.knockoff, team, x)
    if offers(g, i, M.acidarmor) or offers(g, i, M.irondefense):
        want(g, i, M.bodypress, team, x)
    if x.role == BULKY_ATTACKER or x.role == WALLBREAKER or g[0].mon[x.mon, N.wants_priority] != 0:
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
    if x.role == BULKY_SUPPORT or x.role == BULKY_ATTACKER or x.role == BULKY_SETUP or x.role == STALLER:
        enforce(g, i, HEALING, 0, team, x)
    if x.role == STALLER:
        want(g, i, M.banefulbunker, team, x)
        want(g, i, M.kingsshield, team, x)
        want(g, i, M.protect, team, x)
        want(g, i, M.spikyshield, team, x)
        want(g, i, M.toxic, team, x)
    if x.role == AV_PIVOT:
        enforce(g, i, PIVOT, 0, team, x)
    if x.role == SETUP_SWEEPER or x.role == BULKY_SETUP or x.role == DYNAMAX:
        if not enforce(g, i, BEST_BOOSTING, 0, team, x):
            enforce(g, i, BOOSTING, 0, team, x)
    if x.role == DYNAMAX:
        if count_type(g, i, x, T.fighting) == 0:
            enforce(g, i, STAB, T.fighting, team, x)
        if count_type(g, i, x, T.flying) == 0:
            enforce(g, i, STAB, T.flying, team, x)
    covers = x.role == FAST_ATTACKER or x.role == SETUP_SWEEPER or x.role == BULKY_ATTACKER or x.role == WALLBREAKER or x.role == DYNAMAX
    add_attacks(g, i, covers, False, team, x)
    add_rest(g, i, team, x)


@wp.func(inline=False)
def choose_ability(g: Gen, i: int, x: Choice, c: Count) -> int:
    """``getAbility``"""
    total = g[0].sets[x.chosen, X.abilities]
    if total <= 1:
        return g[0].set_abilities[x.chosen, 0]
    name = g[0].mon[x.mon, N.species]
    if name == S.venusaur or name == S.venusaurgmax:
        return wp.where(count_type(g, i, x, T.grass) != 0, A.overgrow, A.chlorophyll)
    if (name == S.tornadus or name == S.thundurus) and (c.status != 0 or c.physical == 0):
        return A.prankster
    if name == S.marowak and c.recoil != 0:
        return A.rockhead
    if name == S.clefable and knows(g, i, M.teleport):
        return A.magicguard
    allowed = int(0)
    for k in range(total):
        ability = g[0].set_abilities[x.chosen, k]
        bad = (ability == A.prankster and c.status == 0) or (ability == A.rockhead and c.recoil == 0)
        if ability == A.swarm:
            bad = count_type(g, i, x, T.bug) == 0
        allowed += int(not bad) << k
    return draw_ability(g, i, x, allowed, 0)


@wp.func(inline=False)
def priority_item(g: Gen, i: int, x: Choice, ability: int, c: Count) -> int:
    """``getPriorityItem``: -1 if it does not choose, 0 for no item"""
    name = g[0].mon[x.mon, N.species]
    speed = g[0].mon[x.mon, N.spe]
    if g[0].mon[x.mon, N.item] != 0:
        random(g, i, 1)
        return g[0].mon[x.mon, N.item]
    if name == S.pikachu:
        return I.lightball
    if name == S.pheromosa:
        return I.lifeorb
    if x.role == AV_PIVOT:
        return I.assaultvest
    if name == S.regieleki:
        return I.magnet
    if name == S.farfetchd or name == S.sirfetchd:
        return I.leek
    if name == S.marowak or name == S.marowakalola:
        return I.thickclub
    if name == S.unfezant or knows(g, i, M.focusenergy):
        return I.scopelens
    if name == S.wobbuffet:
        return I.custapberry
    if ability == A.harvest or ability == A.cheekpouch:
        return I.sitrusberry
    if name == S.ditto or (name == S.magnezone and x.role == FAST_ATTACKER):
        return I.choicescarf
    if name == S.froslass:
        return I.widelens
    if ability == A.speedboost:
        return I.lifeorb
    if has_type(g, x.mon, T.normal) and knows(g, i, M.fakeout) and count_type(g, i, x, T.normal) != 0:
        return I.silkscarf
    if knows(g, i, M.clangoroussoul) or (name == S.toxtricity and knows(g, i, M.shiftgear)):
        return I.throatspray
    if name == S.palkia and c.status != 0:
        return I.lustrousorb
    if name == S.xurkitree and knows(g, i, M.hypnosis):
        return I.blunderpolicy
    if knows(g, i, M.healingwish) or knows(g, i, M.switcheroo) or knows(g, i, M.trick):
        if speed >= 60 and speed <= 108 and x.role != WALLBREAKER and c.priority == 0:
            return I.choicescarf
        return wp.where(c.physical > c.special, I.choiceband, I.choicespecs)
    if name == S.latias or name == S.latios:
        return I.souldew
    if knows(g, i, M.bellydrum):
        if ability == A.gluttony:
            drawn = random(g, i, 5)
            return wp.where(drawn == 0, I.aguavberry, wp.where(drawn == 1, I.figyberry, wp.where(drawn == 2, I.iapapaberry,
                                                                                                wp.where(drawn == 3, I.magoberry, I.wikiberry))))
        return wp.where(knows(g, i, M.substitute), I.salacberry, I.sitrusberry)
    if knows(g, i, M.dragonenergy) or knows(g, i, M.waterspout):
        return I.choicescarf
    if knows(g, i, M.boltbeak) or knows(g, i, M.fishiousrend):
        return wp.where(x.role == FAST_ATTACKER, I.choicescarf, I.choiceband)
    if knows(g, i, M.geomancy) or knows(g, i, M.meteorbeam):
        return I.powerherb
    if knows(g, i, M.shellsmash):
        return wp.where(ability == A.sturdy, I.heavydutyboots, I.whiteherb)
    if ability == A.guts and knows(g, i, M.facade):
        return wp.where(has_type(g, x.mon, T.fire), I.toxicorb, I.flameorb)
    if ability == A.magicguard:
        return wp.where(knows(g, i, M.counter), I.focussash, I.lifeorb)
    if ability == A.sheerforce and c.sheerforce != 0:
        return I.lifeorb
    if ability == A.unburden:
        return wp.where(knows(g, i, M.closecombat), I.whiteherb, I.sitrusberry)
    if knows(g, i, M.acrobatics):
        return 0
    if knows(g, i, M.auroraveil) or (knows(g, i, M.lightscreen) and knows(g, i, M.reflect)):
        return I.lightclay
    if g[0].weak[x.mon, T.rock] >= 2 or ability == A.multiscale:
        return I.heavydutyboots
    if g[0].mon[x.mon, N.nfe] != 0:
        return I.eviolite
    if knows(g, i, M.rest) and not knows(g, i, M.sleeptalk) and ability != A.naturalcure and ability != A.shedskin:
        return I.chestoberry
    if x.role == STALLER:
        if knows(g, i, M.banefulbunker) or knows(g, i, M.kingsshield) or knows(g, i, M.protect) or knows(g, i, M.spikyshield):
            return I.leftovers
    return -1


@wp.func(inline=False)
def other_item(g: Gen, i: int, x: Choice, ability: int, lead: bool, c: Count) -> int:
    """``getItem``"""
    name = g[0].mon[x.mon, N.species]
    speed = g[0].mon[x.mon, N.spe]
    bulk = g[0].mon[x.mon, N.hp] + g[0].mon[x.mon, N.def_] + g[0].mon[x.mon, N.spd]
    size = g[0].size[i] + 0
    orb = not knows(g, i, M.flamecharge) and not knows(g, i, M.nuzzle) and not knows(g, i, M.rapidspin)
    if name != S.jirachi and c.physical >= size and orb and not knows(g, i, M.dragontail):
        if not knows(g, i, M.fakeout) and not knows(g, i, M.firstimpression):
            scarf = x.role != WALLBREAKER and speed >= 60 and speed <= 109 and c.priority == 0
            if x.role == DYNAMAX:
                scarf = scarf and count_type(g, i, x, T.flying) == 0
            if scarf and (g[0].mon[x.mon, N.atk] >= 100 or ability == A.hugepower or ability == A.purepower):
                if random(g, i, 2) == 0:
                    return I.choicescarf
            return I.choiceband
    if c.special >= size or (c.special >= size - 1 and (knows(g, i, M.flipturn) or knows(g, i, M.uturn))):
        scarf = x.role != WALLBREAKER and speed >= 60 and speed <= 108 and c.priority == 0
        if scarf and g[0].mon[x.mon, N.spa] >= 100 and ability != A.tintedlens and not knows(g, i, M.uturn):
            if random(g, i, 2) == 0:
                return I.choicescarf
        return I.choicespecs
    if x.role == BULKY_SETUP and c.speedsetup != 0 and c.status <= 1:
        return I.weaknesspolicy
    if c.status == 0 and (x.role == FAST_SUPPORT or x.role == BULKY_SUPPORT or x.role == BULKY_ATTACKER):
        return I.assaultvest
    if knows(g, i, M.substitute):
        return I.leftovers
    if knows(g, i, M.stickyweb) and lead and bulk <= 235:
        return I.focussash
    if g[0].weak[x.mon, T.rock] >= 1 or (name == S.sawk and ability == A.sturdy) or knows(g, i, M.teleport):
        return I.heavydutyboots
    if x.role == FAST_SUPPORT and not has_type(g, x.mon, T.flying) and ability != A.levitate:
        if knows(g, i, M.flipturn) or knows(g, i, M.partingshot) or knows(g, i, M.uturn) or knows(g, i, M.voltswitch):
            return I.heavydutyboots
        if knows(g, i, M.defog) or knows(g, i, M.rapidspin):
            return I.heavydutyboots
    if knows(g, i, M.dragondance) and x.role == BULKY_SETUP:
        return I.weaknesspolicy
    if knows(g, i, M.outrage) and c.setup != 0:
        return I.lumberry
    if helmet(g, i, x, ability, x.role == BULKY_SUPPORT or x.role == BULKY_ATTACKER, c):
        return I.rockyhelmet
    if knows(g, i, M.kingsshield) or knows(g, i, M.protect) or knows(g, i, M.spikyshield):
        return I.leftovers
    if x.role == BULKY_ATTACKER or x.role == BULKY_SUPPORT or x.role == BULKY_SETUP:
        return I.leftovers
    if x.role == FAST_SUPPORT:
        if lead and bulk < 255 and c.recovery == 0 and (c.hazards != 0 or c.setup != 0) and c.recoil == 0:
            return I.focussash
        return wp.where(orb and c.physical + c.special > c.status, I.lifeorb, I.leftovers)
    if orb and (x.role == FAST_ATTACKER or x.role == SETUP_SWEEPER or x.role == WALLBREAKER or x.role == DYNAMAX):
        return I.lifeorb
    return I.leftovers


@wp.func(inline=False)
def attacks_with_attack(g: Gen, i: int) -> bool:
    """Whether a move uses the Attack stat"""
    for k in range(g[0].size[i]):
        move = g[0].moves[k, i]
        if g[0].move[move, F.fixed] == 0 and (move == M.shellsidearm or (g[0].move[move, F.category] == PHYSICAL and move != M.bodypress)):
            return True
    return False


@wp.func(inline=False)
def random_set(g: Gen, b: Batch, i: int, s: int, slot: int, mon: int, lead: bool, team: Team) -> Choice:
    """``randomSet``, written to the battle's team"""
    forme = draw_forme(g, i, mon)
    allowed = int(0)
    for k in range(g[0].mon[mon, N.sets]):
        if team.special == 0 or g[0].sets[g[0].mon[mon, N.first_set] + k, X.role] != DYNAMAX:
            allowed += 1 << k
    x = begin_set(g, i, mon, allowed)
    moveset(g, i, team, x)
    c = count(g, i, x)
    ability = choose_ability(g, i, x, c)
    item = priority_item(g, i, x, ability, c)
    if item < 0:
        item = other_item(g, i, x, ability, lead, c)
    if item == I.leftovers and has_type(g, mon, T.poison):
        item = I.blacksludge
    iv = Stats(31, 31, 31, 31, 31, 31)
    ev = Stats(85, 85, 85, 85, 85, 85)
    if not attacks_with_attack(g, i) and not knows(g, i, M.copycat) and not knows(g, i, M.transform):
        iv[1] = 0
        ev[1] = 0
    if ability == A.beastboost and c.special == 0:
        iv[3] = 0
        ev[3] = 0
    rock = g[0].weak[mon, T.rock] + 0
    if ability == A.magicguard or item == I.heavydutyboots:
        rock = 0
    ev[0] = health_ev(g, i, x, item, ability, iv[0], rock)
    if g[0].mon[mon, N.species] == S.nihilego:
        ev[4] = nihilego_ev(g, mon, iv, ev[3])
    if knows(g, i, M.gyroball) or knows(g, i, M.metalburst) or knows(g, i, M.trickroom):
        iv[5] = 0
        ev[5] = 0
    shuffle(g, i)
    write_set(g, b, i, s, slot, x, forme, item, ability, iv, ev)
    return x


@wp.func(inline=False)
def random_team(g: Gen, b: Batch, i: int, s: int):
    """``randomTeam``"""
    random(g, i, g[0].monotypes)  # the type of a Monotype team
    left = int(g[0].start.shape[0])
    for k in range(left):
        g[0].bag[k, i] = wp.int16(g[0].start[k])
    team = Team()
    size = int(0)
    chosen = Slots()
    dry = Slots()
    g[0].failed[i] = 0
    while left > 0 and size < TEAM and g[0].failed[i] == 0:
        base = draw_base(g, i, left)
        left -= 1
        mon = g[0].members[g[0].bases[base, 0] + random(g, i, g[0].bases[base, 1])]
        if on_team(g, base, chosen, size) or (g[0].mon[mon, N.species] == S.zoroark and size >= TEAM - 1):
            continue
        if team.special != 0 and g[0].mon[mon, N.sets] == 1 and g[0].sets[g[0].mon[mon, N.first_set], X.role] == DYNAMAX:
            continue
        if not fits(g, mon, chosen, dry, size, 2):
            continue
        x = random_set(g, b, i, s, size, mon, size == 0, team)
        ability = b[0].start_ability[s, size, i]
        chosen[size] = mon
        dry[size] = dries(g, mon, ability)
        size += 1
        team = track(g, i, ability, team)
        team.special = wp.max(team.special, int(x.role == DYNAMAX))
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
