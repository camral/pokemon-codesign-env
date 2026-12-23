"""Showdown's generator of random teams for Gen 9 singles (data/random-battles/gen9/teams.ts) as a kernel. See ``random_teams_common``."""

import warp as wp

from .random_teams_common import (AV_PIVOT, BOOSTING, BULKY_ATTACKER, BULKY_SETUP, BULKY_SUPPORT, FAST_ATTACKER, FAST_BULKY_SETUP, FAST_SUPPORT,
                                  HEALING, OWN_TYPE, PHYSICAL, PIVOT, PRIORITY, SETUP_SWEEPER, SLOW_BOOSTING, STAB, TERA_BLAST, WALLBREAKER, Choice,
                                  Count, F, Gen, Generator, N, Slots, Stats, T, Team, X, add, add_attacks, add_rest, begin_set, count, count_type, cull,
                                  draw_ability, draw_base, draw_forme, dries, enforce, fits, full, gather, has_trait, has_type, helmet, hit_points,
                                  knows, offers, on_team, pour, prepare, random, shuffle, take, want, write_set)
from .state import MOVES, TEAM, Batch
from .tables import A, I, M, S

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

# The lists of the original
RECOVERY = "healorder milkdrink moonlight morningsun recover roost shoreup slackoff softboiled strengthsap synthesis"
PHYSICAL_SETUP = "bellydrum bulkup coil curse dragondance honeclaws howl meditate poweruppunch swordsdance tidyup victorydance"
SPEED_SETUP = "agility autotomize flamecharge rockpolish snowscape trailblaze"
SETUP = ("acidarmor agility autotomize bellydrum bulkup calmmind clangoroussoul coil cosmicpower curse dragondance flamecharge growth honeclaws howl "
         "irondefense meditate nastyplot noretreat poweruppunch quiverdance rockpolish shellsmash shelter shiftgear swordsdance tailglow takeheart "
         "tidyup trailblaze workup victorydance")
HAZARDS = "spikes stealthrock stickyweb toxicspikes"
PIVOTS = "chillyreception flipturn partingshot shedtail teleport uturn voltswitch"
PAIRS = ("lightscreen reflect", "sleeptalk rest", "protect wish", "leechseed protect", "leechseed substitute")
RULES = (
    ("status", "healingwish switcheroo trick"), (SETUP, PIVOTS), (SETUP, HAZARDS), (SETUP, "defog nuzzle toxic yawn haze"),
    (PHYSICAL_SETUP, PHYSICAL_SETUP), ("substitute", PIVOTS), (SPEED_SETUP, "aquajet rest trickroom"), ("curse", "irondefense rapidspin"),
    ("dragondance", "dracometeor"), ("yawn", "roar"), ("trick", "uturn"),
    ("psychic psychicnoise", "psyshock psychicnoise"), ("surf", "hydropump"), ("liquidation", "wavecrash"), ("aquajet", "flipturn"),
    ("gigadrain", "leafstorm"), ("powerwhip", "hornleech"), ("airslash", "hurricane"), ("knockoff", "foulplay"), ("throatchop", "crunch lashout"),
    ("doubleedge", "bodyslam headbutt"), ("fireblast magmastorm", "fierydance flamethrower lavaplume"), ("thunderpunch", "wildcharge"),
    ("thunderbolt", "discharge"), ("gunkshot", "direclaw poisonjab sludgebomb"), ("aurasphere", "focusblast"), ("closecombat", "drainpunch"),
    ("dragonpulse spacialrend", "dracometeor"), ("dragonclaw", "outrage"), ("heavyslam", "flashcannon"), ("alluringvoice", "dazzlinggleam"),
    ("taunt", "disable"), ("thunderwave toxic", "thunderwave willowisp"), ("thunderwave toxic willowisp", "toxicspikes"),
    ("nastyplot", "rockslide knockoff"), ("switcheroo", "fakeout"), ("toxic", "clearsmog"), ("healbell", "stealthrock"),
    ("mirrorcoat", "hydropump bodypress"),
    ("icebeam", "icywind", lambda s: "Ice" not in s.kinds), ("taunt", "encore"),
    ("knockoff", "suckerpunch", lambda s: "Dark" not in s.kinds, "Dark"), ("thunderwave", "yawn", lambda s: "prankster" not in s.traits),
    ("psychicfangs throatchop", "poisonjab throatchop", lambda s: s.id == "barraskewda"), ("spikes", "icebeam", lambda s: s.id == "quagsire"),
    ("taunt", "knockoff", lambda s: s.id == "cyclizar"), ("roar", "willowisp", lambda s: s.id == "camerupt"),
    ("flamethrower", "overheat", lambda s: s.id == "coalossal"))
WEB_SETTERS = "ariados smeargle masquerain kricketune leavanny galvantula vikavolt ribombee araquanid spidops"
SCREEN_SETTERS = "meowstic grimmsnarl ninetalesalola abomasnow"
CLASHES = (("blissey", "chansey"), ("illumise", "volbeat"), (WEB_SETTERS, WEB_SETTERS), (SCREEN_SETTERS, SCREEN_SETTERS),
           ("toxicroak", "ninetales torkoal groudon koraidon"))


@wp.func(inline=False)
def needs_type(g: Gen, i: int, x: Choice, kind: int) -> bool:
    """``moveEnforcementCheckers``"""
    name = g[0].mon[x.mon, N.species]
    total = count_type(g, i, x, kind)
    if kind == T.bug:
        if offers(g, i, M.megahorn) or offers(g, i, M.xscissor):
            return True
        return total == 0 and (has_type(g, x.mon, T.electric) or has_type(g, x.mon, T.psychic))
    if kind == T.dark:
        return total == 0 or (total < 2 and g[0].mon[x.mon, N.wants_priority] != 0 and x.role == WALLBREAKER)
    if kind == T.grass:
        return total == 0 and (offers(g, i, M.leafstorm) or g[0].mon[x.mon, N.atk] >= 100 or has_type(g, x.mon, T.electric)
                               or has_trait(g, x, A.seedsower))
    if kind == T.ice:
        return total == 0 or offers(g, i, M.freezedry) or offers(g, i, M.blizzard)
    if kind == T.normal:
        return offers(g, i, M.boomburst) or offers(g, i, M.hypervoice)
    if kind == T.poison:
        return total == 0 and not has_type(g, x.mon, T.ground)
    if kind == T.psychic:
        if (name == S.bruxish and offers(g, i, M.psychicfangs)) or (name == S.hoopaunbound and offers(g, i, M.psychic)):
            return True
        return total == 0 and not (has_type(g, x.mon, T.dark) or has_type(g, x.mon, T.steel) or has_type(g, x.mon, T.water))
    if kind == T.rock:
        return total == 0 and g[0].mon[x.mon, N.atk] >= 80
    if kind == T.steel:
        return total == 0 and (g[0].mon[x.mon, N.atk] >= 90 or offers(g, i, M.gigatonhammer) or offers(g, i, M.makeitrain))
    if kind == T.water:
        return total == 0 and not has_type(g, x.mon, T.ground)
    return total == 0


@wp.func(inline=False)
def moveset(g: Gen, i: int, team: Team, x: Choice):
    """``randomMoveset``"""
    cull(g, i, team, x)
    if g[0].pool_size[i] <= MOVES:
        pour(g, i)
        return
    if x.role == TERA_BLAST:
        add(g, i, M.terablast, team, x)
    if g[0].mon[x.mon, N.required] >= 0:
        add(g, i, g[0].mon[x.mon, N.required], team, x)
    if has_trait(g, x, A.guts):
        want(g, i, M.facade, team, x)
    want(g, i, M.nightshade, team, x)
    want(g, i, M.revelationdance, team, x)
    want(g, i, M.revivalblessing, team, x)
    want(g, i, M.stickyweb, team, x)
    if x.role == BULKY_SUPPORT and team.defog == 0 and team.rapid_spin == 0:
        want(g, i, M.rapidspin, team, x)
        want(g, i, M.defog, team, x)
    if team.screens == 0:
        want(g, i, M.auroraveil, team, x)
    if g[0].mon[x.mon, N.type_2] < 0 and (has_type(g, x.mon, T.normal) or has_type(g, x.mon, T.fighting)):
        want(g, i, M.knockoff, team, x)
    if g[0].mon[x.mon, N.species] == S.smeargle:
        want(g, i, M.spore, team, x)
    if x.role == BULKY_ATTACKER or x.role == BULKY_SETUP or x.role == WALLBREAKER or g[0].mon[x.mon, N.wants_priority] != 0:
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
    c = count(g, i, x)
    if c.tera == 0 and x.role != BULKY_SUPPORT:
        enforce(g, i, STAB, x.kind, team, x)
    c = count(g, i, x)
    if c.stab == 0:
        enforce(g, i, OWN_TYPE, 0, team, x)
    if x.role == BULKY_SUPPORT or x.role == BULKY_ATTACKER or x.role == BULKY_SETUP:
        enforce(g, i, HEALING, 0, team, x)
    if x.role == AV_PIVOT:
        enforce(g, i, PIVOT, 0, team, x)
    if x.role == SETUP_SWEEPER or x.role == BULKY_SETUP or x.role == FAST_BULKY_SETUP or x.role == TERA_BLAST:
        if not enforce(g, i, SLOW_BOOSTING, 0, team, x):
            enforce(g, i, BOOSTING, 0, team, x)
    add_attacks(g, i, x.role != AV_PIVOT and x.role != FAST_SUPPORT and x.role != BULKY_SUPPORT, False, team, x)
    add_rest(g, i, team, x)


@wp.func(inline=False)
def culled(g: Gen, i: int, x: Choice, ability: int, team: Team, c: Count) -> bool:
    """``shouldCullAbility``"""
    if ability == A.chlorophyll or ability == A.solarpower:
        return team.sun == 0
    if ability == A.defiant:
        return g[0].mon[x.mon, N.species] == S.thundurus and c.status != 0
    if ability == A.hydration or ability == A.swiftswim:
        return team.rain == 0
    if ability == A.ironfist:
        return c.ironfist == 0
    if ability == A.skilllink:
        return c.skilllink == 0
    if ability == A.overgrow:
        return count_type(g, i, x, T.grass) == 0
    if ability == A.prankster:
        return c.status == 0
    if ability == A.sandforce or ability == A.sandrush:
        return team.sand == 0
    if ability == A.slushrush:
        return team.snow == 0
    if ability == A.swarm:
        return count_type(g, i, x, T.bug) == 0
    if ability == A.torrent:
        return count_type(g, i, x, T.water) == 0 and not knows(g, i, M.flipturn)
    return False


@wp.func(inline=False)
def choose_ability(g: Gen, i: int, x: Choice, team: Team, c: Count) -> int:
    """``getAbility``"""
    total = g[0].sets[x.chosen, X.abilities]
    if total <= 1:
        return g[0].set_abilities[x.chosen, 0]
    name = g[0].mon[x.mon, N.species]
    if name == S.drifblim:
        return wp.where(knows(g, i, M.defog), A.aftermath, A.unburden)
    if has_trait(g, x, A.flashfire) and g[0].burns[x.kind] >= 1:
        return A.flashfire
    if (name == S.thundurus or name == S.tornadus) and c.physical == 0:
        return A.prankster
    if name == S.swampert and (count_type(g, i, x, T.water) != 0 or knows(g, i, M.flipturn)):
        return A.torrent
    if name == S.toucannon and c.skilllink != 0:
        return A.skilllink
    if has_trait(g, x, A.slushrush) and knows(g, i, M.snowscape):
        return A.slushrush
    if name == S.golduck and team.rain != 0:
        return A.swiftswim
    allowed = int(0)
    weather = int(0)
    for k in range(total):
        ability = g[0].set_abilities[x.chosen, k]
        allowed += int(not culled(g, i, x, ability, team, c)) << k
        weather += int(ability == A.chlorophyll or ability == A.hydration or ability == A.sandforce or ability == A.sandrush
                       or ability == A.slushrush or ability == A.solarpower or ability == A.swiftswim) << k
    return draw_ability(g, i, x, allowed, weather)


@wp.func(inline=False)
def priority_item(g: Gen, i: int, x: Choice, ability: int, lead: bool, team: Team, c: Count) -> int:
    """``getPriorityItem``: -1 if it does not choose, 0 for no item"""
    name = g[0].mon[x.mon, N.species]
    speed = g[0].mon[x.mon, N.spe]
    if x.role == FAST_BULKY_SETUP and (ability == A.quarkdrive or ability == A.protosynthesis):
        return I.boosterenergy
    if name == S.lokix:
        return wp.where(x.role == FAST_ATTACKER, I.silverpowder, I.lifeorb)
    if g[0].mon[x.mon, N.item] != 0:
        if g[0].mon[x.mon, N.item_2] == 0:  # only the Arceus formes have two, and take the first
            random(g, i, 1)
        return g[0].mon[x.mon, N.item]
    if name == S.pikachu:
        return I.lightball
    if x.role == AV_PIVOT:
        return I.assaultvest
    if name == S.regieleki:
        return I.magnet
    if has_type(g, x.mon, T.normal) and knows(g, i, M.doubleedge) and knows(g, i, M.fakeout):
        return I.silkscarf
    if name == S.froslass or knows(g, i, M.populationbomb):
        return I.widelens
    if ability == A.hustle and c.setup != 0:
        if random(g, i, 2) == 0:
            return I.widelens
    if name == S.smeargle:
        return I.focussash
    if knows(g, i, M.clangoroussoul) or (name == S.toxtricity and knows(g, i, M.shiftgear)):
        return I.throatspray
    if (name == S.magearna or name == S.magearnaoriginal) and x.role == TERA_BLAST:
        return I.weaknesspolicy
    if knows(g, i, M.dragonenergy) or knows(g, i, M.lastrespects) or knows(g, i, M.waterspout):
        return I.choicescarf
    if ability == A.imposter or (name == S.magnezone and x.role == FAST_ATTACKER) or (name == S.rampardos and x.role == FAST_ATTACKER):
        return I.choicescarf
    if name == S.palkia and c.status != 0:
        return I.lustrousorb
    if knows(g, i, M.courtchange) or name == S.luvdisc or (name == S.terapagos and not knows(g, i, M.rest)):
        return I.heavydutyboots
    if ability == A.cheekpouch or ability == A.cudchew or ability == A.harvest or ability == A.ripen:
        return I.sitrusberry
    if knows(g, i, M.bellydrum) or knows(g, i, M.filletaway):
        return I.sitrusberry
    if knows(g, i, M.healingwish) or knows(g, i, M.switcheroo) or knows(g, i, M.trick):
        if speed >= 60 and speed <= 108 and x.role != WALLBREAKER and c.priority == 0:
            return I.choicescarf
        return wp.where(c.physical > c.special, I.choiceband, I.choicespecs)
    if c.status != 0 and (name == S.latias or name == S.latios):
        return I.souldew
    if name == S.scyther:
        return wp.where(lead and not knows(g, i, M.uturn), I.eviolite, I.heavydutyboots)
    if ability == A.poisonheal or ability == A.quickfeet:
        return I.toxicorb
    if g[0].mon[x.mon, N.nfe] != 0:
        return I.eviolite
    if (ability == A.guts or knows(g, i, M.facade)) and not knows(g, i, M.sleeptalk):
        return wp.where(has_type(g, x.mon, T.fire) or ability == A.toxicboost, I.toxicorb, I.flameorb)
    if ability == A.magicguard or (ability == A.sheerforce and c.sheerforce != 0):
        return I.lifeorb
    if ability == A.angershell:
        drawn = random(g, i, 4)
        return wp.where(drawn == 0, I.expertbelt, wp.where(drawn == 1, I.lumberry, wp.where(drawn == 2, I.scopelens, I.sitrusberry)))
    if c.skilllink != 0 and ability != A.skilllink and name != S.breloom:
        return I.loadeddice
    if ability == A.unburden:
        return wp.where(knows(g, i, M.closecombat) or knows(g, i, M.leafstorm), I.whiteherb, I.sitrusberry)
    if knows(g, i, M.shellsmash) and ability != A.weakarmor:
        return I.whiteherb
    if knows(g, i, M.meteorbeam) or (knows(g, i, M.electroshot) and team.rain == 0):
        return I.powerherb
    if knows(g, i, M.acrobatics) and ability != A.protosynthesis:
        return 0
    if knows(g, i, M.auroraveil) or (knows(g, i, M.lightscreen) and knows(g, i, M.reflect)):
        return I.lightclay
    if ability == A.gluttony:
        drawn = random(g, i, 5)
        return wp.where(drawn == 0, I.aguavberry, wp.where(drawn == 1, I.figyberry, wp.where(drawn == 2, I.iapapaberry,
                                                                                            wp.where(drawn == 3, I.magoberry, I.wikiberry))))
    if knows(g, i, M.rest) and not knows(g, i, M.sleeptalk):
        if name == S.giratina:
            return I.leftovers
        if ability != A.naturalcure and ability != A.shedskin:
            return I.chestoberry
    if name != S.yanmega and g[0].weak[x.mon, T.rock] >= 2:
        return I.heavydutyboots
    return -1


@wp.func(inline=False)
def other_item(g: Gen, i: int, x: Choice, ability: int, lead: bool, c: Count) -> int:
    """``getItem``"""
    name = g[0].mon[x.mon, N.species]
    speed = g[0].mon[x.mon, N.spe]
    bulk = g[0].mon[x.mon, N.hp] + g[0].mon[x.mon, N.def_] + g[0].mon[x.mon, N.spd]
    size = g[0].size[i] + 0
    slow = knows(g, i, M.flamecharge) or knows(g, i, M.rapidspin)
    scarf = x.role != WALLBREAKER and speed >= 60 and speed <= 108 and ability != A.speedboost and c.priority == 0
    if name != S.jirachi and c.physical >= size and not slow and not knows(g, i, M.dragontail) and not knows(g, i, M.fakeout):
        if not knows(g, i, M.firstimpression) and not knows(g, i, M.trailblaze):
            if scarf and (g[0].mon[x.mon, N.atk] >= 100 or ability == A.hugepower or ability == A.purepower):
                if random(g, i, 2) == 0:
                    return I.choicescarf
            return I.choiceband
    if c.special >= size or (c.special >= size - 1 and (knows(g, i, M.flipturn) or knows(g, i, M.uturn))):
        if scarf and g[0].mon[x.mon, N.spa] >= 100 and ability != A.tintedlens and not knows(g, i, M.uturn):
            if random(g, i, 2) == 0:
                return I.choicescarf
        return I.choicespecs
    if c.speedsetup != 0 and c.physicalsetup == 0 and x.role == BULKY_SETUP:
        return I.weaknesspolicy
    if c.status == 0 and x.role != FAST_ATTACKER and x.role != WALLBREAKER and x.role != TERA_BLAST:
        return I.assaultvest
    if name == S.golem:
        return wp.where(c.speedsetup != 0, I.weaknesspolicy, I.custapberry)
    if knows(g, i, M.substitute):
        return I.leftovers
    if knows(g, i, M.stickyweb) and lead and bulk <= 235:
        return I.focussash
    if g[0].weak[x.mon, T.rock] >= 1 or knows(g, i, M.chillyreception):
        return I.heavydutyboots
    if x.role == FAST_SUPPORT and not has_type(g, x.mon, T.flying) and ability != A.levitate:
        if knows(g, i, M.flipturn) or knows(g, i, M.partingshot) or knows(g, i, M.shedtail) or knows(g, i, M.teleport) or knows(g, i, M.uturn):
            return I.heavydutyboots
        if knows(g, i, M.voltswitch) or knows(g, i, M.defog) or knows(g, i, M.mortalspin) or knows(g, i, M.rapidspin):
            return I.heavydutyboots
    if knows(g, i, M.dragondance) and x.role == BULKY_SETUP:
        return I.weaknesspolicy
    if helmet(g, i, x, ability, x.role == BULKY_SUPPORT or x.role == BULKY_ATTACKER, c):
        return I.rockyhelmet
    if knows(g, i, M.outrage) and c.setup != 0:
        return I.lumberry
    if knows(g, i, M.protect) and ability != A.speedboost:
        return I.leftovers
    if x.role == FAST_SUPPORT and lead and c.recovery == 0 and c.recoil == 0 and (c.hazards != 0 or c.setup != 0) and bulk < 258:
        return I.focussash
    if c.setup == 0 and ability != A.levitate and g[0].weak[x.mon, T.ground] >= 2:
        return I.airballoon
    if x.role == BULKY_ATTACKER or x.role == BULKY_SUPPORT or x.role == BULKY_SETUP:
        return I.leftovers
    if name == S.pawmot and knows(g, i, M.nuzzle):
        return I.leppaberry
    orb = not slow and not knows(g, i, M.nuzzle)
    if x.role == FAST_SUPPORT or x.role == FAST_BULKY_SETUP:
        return wp.where(orb and c.physical + c.special > c.status, I.lifeorb, I.leftovers)
    if x.role == TERA_BLAST:
        if name == S.alcremie or name == S.bellossom or name == S.comfey or name == S.fezandipiti or name == S.florges:
            return I.leftovers
    if orb and (x.role == FAST_ATTACKER or x.role == SETUP_SWEEPER or x.role == TERA_BLAST or x.role == WALLBREAKER):
        return I.lifeorb
    return I.leftovers


@wp.func(inline=False)
def health_ev(g: Gen, i: int, x: Choice, item: int, ability: int) -> int:
    """The HP EVs that give the best number of hit points"""
    base, level = g[0].mon[x.mon, N.hp], g[0].mon[x.mon, N.level]
    rock = g[0].weak[x.mon, T.rock] + 0
    if ability == A.magicguard or item == I.heavydutyboots:
        rock = 0
    if knows(g, i, M.axekick) or knows(g, i, M.highjumpkick) or knows(g, i, M.jumpkick) or knows(g, i, M.supercellslam):
        rock = 2
    substitute = knows(g, i, M.substitute)
    halves = knows(g, i, M.bellydrum) or knows(g, i, M.filletaway) or knows(g, i, M.shedtail)
    ev = int(85)
    while ev > 1:
        hp = hit_points(base, 31, ev, level)
        if (substitute and item == I.sitrusberry) or g[0].mon[x.mon, N.species] == S.minior:
            if hp % 4 == 0:
                break
        elif halves and (item == I.sitrusberry or ability == A.gluttony):
            if hp % 2 == 0:
                break
        elif substitute and knows(g, i, M.endeavor):
            if hp % 4 > 0:
                break
        else:
            if rock <= 0 or ability == A.regenerator or item == I.leftovers or item == I.lifeorb:
                break
            if (hp % (4 // rock) == 0) == (item == I.sitrusberry):
                break
        ev -= 4
    return ev


@wp.func(inline=False)
def attacks_with_attack(g: Gen, i: int, x: Choice, ability: int) -> bool:
    """Whether a move uses the Attack stat"""
    for k in range(g[0].size[i]):
        move = g[0].moves[k, i]
        if g[0].move[move, F.fixed] != 0:
            continue
        if move == M.shellsidearm:
            return True
        if move == M.terablast:
            if g[0].mon[x.mon, N.species] == S.porygon2 or ability == A.contrary or ability == A.defiant or knows(g, i, M.shiftgear):
                return True
            if g[0].mon[x.mon, N.atk] > g[0].mon[x.mon, N.spa]:
                return True
        if g[0].move[move, F.category] == PHYSICAL and move != M.bodypress and move != M.foulplay:
            return True
    return False


@wp.func(inline=False)
def random_set(g: Gen, b: Batch, i: int, s: int, slot: int, mon: int, lead: bool, team: Team) -> Choice:
    """``randomSet``, written to the battle's team"""
    forme = draw_forme(g, i, mon)
    allowed = int(0)
    for k in range(g[0].mon[mon, N.sets]):
        one = g[0].mon[mon, N.first_set] + k
        role = g[0].sets[one, X.role]
        paradox = bool(False)
        for m in range(g[0].sets[one, X.abilities]):
            paradox = paradox or g[0].set_abilities[one, m] == A.protosynthesis or g[0].set_abilities[one, m] == A.quarkdrive
        if not (lead and paradox and role == FAST_BULKY_SETUP) and not (team.special != 0 and role == TERA_BLAST):
            allowed += 1 << k
    x = begin_set(g, i, mon, allowed)
    moveset(g, i, team, x)
    c = count(g, i, x)
    ability = choose_ability(g, i, x, team, c)
    item = priority_item(g, i, x, ability, lead, team, c)
    if item < 0:
        item = other_item(g, i, x, ability, lead, c)
    iv = Stats(31, 31, 31, 31, 31, 31)
    ev = Stats(85, 85, 85, 85, 85, 85)
    ev[0] = health_ev(g, i, x, item, ability)
    if not attacks_with_attack(g, i, x, ability) and not knows(g, i, M.transform):
        iv[1] = 0
        ev[1] = 0
    if knows(g, i, M.gyroball) or knows(g, i, M.trickroom):
        iv[5] = 0
        ev[5] = 0
    shuffle(g, i)
    write_set(g, b, i, s, slot, x, forme, item, ability, iv, ev)
    return x


@wp.func(inline=False)
def track(g: Gen, i: int, x: Choice, ability: int, before: Team) -> Team:
    """What the team has with the set just made"""
    team = before
    name = g[0].mon[x.mon, N.species]
    team.rain = wp.max(team.rain, int(ability == A.drizzle or knows(g, i, M.raindance)))
    team.sun = wp.max(team.sun, int(ability == A.drought or ability == A.orichalcumpulse or knows(g, i, M.sunnyday)))
    team.sand = wp.max(team.sand, int(ability == A.sandstream))
    team.snow = wp.max(team.snow, int(ability == A.snowwarning or knows(g, i, M.snowscape) or knows(g, i, M.chillyreception)))
    team.status_cure = wp.max(team.status_cure, int(knows(g, i, M.healbell)))
    team.spikes += int(knows(g, i, M.spikes) or knows(g, i, M.ceaselessedge))
    team.toxic_spikes = wp.max(team.toxic_spikes, int(ability == A.toxicdebris or knows(g, i, M.toxicspikes)))
    team.stealth_rock = wp.max(team.stealth_rock, int(knows(g, i, M.stealthrock) or knows(g, i, M.stoneaxe)))
    team.sticky_web = wp.max(team.sticky_web, int(knows(g, i, M.stickyweb)))
    team.defog = wp.max(team.defog, int(knows(g, i, M.defog)))
    team.rapid_spin = wp.max(team.rapid_spin, int(knows(g, i, M.rapidspin) or knows(g, i, M.mortalspin)))
    team.screens = wp.max(team.screens, int(knows(g, i, M.auroraveil) or (knows(g, i, M.reflect) and knows(g, i, M.lightscreen))))
    team.special = wp.max(team.special, int(x.role == TERA_BLAST or name == S.ogerpon or name == S.ogerponhearthflame or name == S.terapagos))
    return team


@wp.func(inline=False)
def random_team(g: Gen, b: Batch, i: int, s: int):
    """``randomTeam``"""
    random(g, i, g[0].monotypes)  # the type of a Monotype team
    left = int(g[0].start.shape[0])
    for k in range(left):
        g[0].bag[k, i] = wp.int16(g[0].start[k])
    team = Team()
    size = int(0)
    led = int(0)  # whether the team has its lead
    chosen = Slots()
    dry = Slots()
    g[0].failed[i] = 0
    while left > 0 and size < TEAM and g[0].failed[i] == 0:
        base = draw_base(g, i, left)
        left -= 1
        mon = g[0].members[g[0].bases[base, 0] + random(g, i, g[0].bases[base, 1])]
        name = g[0].mon[mon, N.species]
        if on_team(g, base, chosen, size):
            continue
        if team.special != 0 and (name == S.ogerpon or name == S.ogerponhearthflame or name == S.terapagos):
            continue
        if size >= TEAM - 1 and (name == S.zoroark or name == S.zoroarkhisui):
            continue
        if not fits(g, mon, chosen, dry, size, 2):
            continue
        lead = led == 0
        if name == S.zacian or name == S.zaciancrowned or name == S.zamazenta or name == S.zamazentacrowned:
            if lead and size == TEAM - 1:
                continue
            lead = False
        slot = size + 1 - led  # the lead goes before those already there
        if lead:
            slot = 0
            led = 1
        x = random_set(g, b, i, s, slot, mon, lead, team)
        ability = b[0].start_ability[s, slot, i]
        chosen[size] = mon
        dry[size] = dries(g, mon, ability)
        size += 1
        team = track(g, i, x, ability, team)
    if size < TEAM:
        g[0].failed[i] = 1
    b[0].size[s, i] = size


@wp.kernel
def generate(g: Gen, b: Batch, side: int, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        random_team(g, b, i, side)


def build(engine, seeds) -> Generator:
    return prepare(engine, seeds, recovery=RECOVERY, setup=SETUP, speed_setup=SPEED_SETUP, pairs=PAIRS, rules=RULES, clashes=CLASHES)
