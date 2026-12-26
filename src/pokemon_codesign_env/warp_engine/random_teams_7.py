"""Showdown's generator of random teams for Gen 7 singles (data/random-battles/gen7/teams.ts) as a kernel. See ``random_teams_common``."""

import warp as wp

from .random_teams_common import (AV_PIVOT, BEST_BOOSTING, BULKY_ATTACKER, BULKY_SETUP, BULKY_SUPPORT, FAST_ATTACKER, FAST_SUPPORT, HEALING,
                                  HIDDEN_FLYING, PRIORITY, SETUP_SWEEPER, STAB, STALLER, WALLBREAKER, Z_MOVE, Choice, Count, Gen, Generator, N, Slots,
                                  Stats, T, Team, X, add, add_all, add_attacks, add_own_type, add_rest, begin_set, count, count_type, draw_ability,
                                  draw_base, draw_forme, draw_member, dries, enforce, fill_bag, fits, gather, has_trait, has_type, health_ev, helmet,
                                  hidden_power, knows, nihilego_ev, offers, on_team, prepare, random, shuffle, take, track, want, write_set)
from .state import TEAM, Batch
from .tables import A, I, M, S

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})

# The lists of the original
RECOVERY = "healorder milkdrink moonlight morningsun recover recycle roost shoreup slackoff softboiled strengthsap synthesis"
PHYSICAL_SETUP = "bellydrum bulkup coil curse dragondance honeclaws howl meditate poweruppunch screech swordsdance"
SPECIAL_SETUP = "calmmind chargebeam geomancy nastyplot quiverdance tailglow"
SPEED_SETUP = "agility autotomize flamecharge rockpolish"
SETUP = ("acidarmor agility autotomize bellydrum bulkup calmmind celebrate coil conversion curse dragondance electricterrain flamecharge focusenergy "
         "geomancy growth happyhour holdhands honeclaws howl irondefense meditate nastyplot poweruppunch quiverdance raindance rockpolish "
         "shellsmash shiftgear swordsdance tailglow workup")
HAZARDS = "spikes stealthrock stickyweb toxicspikes"
PIVOTS = "partingshot uturn voltswitch"
STATUS_INFLICTING = "nuzzle thunderwave toxic willowisp yawn"
PAIRS = ("lightscreen reflect", "sleeptalk rest", "protect wish", "spikyshield wish", "leechseed substitute", "perishsong protect",
         "solarbeam sunnyday")
RULES = (
    ("status", "healingwish memento switcheroo trick"), (PIVOTS, PIVOTS), (SETUP, PIVOTS), (SETUP, HAZARDS),
    (SETUP, "defog dragontail haze healbell nuzzle pursuit rapidspin toxic"), (PHYSICAL_SETUP, PHYSICAL_SETUP), (SPEED_SETUP, "quickattack"),
    ("defog", HAZARDS), ("fakeout uturn", "switcheroo trick"), ("substitute", PIVOTS), ("leechseed", "dragontail"), ("rest", "substitute"),
    (PHYSICAL_SETUP, "dracometeor"), (SPECIAL_SETUP, "knockoff"),
    ("psychic", "psyshock"), ("scald surf", "hydropump originpulse waterpulse"), ("return", "bodyslam doubleedge"),
    ("fierydance firelash lavaplume", "fireblast magmastorm"), ("flamethrower flareblitz", "fireblast overheat"), ("hornleech", "woodhammer"),
    ("gigadrain leafstorm", "energyball leafstorm petaldance powerwhip"), ("wildcharge", "thunderbolt"), ("gunkshot sludgewave", "poisonjab"),
    ("drainpunch focusblast", "closecombat highjumpkick superpower"), ("dracometeor", "dragonpulse"), ("dragonclaw", "outrage"),
    ("knockoff", "darkestlariat darkpulse foulplay"),
    ("toxic", "toxicspikes"), ("taunt", "disable"), ("defog", "leechseed substitute"),
    ("moonlight", "rockpolish"), ("nuzzle", "whirlwind"), ("copycat", "uturn"), ("switcheroo", "suckerpunch"), ("bodyslam", "healingwish"),
    ("roar protect", "metalburst protect"),
    ("knockoff", "pursuit suckerpunch", lambda s: "Dark" not in s.kinds, "Dark"),
    (STATUS_INFLICTING, STATUS_INFLICTING, lambda s: "prankster" not in s.traits and s.role != "Staller"),
    ("protect", "swordsdance", lambda s: "guts" in s.traits), ("shadowball", "recover", lambda s: s.id == "porygonz"))
WEB_SETTERS = "ariados shuckle smeargle masquerain kricketune leavanny galvantula ribombee araquanid"
SCREEN_SETTERS = "meowstic carbink electrode ninetalesalola"
CLASHES = (("blissey", "chansey"), ("illumise", "volbeat"), (WEB_SETTERS, WEB_SETTERS), (SCREEN_SETTERS, SCREEN_SETTERS),
           ("parasect jynx toxicroak heliolisk", "charizardmegay ninetales groudon torkoal"),
           ("shedinja", "tyranitar tyranitarmega hippowdon gigalith abomasnow abomasnowmega aurorus vanilluxe ninetalesalola"))


def filler(s) -> str:
    """The move that gives way to Stealth Rock in a set that is otherwise fixed"""
    if s.role != "Staller":
        return ""
    return "thunderwave" if s.id == "registeel" else "infestation" if s.base == "Wormadam" else ""


@wp.func(inline=False)
def needs_type(g: Gen, i: int, x: Choice, kind: int) -> bool:
    """``moveEnforcementCheckers``"""
    name = g[0].mon[x.mon, N.species]
    if kind == T.normal:
        return offers(g, i, M.boomburst) or offers(g, i, M.hypervoice)
    if kind == T.bug and (offers(g, i, M.megahorn) or offers(g, i, M.pinmissile)):
        return True
    if kind == T.ice:
        if knows(g, i, M.icebeam) and offers(g, i, M.freezedry):
            return True
        if has_trait(g, x, A.refrigerate) and offers(g, i, M.return_):
            return True
    if count_type(g, i, x, kind) != 0:
        return False
    if kind == T.bug:
        return has_trait(g, x, A.tintedlens) or has_trait(g, x, A.adaptability)
    if kind == T.flying:
        return name != S.aerodactyl and name != S.aerodactylmega and name != S.mantine and not offers(g, i, HIDDEN_FLYING)
    if kind == T.grass:
        return g[0].mon[x.mon, N.atk] >= 100 or offers(g, i, M.leafstorm)
    if kind == T.psychic:
        if has_type(g, x.mon, T.fighting) or has_type(g, x.mon, T.fairy):
            return True
        return offers(g, i, M.psychicfangs) or offers(g, i, M.calmmind)
    if kind == T.rock:
        return g[0].mon[x.mon, N.atk] >= 80
    if kind == T.steel:
        return g[0].mon[x.mon, N.atk] >= 100
    return True


@wp.func(inline=False)
def moveset(g: Gen, i: int, team: Team, x: Choice):
    """``randomMoveset``"""
    name = g[0].mon[x.mon, N.species]
    if add_all(g, i, team, x):
        return
    if g[0].mon[x.mon, N.required] >= 0:
        add(g, i, g[0].mon[x.mon, N.required], team, x)
    if has_trait(g, x, A.guts):
        want(g, i, M.facade, team, x)
    want(g, i, M.auroraveil, team, x)
    want(g, i, M.blizzard, team, x)
    want(g, i, M.seismictoss, team, x)
    want(g, i, M.spore, team, x)
    want(g, i, M.stickyweb, team, x)
    if has_trait(g, x, A.prankster):
        want(g, i, M.thunderwave, team, x)
    if name == S.kecleon:
        want(g, i, M.shadowsneak, team, x)
    if name == S.banettemega:
        want(g, i, M.destinybond, team, x)
    if x.role == BULKY_SUPPORT and team.defog == 0 and team.rapid_spin == 0:
        want(g, i, M.rapidspin, team, x)
        want(g, i, M.defog, team, x)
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
    bug = has_type(g, x.mon, T.bug)
    if add_own_type(g, i, team, x) and bug:
        want(g, i, M.uturn, team, x)
    if x.role == BULKY_SUPPORT or x.role == BULKY_ATTACKER or x.role == BULKY_SETUP or x.role == STALLER:
        enforce(g, i, HEALING, 0, team, x)
    if x.role == STALLER:
        want(g, i, M.banefulbunker, team, x)
        want(g, i, M.kingsshield, team, x)
        want(g, i, M.protect, team, x)
        want(g, i, M.spikyshield, team, x)
        want(g, i, M.toxic, team, x)
    if x.role == SETUP_SWEEPER or x.role == BULKY_SETUP or x.role == Z_MOVE:
        if not enforce(g, i, BEST_BOOSTING, 0, team, x):
            want(g, i, M.flamecharge, team, x)
    covers = x.role == FAST_ATTACKER or x.role == SETUP_SWEEPER or x.role == BULKY_ATTACKER or x.role == WALLBREAKER or x.role == Z_MOVE
    add_attacks(g, i, covers, bug and knows(g, i, M.uturn), team, x)
    add_rest(g, i, team, x)


@wp.func(inline=False)
def culled(g: Gen, i: int, x: Choice, ability: int, team: Team, c: Count) -> bool:
    """``shouldCullAbility``"""
    if ability == A.chlorophyll or ability == A.solarpower:
        return team.sun == 0
    if ability == A.hydration or ability == A.swiftswim:
        return team.rain == 0
    if ability == A.ironfist:
        return c.ironfist == 0
    if ability == A.skilllink:
        return c.skilllink == 0
    if ability == A.technician:
        return c.technician == 0
    if ability == A.overgrow:
        return count_type(g, i, x, T.grass) == 0
    if ability == A.prankster:
        return c.status == 0
    if ability == A.rockhead:
        return c.recoil == 0
    if ability == A.sandforce or ability == A.sandrush:
        return team.sand == 0
    if ability == A.slushrush:
        return team.snow == 0
    if ability == A.swarm:
        return count_type(g, i, x, T.bug) == 0
    return False


@wp.func(inline=False)
def choose_ability(g: Gen, i: int, x: Choice, team: Team, c: Count) -> int:
    """``getAbility``"""
    total = g[0].sets[x.chosen, X.abilities]
    if total <= 1:
        return g[0].set_abilities[x.chosen, 0]
    name = g[0].mon[x.mon, N.species]
    if name == S.pangoro and c.ironfist != 0:
        return A.ironfist
    if name == S.tornadus and c.status != 0:
        return A.prankster
    if name == S.marowak and c.recoil != 0:
        return A.rockhead
    if name == S.toucannon and c.skilllink != 0:
        return A.skilllink
    if name == S.golduck and team.rain != 0:
        return A.swiftswim
    if name == S.roserade and c.technician != 0:
        return A.technician
    allowed = int(0)
    weather = int(0)
    for k in range(total):
        ability = g[0].set_abilities[x.chosen, k]
        allowed += int(not culled(g, i, x, ability, team, c)) << k
        weather += int(ability == A.chlorophyll or ability == A.hydration or ability == A.sandforce or ability == A.sandrush
                       or ability == A.slushrush or ability == A.solarpower or ability == A.swiftswim) << k
    return draw_ability(g, i, x, allowed, weather)


@wp.func(inline=False)
def crystal(g: Gen, i: int, x: Choice) -> int:
    """The Z-Crystal of a Z-Move user, or 0"""
    name = g[0].mon[x.mon, N.species]
    if g[0].mon[x.mon, N.item_2] != 0:  # an Arceus forme
        return g[0].mon[x.mon, N.item_2]
    if name == S.raichualola:
        return I.aloraichiumz
    if name == S.decidueye:
        return I.decidiumz
    if name == S.incineroar:
        return I.inciniumz
    if name == S.kommoo:
        return I.kommoniumz
    if name == S.lunala:
        return I.lunaliumz
    if name == S.lycanroc or name == S.lycanrocmidnight or name == S.lycanrocdusk:
        return I.lycaniumz
    if name == S.marshadow:
        return I.marshadiumz
    if name == S.mew:
        return I.mewniumz
    if name == S.mimikyu:
        return I.mimikiumz
    if name == S.necrozmaduskmane or name == S.necrozmadawnwings:
        if knows(g, i, M.autotomize) and knows(g, i, M.sunsteelstrike):
            return I.solganiumz
        return wp.where(knows(g, i, M.autotomize) and knows(g, i, M.moongeistbeam), I.lunaliumz, I.ultranecroziumz)
    if x.kind >= 0:
        return g[0].type_crystals[x.kind]
    return 0


@wp.func(inline=False)
def priority_item(g: Gen, i: int, x: Choice, ability: int, c: Count) -> int:
    """``getPriorityItem``: -1 if it does not choose, 0 for no item"""
    name = g[0].mon[x.mon, N.species]
    speed = g[0].mon[x.mon, N.spe]
    if x.role == Z_MOVE:
        item = crystal(g, i, x)
        if item != 0:
            return item
    if g[0].mon[x.mon, N.item] != 0:
        if g[0].mon[x.mon, N.item_2] == 0:  # only the Arceus formes have two, and take the first
            random(g, i, 1)
        return g[0].mon[x.mon, N.item]
    if x.role == AV_PIVOT:
        return I.assaultvest
    if name == S.farfetchd:
        return I.stick
    if name == S.marowak or name == S.marowakalola:
        return I.thickclub
    if name == S.pikachu:
        return I.lightball
    if name == S.shedinja or name == S.smeargle:
        return I.focussash
    if name == S.unfezant or knows(g, i, M.focusenergy):
        return I.scopelens
    if name == S.wobbuffet:
        return I.custapberry
    if name == S.shuckle:
        return I.mentalherb
    if name == S.honchkrow:
        return I.lifeorb
    if ability == A.harvest or ability == A.cheekpouch or (ability == A.emergencyexit and c.status != 0):
        return I.sitrusberry
    if name == S.ditto:
        return I.choicescarf
    if ability == A.poisonheal:
        return I.toxicorb
    if ability == A.speedboost:
        return I.lifeorb
    if g[0].mon[x.mon, N.nfe] != 0:
        return wp.where(name == S.scyther and x.role == FAST_ATTACKER, I.choiceband, I.eviolite)
    if knows(g, i, M.healingwish) or knows(g, i, M.memento) or knows(g, i, M.switcheroo) or knows(g, i, M.trick):
        if speed >= 60 and speed <= 108 and x.role != WALLBREAKER:
            return I.choicescarf
        return wp.where(c.physical > c.special, I.choiceband, I.choicespecs)
    if knows(g, i, M.bellydrum) or knows(g, i, M.recycle):
        if ability == A.gluttony:
            drawn = random(g, i, 5)
            return wp.where(drawn == 0, I.aguavberry, wp.where(drawn == 1, I.figyberry, wp.where(drawn == 2, I.iapapaberry,
                                                                                                wp.where(drawn == 3, I.magoberry, I.wikiberry))))
        return I.sitrusberry
    if knows(g, i, M.waterspout):
        return I.choicescarf
    if knows(g, i, M.geomancy) or knows(g, i, M.skyattack):
        return I.powerherb
    if knows(g, i, M.shellsmash):
        return wp.where(ability == A.solidrock and c.priority != 0, I.weaknesspolicy, I.whiteherb)
    if (ability == A.guts or knows(g, i, M.facade)) and not knows(g, i, M.sleeptalk) and name != S.stoutland:
        return wp.where(has_type(g, x.mon, T.fire) or ability == A.quickfeet or ability == A.toxicboost, I.toxicorb, I.flameorb)
    if ability == A.magicguard:
        return wp.where(knows(g, i, M.counter), I.focussash, I.lifeorb)
    if name == S.rampardos and x.role == FAST_ATTACKER:
        return I.choicescarf
    if ability == A.sheerforce and c.sheerforce != 0:
        return I.lifeorb
    if ability == A.unburden:
        return wp.where(knows(g, i, M.closecombat), I.whiteherb, I.sitrusberry)
    if knows(g, i, M.acrobatics):
        return 0
    if knows(g, i, M.auroraveil) or (knows(g, i, M.lightscreen) and knows(g, i, M.reflect)):
        return I.lightclay
    if knows(g, i, M.rest) and not knows(g, i, M.sleeptalk):
        if ability != A.hydration and ability != A.naturalcure and ability != A.shedskin:
            return I.chestoberry
    if x.role == STALLER:
        return I.leftovers
    return -1


@wp.func(inline=False)
def other_item(g: Gen, i: int, x: Choice, ability: int, lead: bool, c: Count) -> int:
    """``getItem``"""
    name = g[0].mon[x.mon, N.species]
    speed = g[0].mon[x.mon, N.spe]
    bulk = g[0].mon[x.mon, N.hp] + g[0].mon[x.mon, N.def_] + g[0].mon[x.mon, N.spd]
    pivots = knows(g, i, M.uturn) or knows(g, i, M.voltswitch)
    spins = knows(g, i, M.rapidspin)
    scarf = x.role != WALLBREAKER and speed >= 60 and speed <= 109 and c.priority == 0 and not knows(g, i, M.pursuit)
    if knows(g, i, M.pursuit) and knows(g, i, M.suckerpunch) and count_type(g, i, x, T.dark) != 0 and g[0].mon[x.mon, N.wants_priority] == 0:
        return I.blackglasses
    if c.special == 4:
        if scarf and g[0].mon[x.mon, N.spa] >= 90:
            if random(g, i, 2) == 0:
                return I.choicescarf
        return I.choicespecs
    if c.special == 3 and knows(g, i, M.uturn):
        return I.choicespecs
    if c.physical == 4 and name != S.jirachi and not spins and not knows(g, i, M.dragontail) and not knows(g, i, M.fakeout):
        if not knows(g, i, M.flamecharge) and not knows(g, i, M.nuzzle):
            if scarf and (g[0].mon[x.mon, N.atk] >= 100 or ability == A.purepower or ability == A.hugepower):
                if random(g, i, 2) == 0:
                    return I.choicescarf
            return I.choiceband
    if ability == A.sturdy and knows(g, i, M.explosion) and c.speedsetup == 0:
        return I.custapberry
    if has_type(g, x.mon, T.normal) and knows(g, i, M.fakeout) and count_type(g, i, x, T.normal) != 0:
        return I.silkscarf
    if name == S.latias or name == S.latios:
        return I.souldew
    if x.role == BULKY_SETUP and (c.speedsetup != 0 or knows(g, i, M.shiftgear)) and not knows(g, i, M.swordsdance):
        return I.weaknesspolicy
    if name == S.palkia:
        return I.lustrousorb
    if name == S.archeops:
        return I.expertbelt
    if c.status == 0 and (x.role == FAST_SUPPORT or x.role == BULKY_SUPPORT or x.role == BULKY_ATTACKER or spins):
        return I.assaultvest
    if knows(g, i, M.outrage) and c.setup != 0:
        return I.lumberry
    if helmet(g, i, x, ability, name != S.hooh, c):
        return I.rockyhelmet
    if knows(g, i, M.kingsshield) or knows(g, i, M.protect) or knows(g, i, M.spikyshield) or knows(g, i, M.substitute):
        return I.leftovers
    if (x.role == FAST_SUPPORT or knows(g, i, M.stickyweb)) and lead and bulk < 255 and c.recovery == 0 and (c.hazards != 0 or c.setup != 0):
        if c.recoil == 0 or ability == A.rockhead:
            return I.focussash
    frail = g[0].weak[x.mon, T.rock] >= 2
    if x.role == FAST_SUPPORT:
        orb = c.physical + c.special >= 3 and not knows(g, i, M.nuzzle) and not spins and not pivots and not frail
        return wp.where(orb, I.lifeorb, I.leftovers)
    if c.status == 0:
        return wp.where(pivots and count_type(g, i, x, T.dragon) == 0 and count_type(g, i, x, T.normal) == 0, I.expertbelt, I.lifeorb)
    if (x.role == FAST_ATTACKER or x.role == SETUP_SWEEPER or x.role == WALLBREAKER) and (not frail or name == S.ninjask):
        if ability != A.sturdy:
            return I.lifeorb
    return I.leftovers


@wp.func(inline=False)
def random_set(g: Gen, b: Batch, i: int, s: int, slot: int, mon: int, lead: bool, team: Team) -> Choice:
    """``randomSet``, written to the battle's team"""
    forme = draw_forme(g, i, mon)
    level = g[0].mon[mon, N.level]
    users = int(0)  # sets for a Z-Move, if the team has none yet
    allowed = int(0)
    for k in range(g[0].mon[mon, N.sets]):
        users += int(team.special == 0 and g[0].sets[g[0].mon[mon, N.first_set] + k, X.role] == Z_MOVE)
    for k in range(g[0].mon[mon, N.sets]):
        role = g[0].sets[g[0].mon[mon, N.first_set] + k, X.role]
        if not (team.special != 0 and role == Z_MOVE) and not (users > 0 and (role == SETUP_SWEEPER or role == BULKY_SETUP)):
            allowed += 1 << k
    x = begin_set(g, i, mon, allowed)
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
    if (c.physical == 0 or (c.physical <= 1 and (knows(g, i, M.foulplay) or knows(g, i, M.rapidspin)))) and not knows(g, i, M.copycat):
        if not knows(g, i, M.transform):
            iv[1] = 0
            ev[1] = 0
    if ability == A.beastboost and c.special == 0:
        iv[3] = 0
        ev[3] = 0
    hidden = hidden_power(g, i)
    kind = wp.where(g[0].mon[mon, N.species] == S.ditto, T.ice, hidden)  # Ditto gets the IVs to copy Hidden Power Ice
    if kind >= 0 and level < 100:
        for stat in range(6):
            iv[stat] = wp.where(iv[1] == 0, g[0].zero_attack_ivs[kind, stat], g[0].hidden_ivs[kind, stat])
    rock = g[0].weak[mon, T.rock] + 0
    if ability == A.magicguard:
        rock = 0
    ev[0] = health_ev(g, i, x, item, ability, iv[0], rock)
    if g[0].mon[mon, N.species] == S.nihilego:
        ev[4] = nihilego_ev(g, mon, iv, ev[3])
    if knows(g, i, M.gyroball) or knows(g, i, M.metalburst) or knows(g, i, M.trickroom):
        iv[5] = wp.where(hidden >= 0 and level < 100, iv[5] - 30, 0)
        ev[5] = 0
    shuffle(g, i)
    if g[0].mon[mon, N.species] == S.porygonz and x.role == Z_MOVE:
        lead_with(g, i, wp.where(knows(g, i, M.shadowball), M.shadowball, M.thunderbolt))
    write_set(g, b, i, s, slot, x, forme, item, ability, iv, ev)
    return x


@wp.func(inline=False)
def lead_with(g: Gen, i: int, move: int):
    """Take a move out of its place, which the last move fills, and put it first"""
    last = g[0].size[i] - 1
    for k in range(last):
        if g[0].moves[k, i] == move:
            g[0].moves[k, i] = g[0].moves[last, i] + 0
    for k in range(last):
        g[0].moves[last - k, i] = g[0].moves[last - k - 1, i] + 0
    g[0].moves[0, i] = move


@wp.func(inline=False)
def random_team(g: Gen, b: Batch, i: int, s: int):
    """``randomTeam``. Each set goes before those made earlier, so the last one is the lead."""
    random(g, i, g[0].monotypes)  # the type of a Monotype team
    team = Team()
    size = int(0)
    has_mega = bool(False)
    chosen = Slots()
    names = Slots()
    dry = Slots()
    g[0].failed[i] = 0
    for attempt in range(2):  # the second one, for a team that is not full, drops the limits
        known = size + 0
        left = int(0)
        if size < TEAM:
            left = fill_bag(g, i, names, known)
        while left > 0 and size < TEAM and g[0].failed[i] == 0:
            base = draw_base(g, i, left)
            left -= 1
            mon = draw_member(g, i, base, has_mega, names, known)
            if on_team(g, base, chosen, size):
                continue
            if attempt == 0:
                if not fits(g, mon, chosen, dry, size, 1):
                    continue
            slot = TEAM - 1 - size
            random_set(g, b, i, s, slot, mon, size == TEAM - 1, team)
            ability = b[0].start_ability[s, slot, i]
            item = b[0].start_item[s, slot, i]
            if (g[0].crystal[item] != 0 and team.special != 0) or (ability == A.illusion and size < 1):
                continue
            chosen[size] = mon
            names[size] = b[0].start_species[s, slot, i]
            dry[size] = dries(g, mon, ability)
            size += 1
            has_mega = has_mega or g[0].mon[mon, N.mega] != 0
            team = track(g, i, wp.where(item == I.blueorb or item == I.redorb, 0, ability), team)
            team.special = wp.max(team.special, g[0].crystal[item])
    if size < TEAM:
        g[0].failed[i] = 1
    b[0].size[s, i] = size


@wp.kernel
def generate(g: Gen, b: Batch, side: int, mask: wp.array(dtype=bool)):
    i = wp.tid()
    if mask[i]:
        random_team(g, b, i, side)


def build(engine, seeds) -> Generator:
    return prepare(engine, seeds, recovery=RECOVERY, setup=SETUP, second_setup="flamecharge", pairs=PAIRS, rules=RULES, clashes=CLASHES,
                   filler=filler)
