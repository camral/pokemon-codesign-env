"""What a battle tells its players. The kernels record each message as eight integers (see ``state.say``); ``Script`` turns them into
Showdown's lines.

A message holds its kind, a Pokemon (``who``: 16 * side + 8 if it is on the field + its team-sheet slot), an effect id (``what``), another Pokemon
(``other``), a number (``value``), the Pokemon's HP and status at that moment, and the effect that caused it (``cause``).
"""

import re

from .tables import (BOOSTS, CONDITION_BASE, CONDITION_IDS, CONDITIONS, CONFUSED, DRAIN, ITEM_BASE, ITEM_IDS, MOVE_EFFECT, MOVE_IDS, RECOIL, SPECIES,
    STATUS, WEATHERS, Z_POWER, A, I, M, Tables, V)

FIELDS = ("kind", "who", "what", "other", "value", "hp", "status", "cause", "most")
LOG = 128  # the most messages between two choices

# ``{from_}`` and ``{of_}`` are left out when the message has no cause or no other Pokemon
TEXT = dict(
    none="",  # a line that was taken back
    phase="|",
    move="|move|{who}|{what}|{target}{called_by}{notes}", anim="|-anim|{who}|{what}|{target}{notes}",
    z_move="|move|{who}|Z-{what}|{target}|[anim]{what}{from_}{notes}", zpower="|-zpower|{who}", zbroken="|-zbroken|{who}",
    replaced="|-heal|{who}|{hp}|[from] move: {move}|[zeffect]", restored_z="|-clearnegativeboost|{who}|[zeffect]",
    switch="|switch|{who}|{details}|{hp}{by_}", drag="|drag|{who}|{details}|{hp}", turn="|turn|{value}", upkeep="|upkeep", win="|win|{winner}",
    tie="|tie",
    limit="|message|It is turn 1000. You have hit the turn limit!",
    warning="|bigerror|You will auto-tie if the battle doesn't end in {left} (on turn 1000).", hint="|-hint|{hint}",
    faint="|faint|{who}", damage="|-damage|{who}|{hp}{harm}", struggled="|-damage|{who}|{hp}|[from] recoil", heal="|-heal|{who}|{hp}{help}",
    wished="|-heal|{who}|{hp}|[from] move: {what}", wish="|-heal|{who}|{hp}|[from] move: Wish|[wisher] {name}",
    revived="|-heal|{who}|{hp}|[from] move: Revival Blessing", split_silent="|-sethp|{who}|{hp}|[from] move: Pain Split|[silent]",
    split="|-sethp|{who}|{hp}|[from] move: Pain Split",
    boost="|-boost|{who}|{stat}|{value}{from_}", boost_silent="|-boost|{who}|{stat}|{value}|[silent]", unboost="|-unboost|{who}|{stat}|{value}{from_}", setboost="|-setboost|{who}|atk|{value}{from_}",
    ability_boost="|-ability|{who}|{what}|boost", restored="|-clearnegativeboost|{who}|[silent]", clear="|-clearboost|{who}",
    taken="|-clearpositiveboost|{who}|{other}|{full}", clear_all="|-clearallboost",
    invert="|-invertboost|{who}{from_}", copyboost="|-copyboost|{who}|{other}{from_}", swapboost="|-swapboost|{who}|{other}{swapped}{from_}",
    status="|-status|{who}|{status}{given}", status_silent="|-status|{who}|{status}|[silent]", cured="|-curestatus|{who}|{status}|[msg]", cured_silent="|-curestatus|{who}|{status}|[silent]",
    cured_natural="|-curestatus|{who}|{status}|[from] ability: Natural Cure|[silent]", cured_move="|-curestatus|{who}|{status}{from_}",
    cureteam="|-cureteam|{who}{from_}", nightmare_end="|-end|{who}|Nightmare|[silent]",
    start="{start}", start_disable="|-start|{who}|Disable|{slot}", end="{end}", perish="|-start|{who}|perish{value}",
    perish_silent="|-start|{who}|perish3|[silent]",
    uproar_goes_on="|-start|{who}|Uproar|[upkeep]", typechange="|-start|{who}|typechange|{type}{from_}",
    type_added="|-start|{who}|typeadd|{type}{from_}", type_added_shown="|-start|{who}|typeadd|{type}|[silent]",
    types_burned="|-start|{who}|typechange|{types}{burned}", types_copied="|-start|{who}|typechange|[from] move: Reflect Type|[of] {other}",
    future="|-start|{who}|{what}", types_shown="|-start|{who}|typechange|{types}|[silent]", future_end="|-end|{who}|{full}",
    trap_end="|-end|{who}|{move}|[partiallytrapped]|[silent]",
    attract_end="|-end|{who}|move: Attract{from_}", slow_start="|-start|{who}|ability: Slow Start", slow_end="|-end|{who}|Slow Start",
    slow_silent="|-end|{who}|Slow Start|[silent]", bide_end="|-end|{who}|move: Bide",
    seed_end="|-end|{who}|Leech Seed{from_}|[of] {who}", side_tidied="|-sideend|{side}|{what}",
    swap_sides="|-swapsideconditions", quick_guarded="|-activate|{who}|Quick Guard", side_cleared="|-sideend|{side}|{what}{from_}|[of] {who}",
    side_blown="|-sideend|{side}|{what}{from_}|[of] {other}",
    spikes_absorbed="|-sideend|{side}|move: Toxic Spikes|[of] {who}", weather="|-weather|{what}{from_}{of_}",
    weather_goes_on="|-weather|{what}|[upkeep]",
    weather_end="|-weather|none", replace="|replace|{who}|{details}", illusion_end="|-end|{who}|Illusion",
    gas_end="|-end|{who}|ability: Neutralizing Gas",
    weather_refused="|-fail|{who}|{what}|[from] {sky}", weather_kept="|-ability|{who}|{what}|[from] {sky}|[fail]",
    parched="|-fail|{who}|{what}{by_}", delta="|-fieldactivate|Delta Stream", pulse="|-activate|{who}|Orichalcum Pulse|[source]",
    paradox="|-start|{who}|{paradox}{best}", paradox_end="|-end|{who}|{by_name}", paradox_silent="|-end|{who}|{by_name}|[silent]",
    mimicry="|-start|{who}|typechange|{types}|[from] ability: Mimicry", mimicry_end="|-end|{who}|typechange|[silent]",
    fail="|-fail|{who}", fail_dynamax="|-fail|{who}|Dynamax", fail_grown="|-fail|{who}|{full}|[from] Dynamax",
    torment_silent="|-end|{who}|Torment|[silent]", fail_heal="|-fail|{who}|heal", fail_status="|-fail|{who}|{status}",
    fail_awake="|-fail|{who}{from_}|[of] {who}",
    fail_substitute="|-fail|{who}|move: Substitute", fail_weak="|-fail|{who}|move: Substitute|[weak]",
    fail_move="|-fail|{who}|{full}", fail_move_weak="|-fail|{who}|{full}|[weak]", fail_forme="|-fail|{who}|{full}|[forme]",
    fail_heal_block="|-fail|{who}|move: Heal Block",
    fail_drop="|-fail|{who}|unboost{kept}{from_}|[of] {who}", fail_uproar="|-fail|{who}|slp|[from] Uproar",
    fail_own_uproar="|-fail|{who}|slp|[from] Uproar|[msg]",
    notarget="|-notarget|{who}", nothing="|-nothing", miss="|-miss|{who}|{other}", miss_plain="|-miss|{who}", sub_block="|-activate|{who}|Substitute|[block] {what}", immune="|-immune|{who}{from_}",
    immune_ohko="|-immune|{who}|[ohko]", immune_confusion="|-immune|{who}|confusion{from_}", immune_oblivious="|-immune|{who}|[from] Oblivious",
    supereffective="|-supereffective|{who}", resisted="|-resisted|{who}", crit="|-crit|{who}", ohko="|-ohko", hitcount="|-hitcount|{who}|{value}",
    cant="|cant|{who}|{reason}{using}", damp="|cant|{who}{because}|{what}|[of] {other}", prepare="|-prepare|{who}|{what}",
    prepare_early="|-prepare|{who}|{what}|[premajor]", instructed="|-singleturn|{who}|move: Instruct|[of] {other}",
    tea="|-fieldactivate|move: Teatime",
    haunted="|-activate|{who}|move: Poltergeist|{what}", prepare_at="|-prepare|{who}|{what}|{other}", sky_drop_end="|-end|{who}|Sky Drop",
    sky_drop_ends="|-end|{who}|Sky Drop|[interrupt]",
    too_heavy="|-fail|{who}|{full}|[heavy]", octolock_end="|-end|{who}|Octolock|[partiallytrapped]|[silent]",
    active="|-activate|{who}|{full}{of_}", boosted="|-activate|{who}|{full}|[fromitem]", gem="|-enditem|{who}|{what}|[from] gem",
    carded="|-enditem|{who}|{what}|[of] {other}", active_move="|-activate|{who}|{full}|{move}", consumed="|-activate|{who}|{full}|[consumed]",
    mimic="|-start|{who}|Mimic|{move}", leppa="|-activate|{who}|item: Leppa Berry|{slot}|[consumed]", spite="|-activate|{who}|{full}|{move}|{number}",
    broken="|-activate|{who}|{full}|[broken]", protected="|-activate|{who}|Protect", sub_hit="|-activate|{who}|Substitute|[damage]",
    magnitude="|-activate|{who}|move: Magnitude|{magnitude}", beat_up="|-activate|{who}|move: Beat Up|[of] {name}",
    skill_swap="|-activate|{who}|Skill Swap|||[of] {other}", block="|-block|{who}|{full}{of_}", as_one="|-ability|{who}|As One",
    mummified="|-activate|{who}|{full}|{other}|[ability] {old}", fallen="|-start|{who}|fallen{value}|[silent]",
    fallen_end="|-end|{who}|fallen{fallen}|[silent]",
    charged="|-start|{who}|Charge|{move}{from_}", start_cursed="|-start|{who}|Disable|{cursed}|[from] ability: Cursed Body|[of] {other}",
    pay_day="|-fieldactivate|move: Pay Day", perish_song="|-fieldactivate|move: Perish Song",
    ability="|-ability|{who}|{what}", new_ability="|-ability|{who}|{what}|{old}{from_}{of_}",
    used="|-enditem|{who}|{what}", eaten="|-enditem|{who}|{what}|[eat]", weakened="|-enditem|{who}|{what}|[weaken]",
    lost="|-enditem|{who}|{what}{from_}{of_}", lost_silent="|-enditem|{who}|{what}|[silent]{from_}{of_}",
    stolen="|-enditem|{who}|{what}|[from] stealeat|[move] {move}|[of] {other}", got="|-item|{who}|{what}{from_}{of_}",
    warned="|-activate|{who}|{full}|{move}|[of] {other}", frisked="|-item|{who}|{what}|[from] ability: Frisk|[of] {other}",
    frisk="|-item||{what}|[from] ability: Frisk|[of] {who}", transform="|-transform|{who}|{other}{from_}",
    forme="|-formechange|{who}|{species}|", forme_ability="|-formechange|{who}|{species}|[msg]{from_}", details="|detailschange|{who}|{details}",
    details_silent="|detailschange|{who}|{details}|[silent]", forme_msg="|-formechange|{who}|{species}|[msg]",
    forme_by="|-formechange|{who}|{species}|{from_}",
    forme_silent="|-formechange|{who}|{species}|[silent]{from_}", primal="|-primal|{who}|{what}", mega="|-mega|{who}|{species}|{stone}",
    tera="|-terastallize|{who}|{type}", pressure="|-ability|{who}|Pressure|[silent]", cant_call="|cant|{who}|nopp|{move_id}",
    clear_all_silent="|-clearallboost|[silent]", hazed="|-end|{who}|{hazed}|[silent]", bides="|-activate|{who}|Bide",
    types_taken="|-start|{who}|typechange|{types}|[from] move: Conversion|[of] {other}",
    invulnerable="|-message|The foe {name} can't be hit while invulnerable!",
    endless="|-message|This battle cannot progress. Endless Battle Clause activated!")
MODERN = dict(future="|-start|{who}|{future}", protected="|-activate|{who}|move: Protect", sub_hit="|-activate|{who}|move: Substitute|[damage]",
              skill_swap="|-activate|{who}|Skill Swap|{what}|{old}|[of] {other}")  # from Gen 5 in other words
T = type("T", (), {name: k for k, name in enumerate(TEXT)})
KINDS = list(TEXT)
STILL, MISSED, NO_TARGET, FULL_POWER, BY_TYPE, BY_CATEGORY, BY_Z = range(1, 8)  # what can be added to the line of a move, three bits each
NOTES = {STILL: "[still]", MISSED: "[miss]", NO_TARGET: "[notarget]", FULL_POWER: "[anim] Fickle Beam All Out", BY_TYPE: "[anim] {what} {type}",
         BY_CATEGORY: "[anim] {what} {category}", BY_Z: "[zeffect]"}

HINTS = ("Previously chosen switches continue in Gen 2-4 after a Pursuit target faints.", "Fake Out only works on your first turn out.",
         "In Gen 4, Fire Fang is always able to hit through Wonder Guard.",
         "In Gen 4, Intimidate does not activate if every target has a Substitute (or the Substitute was just broken by U-turn).",
         "In Gens 3-4, Knock Off only makes the target's item unusable; it cannot obtain a new item.",
         "{what} did not hit because the target is fainted.",
         "In Gen 8+, Future attacks will never resolve when used on the 255th turn or later.",
         "In Gen 7, Stockpile keeps track of how many times it successfully altered each stat individually.",
         "A Pokemon can't switch between when it runs out of HP and when it faints",
         "In Gen 8+, Wish will never resolve when used on the {what}th turn.",
         "Only a Pokemon whose form is Darkrai can use this move.",
         "First Impression only works on your first turn out.",
         "Only a Pokemon whose form is Morpeko or Morpeko-Hangry can use this move.",
         "Only a Pokemon whose form is Hoopa Unbound can use this move.",
         "Some effects can force a Pokemon to use {what} again in a row.",
         "Physical Shell Side Arm", "Special Shell Side Arm",
         "{what}'s BP doubled on grounded target.", "{what} uses Def boosts when Wonder Room is active.",
         "Normal-type moves become Electric-type after using {what}.", "Mat Block only works on your first turn out.",
         "Psychic Terrain doesn't affect airborne Pok\u00e9mon.", "Since gen 7, Dark is immune to Prankster moves.",
         "In Gen 8, Court Change Sticky Web counts as lowering your own Speed, and {what} only affects stats lowered by foes.",
         "Transform Mimicry changes you to your original un-transformed types.",
         "If Ogerpon Terastallizes into a type other than Fire, Grass, Rock, or Water, the game crashes.",
         "If a Terastallized Pokemon uses Roost, it remains Flying-type.", "Dynamaxed Pok\u00e9mon are immune to Destiny Bond.",
         "In Gen 3, Intimidate does not activate if every target has a Substitute.",
         "In Gen 2, Belly Drum boosts by 2 when it fails.", "In Gen 2, draining moves always miss against Substitute.",
         "In Gen 2, moves with a 100% secondary effect chance will not trigger in 1/256 uses.",
         "In Gen 2, Toxic's counter is retained through Baton Pass/Heal Bell and applies to PSN/BRN.",
         "Gen 2 Present has a glitched damage calculation using the secondary types of the Pokemon for the Attacker's Level and Defender's Defense.",
         "In Gen 2, a stat will roll over to a small number if it is larger than 1024.",
         "In Gen 1, if a Pok\u00e9mon is forced to use a move with 0 PP, the move will underflow to have 63 PP.",
         "In Gen 1, if a Pok\u00e9mon spends a turn partially trapped and switches to a Pok\u00e9mon that is asleep, "
         "the sleep counter will not decrease until you select a move with a different Pok\u00e9mon.",
         "In Gen 1, when Haze cures the sleep/freeze status of a Pok\u00e9mon during a multi-turn move, that Pok\u00e9mon will become soft-locked.",
         "In Gen 1, when Haze cures the sleep/freeze status of a Pok\u00e9mon during Bide, the move execution will never resolve.",
         "Desync Clause Mod activated!",
         "In Gen 1, if both players would see the same Pok\u00e9mon using different moves, "
         "the Pokemon defaults to the move shown from the perspective of the player controlling that Pok\u00e9mon.",
         "In Gen 1, if a Pok\u00e9mon is thawed from freeze and no move has been selected yet, "
         "the Pok\u00e9mon will use a move with Fissure's animation, 102 base power, ??? type, Special category, and around 31.6% accuracy.",
         "In Gen 1, using {what} causes the target to build Rage, even if it misses or fails",
         "In Gen 1, moves with 100% accuracy can still miss 1/256 of the time.",
         "In Gen 1, the user of {what} will not take damage if it breaks a Substitute.",
         "In Gen 1, if a Pok\u00e9mon that has just used Hyper Beam and has yet to recharge is targeted with a sleep inducing move, "
         "any other status it may already have will be ignored and sleep will be induced regardless.",
         "In Gen 1, a stat will roll over to a small number if it is larger than 1024.",
         "Pokemon Showdown avoids division by zero by rounding defense up to 1. In game, the battle would have crashed.",
         "In Gen 1, boosting a stat at 999 will apply a -1 drop afterwards, and the stat remains at 999.",
         "In Gen 1, dropping a stat at 1 will apply a +1 boost afterwards, and the stat remains at 1.",
         "In Gen 1, Toxic's counter is retained after Rest and applies to PSN/BRN.",
         "In Gen 1, when a Dig/Fly user is fully paralyzed while semi-invulnerable, "
         "it will remain semi-invulnerable until it switches out or fully executes Dig/Fly",
         "In Gen 1, partial trapping moves negate the recharge turn of Hyper Beam, even if they miss.",
         "In Gen 1, if Counter is used against a target that switched in and spent the turn sleeping, from the Counter user's perspective, "
         "it will fail if the move in the target's first slot is also Counter.",
         "In Gen 1, from the Counter user's perspective, Counter uses the last announced move by the target's team to determine if it will succeed.",
         "In Gen 1, Leech Seed's damage is affected by Toxic's counter.",
         "In Gen 1, Leech Seed recovery is not limited by the remaining HP of the seeded Pokemon.",
         "In Gen 1, if a Pok\u00e9mon at level 0, 1 or 171 uses Psywave, the game softlocks.",
         "In Gen 1, recovery moves fail if (user's maximum HP - user's current HP + 1) is divisible by 256, "
         "unless the current hp is also divisible by 256.",
         "In Gen 1, moves that inflict confusion as a secondary effect can confuse targets with a Substitute, "
         "as long as the move does not break the Substitute.",
         "In Gen 1, if a Pokemon with a Substitute hurts itself due to confusion or Jump Kick/Hi Jump Kick recoil and the target"
         " has a Substitute, the target's Substitute takes the damage.",
         "In Gen 1, if a Pokemon with a Substitute hurts itself due to confusion or Jump Kick/Hi Jump Kick recoil and the target"
         " does not have a Substitute there is no damage dealt.")
HINT = type("HINT", (), {name: k for k, name in enumerate(("pursuit", "fakeout", "firefang", "intimidate", "knockoff", "future", "overflow",
    "stockpile", "leaving", "wish", "darkvoid",
                                                                     "impression", "morpeko", "hoopa", "again", "physical", "special", "doubled",
                                                                     "room", "deluge", "matblock", "airborne", "prankster", "webbed", "mimicry",
                                                                     "ogerpon", "roost", "bond", "doll", "drum",
                                                                     "drain", "unlucky", "toxic", "present", "rollover",
    "underflow", "sleep_waits", "soft_locked", "bide_locked", "desync", "desync_shown", "no_move", "raged", "unlucky_1", "doll_saved", "slept",
    "rollover_1", "crash", "highest", "lowest", "toxic_1", "still_away", "no_recharge", "counter_first", "counter_view", "seed_toxic", "seed_full",
    "psywave", "recovery", "doll_confused", "foe_doll", "own_doll"))})

# How conditions begin and end, for those that say so
_BEGINS = dict(whitemist="Mist", aquaring="Aqua Ring", bide="move: Bide", charge="Charge", disable="Disable", dynamax="Dynamax|{gigantamax}", embargo="Embargo",
    encore="Encore", gmaxchistrike="move: G-Max Chi Strike",
               flashfire="ability: Flash Fire", focusenergy="move: Focus Energy{hushed}", foresight="Foresight", healblock="move: Heal Block",
               imprison="move: Imprison", ingrain="move: Ingrain", leechseed="move: Leech Seed", magnetrise="Magnet Rise", miracleeye="Miracle Eye",
               mudsport="Mud Sport", nightmare="Nightmare", powertrick="Power Trick", stockpile="stockpile{value}", substitute="Substitute{shed}",
               taunt="move: Taunt", torment="Torment", uproar="Uproar", watersport="move: Water Sport", attract="Attract{from_}{of_}",
               confusion="confusion{fatigue}", autotomize="Autotomize", laserfocus="move: Laser Focus{hushed}", noretreat="move: No Retreat",
               octolock="move: Octolock|[of] {other}", saltcure="Salt Cure", smackdown="Smack Down", syrupbomb="Syrup Bomb", tarshot="Tar Shot",
               telekinesis="Telekinesis", throatchop="Throat Chop|[silent]", curse="Curse|[of] {other}", yawn="move: Yawn|[of] {other}")
_SIDES = dict(auroraveil="move: Aurora Veil", lightscreen="move: Light Screen", luckychant="move: Lucky Chant", mist="Mist", reflect="Reflect",
    safeguard="Safeguard",
              tailwind="move: Tailwind", gmaxcannonade="G-Max Cannonade", gmaxvinelash="G-Max Vine Lash", gmaxvolcalith="G-Max Volcalith",
              gmaxwildfire="G-Max Wildfire")
STARTS = {name: "|-start|{who}|" + text for name, text in _BEGINS.items()} | {name: "|-sidestart|{side}|" + text for name, text in _SIDES.items()}
STARTS |= {name: "|-singleturn|{who}|" + text for name, text in dict(endure="move: Endure", focuspunch="move: Focus Punch",
    beakblast="move: Beak Blast",
                                                                     shelltrap="move: Shell Trap", protect="Protect",
                                                                     banefulbunker="move: Protect", burningbulwark="move: Protect",
                                                                     spikyshield="move: Protect",
                                                                     kingsshield="Protect", maxguard="Max Guard", obstruct="Protect",
                                                                     silktrap="Protect",
                                                                     electrify="move: Electrify", powder="Powder",
                                                                     followme="move: Follow Me|[zeffect]",
                                                                     craftyshield="Crafty Shield", matblock="Mat Block", quickguard="Quick Guard",
                                                                     wideguard="Wide Guard",
                                                                     magiccoat="move: Magic Coat", roost="move: Roost", snatch="Snatch").items()}
STARTS |= {name: "|-singlemove|{who}|" + text for name, text in dict(destinybond="Destiny Bond", glaiverush="Glaive Rush|[silent]", grudge="Grudge",
    rage="Rage").items()}
STARTS |= dict(gastroacid="|-endability|{who}", mustrecharge="|-mustrecharge|{who}", trapped="|-activate|{who}|trapped",
               partiallytrapped="|-activate|{who}|move: {move}|[of] {other}", spikes="|-sidestart|{side}|Spikes",
               stickyweb="|-sidestart|{side}|move: Sticky Web", iondeluge="|-fieldactivate|move: Ion Deluge",
               fairylock="|-fieldactivate|move: Fairy Lock",
               magicroom="|-fieldstart|move: Magic Room|[of] {other}", wonderroom="|-fieldstart|move: Wonder Room|[of] {other}",
               **{f"{name.lower()}terrain": f"|-fieldstart|move: {name} Terrain{{from_}}{{of_}}" for name in ("Electric", "Grassy", "Misty",
               "Psychic")},
               stealthrock="|-sidestart|{side}|move: Stealth Rock", gmaxsteelsurge="|-sidestart|{side}|move: G-Max Steelsurge",
               toxicspikes="|-sidestart|{side}|move: Toxic Spikes",
               gravity="|-fieldstart|move: Gravity", mudsportfield="|-fieldstart|move: Mud Sport|[of] {other}",
               watersportfield="|-fieldstart|move: Water Sport|[of] {other}", trickroom="|-fieldstart|move: Trick Room|[of] {other}")
ENDS = {name: "|-end|{who}|" + text for name, text in dict(
    attract="Attract|[silent]", bide="move: Bide|[silent]", charge="Charge|[silent]", confusion="confusion", disable="Disable", dynamax="Dynamax",
    embargo="Embargo",
    encore="Encore", flashfire="ability: Flash Fire|[silent]", healblock="move: Heal Block", magnetrise="Magnet Rise",
    partiallytrapped="{move}|[partiallytrapped]", powertrick="Power Trick", stockpile="Stockpile", substitute="Substitute", taunt="move: Taunt",
    laserfocus="move: Laser Focus|[silent]", saltcure="Salt Cure", syrupbomb="Syrup Bomb|[silent]", telekinesis="Telekinesis",
    throatchop="Throat Chop|[silent]", torment="Torment", uproar="Uproar", yawn="move: Yawn|[silent]").items()}
ENDS |= {name: "|-sideend|{side}|" + text for name, text in _SIDES.items()}
ENDS |= dict(gravity="|-fieldend|move: Gravity", mudsportfield="|-fieldend|move: Mud Sport", watersportfield="|-fieldend|move: Water Sport",
             trickroom="|-fieldend|move: Trick Room", wonderroom="|-fieldend|move: Wonder Room", magicroom="|-fieldend|move: Magic Room|[of] {other}",
             electricterrain="|-fieldend|move: Electric Terrain", grassyterrain="|-fieldend|move: Grassy Terrain",
             mistyterrain="|-fieldend|Misty Terrain", psychicterrain="|-fieldend|move: Psychic Terrain")

# Gen 1 has these on the Pokemon, or in other words
STARTS_1 = {name: "|-start|{who}|" + text for name, text in dict(bide="Bide", reflect="Reflect", lightscreen="Light Screen").items()}
ENDS_1 = dict(bide="|-end|{who}|Bide")
HAZED = dict(disable="Disable", confusion="confusion", whitemist="Mist", focusenergy="move: Focus Energy", leechseed="move: Leech Seed",
             lightscreen="Light Screen", reflect="Reflect", residualdmg="Toxic counter")

# Why a Pokemon cannot move, by the effect that stops it, and whether the line names the move
CANT = {V.partiallytrapped: ("partiallytrapped", 0), V.par: ("par", 0), V.slp: ("slp", 0), V.frz: ("frz", 0), V.flinch: ("flinch", 0), V.throatchop: ("move: Throat Chop", 0),
    V.shelltrap: ("Shell Trap", 1), V.mustrecharge: ("recharge", 0), V.attract: ("Attract", 0),
        A.truant: ("ability: Truant", 0), V.disable: ("Disable", 1), V.gravity: ("move: Gravity", 1), V.healblock: ("move: Heal Block", 1),
        V.taunt: ("move: Taunt", 1), V.imprison: ("move: Imprison", 1), V.focuspunch: ("Focus Punch", 1), 0: ("nopp", 1)}
CRASHES = {MOVE_EFFECT + MOVE_IDS[name]: name for name in ("jumpkick", "highjumpkick", "axekick", "supercellslam", "steelbeam", "mindblown")}
_MAGNITUDE = {10: 4, 30: 5, 50: 6, 70: 7, 90: 8, 110: 9, 150: 10}
_STATUS = {number: name for name, number in STATUS.items()}
_GENDER = ("", ", M", ", F")


def details(name: str, level: int, gender: int) -> str:
    name = {"Greninja-Bond": "Greninja", "Rockruff-Dusk": "Rockruff"}.get(name, name)
    return f"{name}{'' if level == 100 else f', L{level}'}{_GENDER[gender]}"


# Species whose forme Team Preview hides
_HIDES = {5: "Arceus|Genesect|Gourgeist|Pumpkaboo|Xerneas|Silvally|Urshifu|Dudunsparce",
    8: "Arceus|Greninja|Gourgeist|Pumpkaboo|Xerneas|Silvally|Urshifu|Dudunsparce",
          9: "Greninja|Gourgeist|Pumpkaboo|Xerneas|Silvally|Urshifu|Dudunsparce"}
_HIDES |= {6: _HIDES[5], 7: _HIDES[5]}


def preview_lines(tables: Tables, teams) -> list[str]:
    """What Team Preview shows. ``teams[side][slot]`` holds the species, level, gender and item of a Pokemon."""
    lines, items = ["|clearpoke"], {number: name for name, number in ITEM_IDS.items()}
    for s, team in enumerate(teams):
        for species, level, gender, item in team:
            text = re.sub(f"({_HIDES[tables.gen]})(-[a-zA-Z?-]+)?", r"\1-*", details(tables.species[SPECIES[species]]["name"], int(level), gender))
            text = re.sub("(Zacian|Zamazenta)(?!-Crowned)", r"\1-*", text)
            if tables.gen < 8:
                text = re.sub("(Greninja)(?!-Ash)", r"\1-*", text)
            held = "" if item == 0 or tables.gen > 7 else "mail" if tables.gen == 5 and "mail" in items[item] else "item"
            lines.append(f"|poke|p{s + 1}|{text}|{held}")
    return [*lines, "|teampreview"]


class Script:
    """Writes the messages of one battle. ``facts[side, slot]`` holds the species, level, gender and shininess of a Pokemon."""

    def __init__(self, tables: Tables, facts, players=("Player 1", "Player 2")):
        self.tables, self.facts, self.players = tables, facts, players
        self.text = TEXT if tables.gen < 5 else TEXT | MODERN
        if tables.gen < 4:
            self.text = self.text | dict(spite="|-activate|{who}|{full}|{move_id}|{number}")
        if tables.gen < 3:
            self.text = self.text | dict(leppa="|-activate|{who}|item: Mystery Berry|{slot}")
        if tables.gen == 5:
            self.text = self.text | dict(sub_hit="|-activate|{who}|Substitute|[damage]")
        self.types, self.species = list(tables.type_id), [tables.species.get(name) for name in SPECIES]
        self.names = [[(self.species[mon[0]] or {}).get("baseSpecies") for mon in team] for team in facts]

    def lines(self, log) -> list[str]:
        """``log[message]`` holds the FIELDS of each message."""
        return [line for row in log if (line := self.line(*map(int, row)))]

    def line(self, kind, who, what, other, value, hp, status, cause, most) -> str:
        fields = _Fields(self, KINDS[kind], who, what, other, value, hp, status, cause, most)
        return self.text[KINDS[kind]].format_map(fields)


class _Fields(dict):
    """The parts a line can have, worked out when its template asks for them"""

    def __init__(self, script: Script, kind: str, who, what, other, value, hp, status, cause, most):
        super().__init__(value=value)
        self.script, self.tables, self.kind = script, script.tables, kind
        self.a, self.effect, self.b, self.number_, self.health, self.ill, self.reason_, self.most = who, what, other, value, hp, status, cause, most

    def __missing__(self, key: str) -> str:
        return getattr(self, "get_" + key.strip("_"))()

    def _pokemon(self, ref: int) -> str:
        side = ref >> 4 & 1
        return f"p{side + 1}{'a' if ref & 8 else ''}: {self.script.names[side][self._seen(ref)]}"

    def _seen(self, ref: int) -> int:
        """The slot of the Pokemon that a player sees: Illusion adds 32 * (1 + slot)"""
        return (ref >> 5) - 1 if ref >> 5 else ref & 7

    def _name(self, effect: int) -> str:
        return self.tables.effect_name(effect)[0]

    def _full(self, effect: int) -> str:
        return self.tables.effect_name(effect)[1]

    def get_who(self):
        return self._pokemon(self.a)

    def get_other(self):
        return self._pokemon(self.b)

    def get_target(self):
        if self.health and STILL in self._notes():
            return ""
        return "null" if self.b < 0 else self._pokemon(self.b)

    def _notes(self) -> list[int]:
        notes, left = [], self.health
        while left:
            notes.insert(0, left % 8)
            left //= 8
        return notes

    def get_notes(self):
        return "".join("|" + NOTES[note].format_map(self) for note in self._notes())

    def get_category(self):
        return ("Physical", "Special")[self.number_]

    def get_what(self):
        return self._name(self.effect)

    def get_full(self):
        return self._full(self.effect)

    def get_move(self):
        return self._name(MOVE_EFFECT + self.number_)

    def get_move_id(self):
        return list(MOVE_IDS)[self.number_]

    def get_slot(self):
        return self.get_move() + (f" {self.script.types[self.b]}" if self.b >= 0 else "")

    def get_cursed(self):
        return self.get_move() + (f" {self.script.types[self.reason_ - 1]}" if self.reason_ else "")

    def get_fallen(self):
        return str(self.number_) if self.number_ else "undefined"

    def get_from(self):
        if self.reason_ == Z_POWER:
            return "|[zeffect]"
        return f"|[from] {self._full(self.reason_)}" if self.reason_ else ""

    def get_called_by(self):
        return self.get_by() if self.tables.gen < 4 and self.reason_ >= MOVE_EFFECT else self.get_from()

    def get_because(self):
        return f"|{self._full(self.reason_)}"

    def get_by(self):
        return f"|[from] {self._name(self.reason_)}" if self.reason_ else ""

    def get_of(self):
        return f"|[of] {self._pokemon(self.b)}" if self.b >= 0 else ""

    def get_side(self):
        return f"p{(self.a >> 4 & 1) + 1}: {self.script.players[self.a >> 4 & 1]}"

    def get_winner(self):
        return self.script.players[self.number_]

    def get_left(self):
        return "1 turn" if self.number_ == 1 else f"{self.number_} turns"

    def get_hint(self):
        what = self.effect if self.number_ == HINT.wish else self._name(self.effect) if self.effect else ""
        return HINTS[self.number_].format(what=what)

    def get_hp(self):
        if self.health == 0:
            return "0 fnt"
        ill = _STATUS[self.ill]
        return f"{self.health}/{self.most}{' ' + ill if ill else ''}"

    def get_future(self):
        return self.get_what() if self.effect == MOVE_EFFECT + M.doomdesire else self.get_full()

    def get_hushed(self):
        if self.reason_ == Z_POWER:
            return "|[zeffect]"
        return "|[silent]" if self.reason_ in (MOVE_EFFECT + M.psychup, MOVE_EFFECT + M.transform) else ""

    def get_gigantamax(self):
        return "Gmax" if self.number_ else ""

    def get_harm(self):
        if self.tables.gen > 4 and self.b < 0 and self.effect in CRASHES:
            return "|[from] " + CRASHES[self.effect]  # Showdown looks up a condition in vain
        if self.effect == 0 or self.effect >= MOVE_EFFECT:
            return ""
        if self.effect == V.powder:
            return "|[silent]"
        if self.effect == A.disguise:
            totem = self.script.species[self.script.facts[self.a >> 4 & 1, self.a & 7][0]]["name"].endswith("Totem")
            return f"|[from] pokemon: Mimikyu-Busted{'-Totem' if totem else ''}"
        if self.effect == V.partiallytrapped:
            return f"|[from] move: {self.get_move()}|[partiallytrapped]"
        text = {CONFUSED: "confusion", RECOIL: "Recoil", V.tox: "psn"}.get(self.effect) or self._full(self.effect)
        return f"|[from] {text}{self.get_of()}"

    def get_help(self):
        if self.effect == V.leechseed or self.effect == MOVE_EFFECT + M.rest:
            return "|[silent]"
        if self.effect == Z_POWER:
            return "|[zeffect]"
        if self.effect >= MOVE_EFFECT:
            return ""
        return f"|[from] {'drain' if self.effect == DRAIN else self._full(self.effect)}{self.get_of()}"

    def get_name(self):
        return self.script.names[self.b >> 4 & 1][self.b & 7]

    def get_stat(self):
        return BOOSTS[self.effect]

    def get_swapped(self):
        return {MOVE_EFFECT + M.guardswap: "|def, spd", MOVE_EFFECT + M.powerswap: "|atk, spa"}.get(self.reason_, "")

    def get_status(self):
        return _STATUS[self.ill]

    def get_given(self):
        """The cause of a status, which Showdown names only for some"""
        cause, new = self.reason_, _STATUS[self.ill]
        if self.tables.gen > 4 and cause == A.synchronize:
            return ""
        if new == "slp" and (self.tables.gen < 5 or cause >= MOVE_EFFECT):
            return self.get_from() if cause >= MOVE_EFFECT else ""
        if 0 < cause < ITEM_BASE:
            return self.get_from() + self.get_of()
        return self.get_from() if (cause, new) in ((I.flameorb, "brn"), (I.toxicorb, "tox")) else ""

    def _condition(self, texts):
        return texts[next(name for name, number in CONDITION_IDS.items() if number == self.effect)].format_map(self)

    def get_start(self):
        return self._condition(STARTS | STARTS_1 if self.tables.gen == 1 else STARTS)

    def get_hazed(self):
        return HAZED[CONDITIONS[self.effect - CONDITION_BASE]]

    def get_end(self):
        return self._condition(ENDS | ENDS_1 if self.tables.gen == 1 else ENDS) + ("|[silent]" if self.effect == V.taunt and self.tables.gen < 4 else "")

    def get_fatigue(self):
        if 0 < self.reason_ < ITEM_BASE:
            return f"{self.get_from()}|[of] {self.get_other()}"
        if self.tables.gen < 3:
            return "|[silent]" if self.reason_ == V.lockedmove else ""
        return "|[fatigue]" if self.reason_ == V.lockedmove else ""

    def get_type(self):
        return self.script.types[self.number_]

    def get_types(self):
        kinds = [*self.script.types, None, "???"]
        added = self.reason_ // 32  # 0 or 1 + a type that a move has added
        return "/".join(kinds[kind] for kind in (self.number_, self.reason_ % 32, *([added - 1] if added else [])) if kinds[kind])

    def get_burned(self):
        return f"|[from] {self._full(self.effect)}"

    def get_shed(self):
        return "|[from] move: Shed Tail" if self.reason_ == MOVE_EFFECT + M.shedtail else ""

    def get_stone(self):
        return self.get_what() if self.effect else ""  # Rayquaza needs none

    def get_species(self):
        return self.script.species[self.number_]["name"]

    def get_details(self):
        # A Pokemon that Illusion hides comes in with its own level, but changes its forme with that of the one it shows
        level = int(self.script.facts[self.a >> 4 & 1, self._seen(self.a) if self.kind == "details" else self.a & 7][1])
        _, _, gender, shiny = map(int, self.script.facts[self.a >> 4 & 1, self._seen(self.a)])
        tera = f", tera:{self.script.types[self.effect - 1]}" if self.effect and self.kind in ("switch", "drag", "details") else ""
        return f"{details(self.get_species(), level, gender)}{', shiny' if shiny else ''}{tera}"

    def get_sky(self):
        return CONDITIONS[self.number_ - CONDITION_BASE]

    def get_paradox(self):
        return self.get_by_name().lower().replace(" ", "")

    def get_by_name(self):
        return self._name(self.effect)

    def get_best(self):
        return BOOSTS[self.number_]

    def get_kept(self):
        return ("", "|Attack", "|accuracy", "|Defense")[self.number_]

    def get_reason(self):
        return CANT[self.effect][0]

    def get_using(self):
        return f"|{self.get_move()}" if CANT[self.effect][1] else ""

    def get_number(self):
        return str(self.b)

    def get_magnitude(self):
        return str(_MAGNITUDE[self.number_])

    def get_old(self):
        return self._name(self.number_)


assert set(STARTS) | set(ENDS) <= set(CONDITION_IDS) and CONDITION_BASE > ITEM_BASE and all(name in CONDITION_IDS for name in WEATHERS)
