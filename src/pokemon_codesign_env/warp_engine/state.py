"""The state of a batch of battles, and what the rules read from it.

Arrays are indexed [side, ...,
                    lane]. A Pokemon is named by its team-sheet slot; ``order`` maps the current position in the party (what a switch choice
names) to the slot, and position 0 is the active one. Values that only the active Pokemon has are indexed by side.

Conditions live in ``on`` (0 or the number of the battle's effect that added it), ``turns``, ``data``, ``extra`` and ``by`` (the slot of the Pokemon
that caused it),
indexed by effect id minus ``CB``: volatiles, side and slot conditions by side, field conditions under side 0.

Warp evaluates both sides of ``and`` and ``or``, so ``roll`` must never sit inside one, and unpacking array reads into a tuple keeps
references to the arrays, so kernels assign one variable per line. A variable changed in a loop starts as ``int(...)``.
"""

import warp as wp

from .messages import BY_CATEGORY, BY_TYPE, BY_Z, FULL_POWER, HINT, LOG, MISSED, NO_TARGET, STILL, T  # noqa: F401
from .rng import Seed, below, draw, next_seed
from .tables import (BOOSTS, COLUMN, CONDITION_BASE, CONDITION_IDS, CONDITIONS, CONFUSED, DRAIN, FIELD_CONDITIONS, ITEM_BASE, ITEM_COLUMNS,
    MOVE_EFFECT, Z_POWER, Z_USERS,  # noqa: F401
                     RECOIL, SIDE_CONDITIONS, SLOT_CONDITIONS, STATUS, VOLATILES, A, I, M, S, V)

TEAM, MOVES, QUEUE = 6, 4, 16
CB, FIRST_VOLATILE, VOLATILE_COUNT = CONDITION_BASE, CONDITION_IDS[VOLATILES[0]] - CONDITION_BASE, len(VOLATILES)
BRN, PSN, TOX, PAR, SLP, FRZ = (STATUS[name] for name in ("brn", "psn", "tox", "par", "slp", "frz"))
ATK, DEF, SPA, SPD, SPE, ACCURACY, EVASION = (BOOSTS.index(name) for name in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion"))
C = type("C", (), COLUMN)  # C.power is the column of a move's power
IC = type("IC", (), {name: k for k, name in enumerate(ITEM_COLUMNS)})  # columns of the item table
AC = type("AC", (), {name: k for k, name in enumerate(("breakable", "notrace", "failroleplay", "failskillswap", "cantsuppress", "noentrain",
    "notransform",
                                                       "suppresses_weather", "answers"))})
FIRST_SIDE, SIDE_COUNT, FIRST_FIELD = CONDITION_IDS[SIDE_CONDITIONS[0]], len(SIDE_CONDITIONS), CONDITION_IDS[FIELD_CONDITIONS[0]]  # effect ids
FIELD_COUNT, SLOT_COUNT = len(FIELD_CONDITIONS), len(SLOT_CONDITIONS)
FX = type("FX", (), dict(confused=CONFUSED, recoil=RECOIL, drain=DRAIN, z_power=Z_POWER, move=MOVE_EFFECT))
REGRESSES, BONDED, HERO_TOLD, LOAFS = 1, 2, 4, 8  # LOAFS: Truant's turn in Gen 3.
# marks: the set's species comes back when it faints; Battle Bond has worked; Zero to Hero was told
LOCKS = wp.types.vector(length=7, dtype=int)(V.lockedmove, V.twoturnmove, V.mustrecharge, V.bide, V.uproar, V.rollout, V.iceball)

IS_Z, STRONG, IS_MAX = 1, 2, 4  # bits of ``powered``: ``isZ``, ``isZOrMaxPowered``, ``isMax``

CANNOT_MOVE, NO_MOVE = -3, -4  # in place of a move: what Gen 1 uses when it lets a Pokemon do nothing, and before it has chosen any

# What a Showdown handler can return. Numbers from 0 are amounts of damage.
UNDEF, NOT_FAIL, NULL, FALSE, TRUE = -5, -4, -3, -2, -1

RULES = dict(move=2, effect=2, immune=2, condition_immune=2, hook=2, spec=2, listed=2, kinds=1, duration=1, no_copy=1, ability_table=2, item_table=2,
             species_table=2, base_species=1, z_moves=2, z_by_type=1, z_users=2, species_stats=2, residual=2, plate_forme=1, metronome_pool=1,
             announced=1)
NUMBERS = ("fire", "ghost", "ground", "flying", "steel", "poison", "rock", "grass", "normal", "fighting", "dark", "psychic", "water", "ice",
           "electric", "dragon", "bug", "fairy", "stellar", "no_type")
TEAMS = dict(size=(2,), level=(2, TEAM), hp_spread=(2, TEAM), start_gender=(2, TEAM), happiness=(2, TEAM), hidden_type=(2, TEAM),
             hidden_power=(2, TEAM), spread=(2, TEAM, 5), raised=(2, TEAM), lowered=(2, TEAM), shiny=(2, TEAM),
             start_species=(2, TEAM), start_item=(2, TEAM), start_ability=(2, TEAM), start_moves=(2, TEAM, MOVES),
             tera_type=(2, TEAM), gigantamax=(2, TEAM),  # 0 in generations without them
             start_order=(2, TEAM),  # the party order that each player chose at Team Preview, read only if the battles have one
             # What a hard League carries over from the battle before: HP, status and PP. HP and PP are -1 for a fresh Pokemon.
             start_hp=(2, TEAM), start_status=(2, TEAM), start_pp=(2, TEAM, MOVES))
STATE = dict(
    # Pokemon. ``carried`` marks a status from the battle before.
    carried=(2, TEAM),
    species=(2, TEAM), gender=(2, TEAM), hp=(2, TEAM), max_hp=(2, TEAM), status=(2, TEAM), status_time=(2, TEAM), sleep_time=(2, TEAM),
    fainted=(2, TEAM), item=(2, TEAM), base_ability=(2,
            TEAM), knocked_off=(2, TEAM), moves=(2, TEAM, MOVES), pp=(2, TEAM, MOVES), order=(2, TEAM),
    # The active Pokemon
    ability=(2,), ability_data=(2,), item_order=(2,), stat=(2, 5), types=(2, 2), seen_types=(2, 2), forme=(2,), slot_move=(2, MOVES), slot_pp=(2,
            MOVES), slot_virtual=(2, MOVES), slot_used=(2, MOVES),
    slot_disabled=(2, MOVES), hidden_type_now=(2,), hidden_power_now=(2,), boosts=(2,
            7), speed=(2,), active_turns=(2,), move_actions=(2,), last_move=(2,), last_at_self=(2,), last_encore=(2,), aimed_at=(), last_used=(2,), last_used_type=(2,),
    result=(2,), last_result=(2,), hurt_this_turn=(2,), newly_switched=(2,), called_back=(2,), switch_flag=(2,), force_switch=(2,),
    skip_switch_out=(2,), trapped=(2,), maybe_trapped=(2,),
    # What newer moves ask about: times hit and Berries eaten (they stay with the Pokemon), stages raised or lowered this turn, a third type (0 or
    # 1 + type), its weight, and 1 + the move that made the Pokemon move next (Round)
    times_attacked=(2, TEAM), ate_berry=(2, TEAM), raised_now=(2,), lowered_now=(2,), extra_type=(2,), weight=(2,), called_up=(2,),
    # Per side: how many have fainted in all, and whether one did this turn and in the last. ``last_success`` is the move that last worked this turn
    # Abilities that act once per battle and have done so (bits by Pokemon); what Opportunist will copy: 256 * its place + the stages
    # and the Pokemon that Illusion makes each one look like (1 + slot, 0 for none)
    spent=(2, TEAM), gain=(2, 2, 7), item_data=(2,), disguise=(2, TEAM),
    # 1 + the slot of the Pokemon that is Terastallized, whether the side has done it, and the types that a Stellar one has boosted (bits)
    # ``tera_shown``: Illusion has shown the type of that Pokemon on the bench
    can_mega=(2, TEAM), deferred=(2,),  # the species that a Pokemon can Mega Evolve into; in Gen 7, 10 + the head start of the move that waits for it
    # How the queued move is used (Z_WAY, DYNAMAX_WAY or 0), the same for the move about to be used, and how strong the last moves were
    z_used=(2,), dynamax_used=(2,), way=(2,), way_now=(), last_powered=(2,), battle_last_powered=(),
    tera=(2,), tera_used=(2,), stellar_used=(2,), tera_shown=(2,),
    left_speed=(2, TEAM),  # the speed that a Pokemon left the field with
    marks=(2, TEAM),  # REGRESSES, BONDED, HERO_TOLD and LOAFS
    total_fainted=(2,), fainted_now=(2,), fainted_before=(2,), last_success=(),
    transformed=(2,), in_play=(2,), own_forme=(2,),  # ``own_forme`` is the last one that was not copied by Transform
    # Attacks taken, by the attacker's slot: move, damage and when (see ``got_attacked``)
    attack_move=(2, TEAM), attack_time=(2, TEAM), attack_now=(2, TEAM), damage_taken=(2, TEAM), damage_time=(2, TEAM), damaged_this_turn=(2,
            TEAM),  # 1 if a hit did damage this turn, 2 if above 0
    # Gen 1. ``modified`` holds the stats after stages, paralysis and burns. Per side: the move chosen last, also as the foe sees it, and its slot;
    # whether
    # Counter answers the side's last move, in both views; how long its trapping move lasts and the accuracy of its Thrash or Rage in 256ths
    modified=(2, 5), selected=(2,), enemy_selected=(2,), selected_slot=(2,), counterable=(2,), enemy_counterable=(2,), lock_length=(2,),
    lock_accuracy=(2,), last_damage=(), doll_broke=(2, TEAM), maybe_locked=(2,),  # ``maybe_locked``: the player is not told that no move can be chosen
    # Conditions
    on=(2, len(CONDITIONS)), turns=(2, len(CONDITIONS)), data=(2, len(CONDITIONS)), extra=(2, len(CONDITIONS)), by=(2,
            len(CONDITIONS)), weather=(), terrain=(), priority_now=(), boosted_now=(), external_now=(), last_item=(2,), used_item=(2,),
            kept_item=(2, TEAM), left=(2,), request=(2,),
    # The move in use: a copy of its row, its user and target. ``moving`` is 0 when there is none
    # ``absent`` is 1 + the slot of a user that has left (Future Sight). ``call`` is a move that a move or condition calls: row, user, caller, how
    # the calling move goes on
    mv=(len(COLUMN),), moving=(), at_self=(), user=(), aim=(), battle_last_move=(), absent=(), call=(4,), frames=(3,
            6),  # moves waiting for the move they called: row, user, how they go on
    # Battle
    claw=(),  # Gen 3 draws once per turn whether Quick Claw works, for everybody
    turn=(), mid_turn=(), ended=(), winner=(), clock=(), bench_source=(), problem=(), faints=(), faint_side=(4,), faint_source=(4,),
    faint_effect=(4,),
    exit_hp=(2,),  # the HP before the end of the turn or before entering, for Emergency Exit
    # Queued actions: order, priority (tenths), speed, side, slot, argument
    queue=(6, QUEUE), queue_length=(),
    # Handlers of the end-of-turn event: effect, order, priority, speed, subOrder, side, the condition's ``on``
    late=(7, 64), late_length=(),
    # What the players were told since their last choice (see ``messages``), the place of the last move among it, and which hints came already
    log=(9, LOG), log_length=(), last_line=(), hinted=())

_ARRAYS = {1: wp.array(dtype=int), 2: wp.array2d(dtype=int), 3: wp.array3d(dtype=int), 4: wp.array4d(dtype=int)}
Battles = wp.struct(type("Battles", (), {"__module__": __name__, "__annotations__": {
    **{name: _ARRAYS[dims] for name, dims in RULES.items()}, **dict.fromkeys(("gen", "preview", *NUMBERS), int),
    **{name: _ARRAYS[len(shape) + 1] for name,
            shape in (TEAMS | STATE).items()}, "seed": wp.array(dtype=Seed)}}))
Batch = wp.array(dtype=Battles)  # one element: Warp copies a struct into every function it is passed to, and this one holds more than 100 arrays
Stages = wp.types.vector(length=7, dtype=int)


# Numbers


@wp.func
def roll(b: Batch, i: int, n: int) -> int:
    """``random(n)``"""
    seed = next_seed(b[0].seed[i])
    b[0].seed[i] = seed
    return below(draw(seed), n)


@wp.func
def modify(value: int, factor: int) -> int:
    """``modify`` with the factor in 4096ths: rounds half down."""
    return int((wp.int64(value) * wp.int64(factor) + wp.int64(2047)) // wp.int64(4096))


@wp.func
def chain(first: int, second: int) -> int:
    """``chain``: the product of two factors in 4096ths"""
    return (first * second + 2048) >> 12


@wp.func
def combine(left: int, right: int) -> int:
    """``combineResults``"""
    a = wp.min(left, 0) + 5  # undefined 0, NOT_FAIL 1, null 2, booleans 3 and 4, numbers 5
    c = wp.min(right, 0) + 5
    if a == 4:
        a = 3
    if c == 4:
        c = 3
    if a > c:
        return left
    if (left == TRUE or left > 0) and right < 0 and right != TRUE:
        return left
    if left >= 0 and right >= 0:
        return left + right
    return right


@wp.func
def truthy(result: int) -> bool:
    return result == TRUE or result > 0


# The active Pokemon


@wp.func
def active(b: Batch, i: int, s: int) -> int:
    return b[0].order[s, 0, i]


@wp.func
def hp(b: Batch, i: int, s: int) -> int:
    return b[0].hp[s, b[0].order[s, 0, i], i]


@wp.func
def max_hp(b: Batch, i: int, s: int) -> int:
    return b[0].max_hp[s, b[0].order[s, 0, i], i]


@wp.func
def status(b: Batch, i: int, s: int) -> int:
    return b[0].status[s, b[0].order[s, 0, i], i]


@wp.func
def fainted(b: Batch, i: int, s: int) -> bool:
    return b[0].fainted[s, b[0].order[s, 0, i], i] != 0


@wp.func
def held(b: Batch, i: int, s: int) -> int:
    return b[0].item[s, b[0].order[s, 0, i], i]


@wp.func
def gender(b: Batch, i: int, s: int) -> int:
    return b[0].gender[s, b[0].order[s, 0, i], i]


@wp.func
def set_mv(b: Batch, i: int, column: int, value: int):
    b[0].mv[column, i] = value


@wp.func
def mv(b: Batch, i: int, column: int) -> int:
    return b[0].mv[column, i]


@wp.func
def ref(b: Batch, i: int, s: int) -> int:
    """The active Pokemon as messages name it"""
    return 16 * s + 8 * int(b[0].in_play[s, i] != 0) + active(b, i, s)


@wp.func
def seen_as(b: Batch, i: int, who: int) -> int:
    """A ``ref`` for a message: with 32 * (1 + slot) of the Pokemon that Illusion shows instead"""
    if who < 0:
        return who
    return who + 32 * b[0].disguise[who >> 4, who & 7, i]


@wp.func(inline=False)
def write(b: Batch, i: int, kind: int, who: int, what: int, other: int, value: int, cause: int):
    """``add``: record a message about the Pokemon ``who`` (a ``ref``), with its HP and status"""
    n = b[0].log_length[i]
    if n >= LOG:
        b[0].problem[i] = 6
        return
    health = 0
    ill = 0
    most = 0
    if who >= 0:
        most = b[0].max_hp[who >> 4, who & 7, i]
        health = b[0].hp[who >> 4, who & 7, i]
        ill = b[0].status[who >> 4, who & 7, i]
    b[0].log[0, n, i] = kind
    b[0].log[1, n, i] = seen_as(b, i, who)
    b[0].log[2, n, i] = what
    b[0].log[3, n, i] = other
    if kind != T.spite and kind != T.leppa and kind != T.start_disable:  # which have a number there
        b[0].log[3, n, i] = seen_as(b, i, other)
    b[0].log[4, n, i] = value
    b[0].log[5, n, i] = health
    b[0].log[6, n, i] = ill
    b[0].log[7, n, i] = cause
    b[0].log[8, n, i] = most
    b[0].log_length[i] = n + 1


@wp.func(inline=False)
def say(b: Batch, i: int, kind: int, s: int, what: int = 0, by: int = -1, value: int = 0, cause: int = 0):
    """``write`` about the active Pokemon of side ``s`` and, unless ``by`` is -1, that of side ``by``"""
    other = -1
    if by >= 0:
        other = ref(b, i, by)
    write(b, i, kind, ref(b, i, s), what, other, value, cause)


@wp.func
def write_move(b: Batch, i: int, kind: int, u: int, row: int, other: int, cause: int):
    """``addMove``: a line that ``note`` can still change"""
    b[0].last_line[i] = b[0].log_length[i]
    write(b, i, kind, ref(b, i, u), FX.move + row, other, 0, cause)
    if b[0].last_line[i] < LOG:
        b[0].log[5, b[0].last_line[i], i] = 0  # the notes


@wp.func(inline=False)
def note(b: Batch, i: int, mark: int):
    """``attrLastMove``. An animation that does not play after all is taken back."""
    n = b[0].last_line[i] + 0
    if n < 0 or n >= LOG:
        return
    if mark == STILL and b[0].log[0, n, i] == T.anim:
        b[0].log[0, n, i] = T.none
        b[0].last_line[i] = -1
        return
    b[0].log[5, n, i] = 8 * b[0].log[5, n, i] + mark


@wp.func
def animate(b: Batch, i: int, mark: int, value: int):
    """``attrLastMove`` with another animation, which names a type or category"""
    if b[0].last_line[i] >= 0 and b[0].last_line[i] < LOG:
        b[0].log[4, b[0].last_line[i], i] = value
    note(b, i, mark)


@wp.func
def hint(b: Batch, i: int, number: int, what: int):
    write(b, i, T.hint, -1, what, -1, number, 0)


@wp.func
def fail(b: Batch, i: int, u: int):
    """The user's move failed"""
    who = ref(b, i, u)
    if b[0].absent[i] != 0:
        who = 16 * u + b[0].absent[i] - 1
    write(b, i, T.fail, who, 0, -1, 0, 0)
    note(b, i, STILL)


@wp.func
def has(b: Batch, i: int, s: int, condition: int) -> bool:
    return b[0].on[s, condition - CB, i] != 0


@wp.func
def put(b: Batch, i: int, s: int, condition: int, turns: int):
    """Add a condition without its checks and Start code."""
    c = condition - CB
    b[0].clock[i] = b[0].clock[i] + 1
    b[0].on[s, c, i] = b[0].clock[i]
    b[0].turns[s, c, i] = turns
    b[0].data[s, c, i] = 0
    b[0].extra[s, c, i] = 0
    b[0].by[s, c, i] = -1
    if condition >= FIRST_FIELD:
        b[0].data[1, c, i] = 0


@wp.func
def touch(b: Batch, i: int, effect: int):
    """Note that a handler of a field condition has run, which changes its place among the others (see ``Tables._hooks``)."""
    if effect >= FIRST_FIELD and effect < V.electricterrain:
        b[0].data[1, effect - CB, i] = 1


@wp.func
def drop(b: Batch, i: int, s: int, condition: int):
    """Delete a condition without its End code."""
    b[0].on[s, condition - CB, i] = 0


@wp.func
def end(b: Batch, i: int, s: int, condition: int):
    """Delete a condition that is there, with what its End code tells"""
    if (b[0].announced[condition - CB] & 2) != 0:
        say(b, i, T.end, s, what=condition, value=b[0].data[s, condition - CB, i])
    drop(b, i, s, condition)


@wp.func(inline=False)
def remove(b: Batch, i: int, s: int, volatile: int) -> bool:
    """``removeVolatile``: whether it was there"""
    if not has(b, i, s, volatile) or hp(b, i, s) == 0:
        return False
    end(b, i, s, volatile)
    return True


@wp.func
def data(b: Batch, i: int, s: int, condition: int) -> int:
    return b[0].data[s, condition - CB, i]


@wp.func
def set_data(b: Batch, i: int, s: int, condition: int, value: int):
    b[0].data[s, condition - CB, i] = value


# Abilities and items


@wp.func
def gassed(b: Batch, i: int, s: int) -> bool:
    """Whether Neutralizing Gas suppresses the ability of side ``s``"""
    if b[0].ability[0, i] != A.neutralizinggas and b[0].ability[1, i] != A.neutralizinggas:
        return False
    shielded = held(b, i, s) == I.abilityshield and not has(b, i, s, V.embargo) and not has(b, i, 0, V.magicroom)
    if shielded or b[0].ability[s, i] == A.neutralizinggas:
        return False
    foe = 1 - s
    return (b[0].ability[foe, i] == A.neutralizinggas and b[0].in_play[foe, i] != 0 and not has(b, i, foe, V.gastroacid)
        and b[0].transformed[foe, i] == 0
            and b[0].ability_data[foe, i] == 0)  # which is 1 while it ends


@wp.func
def ignores_ability(b: Batch, i: int, s: int) -> bool:
    """``ignoringAbility``"""
    if b[0].gen > 4 and b[0].in_play[s, i] == 0:
        return True
    if b[0].transformed[s, i] != 0 and b[0].ability_table[b[0].ability[s, i], AC.notransform] != 0:
        return True
    if b[0].ability_table[b[0].ability[s, i], AC.cantsuppress] != 0:
        return False
    return has(b, i, s, V.gastroacid) or gassed(b, i, s)


@wp.func
def breaking(b: Batch, i: int, s: int) -> bool:
    """``suppressingAbility``: whether the move in use ignores the abilities of side ``s`` (Mold Breaker)"""
    if b[0].moving[i] == 0 or b[0].mv[C.ignore_ability, i] == 0:
        return False
    return b[0].in_play[b[0].user[i], i] != 0 and (b[0].user[i] != s or b[0].gen < 8) and not has_item(b, i, s, I.abilityshield)


@wp.func
def suppressed(b: Batch, i: int, s: int, ability: int) -> bool:
    """Whether the move in use ignores this ability"""
    return b[0].ability_table[ability, AC.breakable] != 0 and breaking(b, i, s)


@wp.func
def has_ability(b: Batch, i: int, s: int, ability: int) -> bool:
    return b[0].ability[s, i] == ability and not ignores_ability(b, i, s)


@wp.func
def ignores_item(b: Batch, i: int, s: int) -> bool:
    """``ignoringItem``"""
    if held(b, i, s) == I.redorb or held(b, i, s) == I.blueorb:
        return False
    if b[0].gen > 4 and b[0].in_play[s, i] == 0:
        return True
    return has(b, i, s, V.embargo) or has(b, i, 0, V.magicroom) or (b[0].item_table[held(b, i, s), IC.ignores_klutz] == 0
        and has_ability(b, i, s, A.klutz))


@wp.func
def has_item(b: Batch, i: int, s: int, item: int) -> bool:
    return held(b, i, s) == item and not ignores_item(b, i, s)


@wp.func
def makes_contact(b: Batch, i: int, u: int, t: int, effect: int) -> bool:
    """``checkMoveMakesContact``: Protective Pads spare their holder, and tell so against some abilities (``effect``, or 0)."""
    if b[0].mv[C.contact, i] == 0:
        return False
    if not has_item(b, i, u, I.protectivepads):
        return True
    if effect != 0:
        say(b, i, T.active, t, what=effect)
        say(b, i, T.active, u, what=I.protectivepads)
    return False


@wp.func
def base_number(b: Batch, i: int, s: int) -> int:
    """``baseSpecies.num`` of the active Pokemon, whatever it turned into"""
    return b[0].species_table[b[0].species[s, active(b, i, s), i], 0]


@wp.func
def keeps_item(b: Batch, i: int, item: int, s: int, source: int) -> bool:
    """The item's own ``TakeItem``: some stay with their species, and Mail comes off only by force"""
    if item == I.mail:
        row = b[0].mv[C.row, i]
        return b[0].moving[i] == 0 or not (row == M.knockoff or row == M.thief or row == M.covet)
    keeper = b[0].item_table[item, IC.keeper]
    owner = b[0].item_table[item, IC.owner]
    if owner < 0 and b[0].species_table[b[0].species[s, active(b, i, s), i], 7] != 0:
        return True
    return keeper < 0 or (keeper > 0 and (keeper == base_number(b, i, s) or keeper == base_number(b, i, source))) or (owner > 0
        and owner == base_number(b, i, s))


@wp.func
def weather_suppressed(b: Batch, i: int) -> bool:
    for s in range(2):
        if not fainted(b, i, s) and b[0].ability_table[b[0].ability[s, i], AC.suppresses_weather] != 0 and b[0].ability_data[s,
                i] == 0 and not ignores_ability(b, i, s):
            return True
    return False


@wp.func
def weather(b: Batch, i: int) -> int:
    """``effectiveWeather``: the weather's effect id, 0 if there is none or Cloud Nine holds."""
    if b[0].weather[i] == 0:
        return 0
    if weather_suppressed(b, i):
        return 0
    return b[0].weather[i]


@wp.func
def sky_for(b: Batch, i: int, s: int) -> int:
    """The weather as it affects the Pokemon of side ``s``: strong sun and rain count as sun and rain, and strong winds as nothing"""
    sky = weather(b, i)
    if sky == V.deltastream:
        return 0
    if sky == V.sunnyday or sky == V.desolateland:
        return wp.where(has_item(b, i, s, I.utilityumbrella), 0, V.sunnyday)
    if sky == V.raindance or sky == V.primordialsea:
        return wp.where(has_item(b, i, s, I.utilityumbrella), 0, V.raindance)
    return sky


@wp.func
def is_strong(sky: int) -> bool:
    return sky == V.desolateland or sky == V.primordialsea or sky == V.deltastream


# Types


@wp.func
def sky_dropped(b: Batch, i: int, s: int) -> bool:
    """``isSkyDropped``: holding the foe up in the air, or held by it"""
    if has(b, i, s, V.skydrop):
        return True
    return has(b, i, 1 - s, V.skydrop) and b[0].by[1 - s, V.skydrop - CB, i] == active(b, i, s)


@wp.func
def semi_invulnerable(b: Batch, i: int, s: int) -> bool:
    return sky_dropped(b, i, s) or has(b, i, s, V.fly) or has(b, i, s, V.bounce) or has(b, i, s, V.dig) or has(b, i, s, V.dive) or has(b, i, s,
        V.shadowforce) or has(
        b, i, s, V.phantomforce)


@wp.func
def is_terrain(effect: int) -> bool:
    return effect >= V.electricterrain and effect < V.raindance


@wp.func
def is_weather(effect: int) -> bool:
    return effect >= V.raindance and effect < FX.confused


@wp.func
def plated(b: Batch, i: int, s: int) -> bool:
    """Arceus and Silvally, whose type depends on their item"""
    number = b[0].species_table[b[0].forme[s, i], 0]
    if (number != 493 and number != 773) or b[0].transformed[s, i] != 0:
        return False
    return b[0].gen < 8 or b[0].ability[s, i] == wp.where(number == 493, A.multitype, A.rkssystem)


@wp.func
def tera_at(b: Batch, i: int, s: int, slot: int) -> int:
    """1 + the type that this Pokemon has Terastallized into, or 0"""
    if b[0].gen < 9 or b[0].tera[s, i] != 1 + slot:
        return 0
    return 1 + b[0].tera_type[s, slot, i]


@wp.func
def tera_of(b: Batch, i: int, s: int) -> int:
    return tera_at(b, i, s, active(b, i, s))


@wp.func
def is_stellar(b: Batch, i: int, s: int) -> bool:
    return b[0].gen > 8 and tera_of(b, i, s) == 1 + b[0].stellar


@wp.func
def see_tera(b: Batch, i: int, s: int):
    """``apparentType`` of a Terastallized Pokemon"""
    if tera_of(b, i, s) != 0:
        b[0].seen_types[s, 0, i] = tera_of(b, i, s) - 1
        b[0].seen_types[s, 1, i] = b[0].no_type


@wp.func
def type_of(b: Batch, i: int, s: int, k: int) -> int:
    """``getTypes``. A Terastallized Pokemon has one type, unless that is Stellar."""
    tera = tera_of(b, i, s)
    if tera != 0 and tera - 1 != b[0].stellar:
        return wp.where(k == 0, tera - 1, b[0].no_type)
    return own_type(b, i, s, k)


@wp.func
def own_type(b: Batch, i: int, s: int, k: int) -> int:
    """``getTypes`` before Terastallization: Roost takes Flying away, and from Gen 5 Arceus has the type of its plate. Type 2 is one that a move has added."""
    if k == 2:
        return wp.where(b[0].extra_type[s, i] == 0, b[0].no_type, b[0].extra_type[s, i] - 1)
    if b[0].gen > 4:
        if plated(b, i, s):
            beast = b[0].species_table[b[0].forme[s, i], 0] == 773
            plate = b[0].item_table[held(b, i, s), wp.where(beast, IC.memory, IC.plate)]
            if k != 0:
                return b[0].no_type
            return wp.where(plate == b[0].no_type or b[0].ability[s, i] != wp.where(beast, A.rkssystem, A.multitype), b[0].normal, plate)
    kind = b[0].types[s, k, i]
    if kind == b[0].flying and has(b, i, s, V.roost):
        if b[0].gen > 4 and k == 0 and b[0].types[s, 1, i] == b[0].no_type:
            return b[0].normal
        return b[0].no_type
    return kind


@wp.func
def has_type(b: Batch, i: int, s: int, kind: int) -> bool:
    return type_of(b, i, s, 0) == kind or type_of(b, i, s, 1) == kind or type_of(b, i, s, 2) == kind


@wp.func
def see_types(b: Batch, i: int, s: int):
    """``apparentType``: what the players take its types to be"""
    b[0].seen_types[s, 0, i] = b[0].types[s, 0, i]
    b[0].seen_types[s, 1, i] = b[0].types[s, 1, i]


@wp.func
def set_type(b: Batch, i: int, s: int, kind: int) -> bool:
    """``setType``"""
    if b[0].gen < 5 and has_ability(b, i, s, A.multitype):
        return False
    number = b[0].species_table[b[0].forme[s, i], 0]
    if b[0].gen > 4 and (number == 493 or number == 773):  # Arceus, Silvally
        return False
    if tera_of(b, i, s) != 0 or (b[0].gen > 8 and kind == b[0].stellar):
        return False
    b[0].types[s, 0, i] = kind
    b[0].types[s, 1, i] = b[0].no_type
    b[0].extra_type[s, i] = 0
    see_types(b, i, s)
    return True


@wp.func(inline=False)
def grounded(b: Batch, i: int, s: int, ignore_flying: bool) -> bool:
    """``isGrounded``"""
    if has(b, i, 0, V.gravity) or (has(b, i, s, V.ingrain) and b[0].gen > 3) or has(b, i, s, V.smackdown):
        return True
    if held(b, i, s) == I.ironball and not ignores_item(b, i, s):
        return True
    if not ignore_flying and has_type(b, i, s, b[0].flying):
        return False
    if has_ability(b, i, s, A.levitate) and not suppressed(b, i, s, A.levitate):
        return False
    return not has(b, i, s, V.magnetrise) and not has(b, i, s, V.telekinesis) and not has_item(b, i, s, I.airballoon)


@wp.func
def on_terrain(b: Batch, i: int, s: int) -> bool:
    """Whether the terrain touches this Pokemon"""
    return grounded(b, i, s, False) and not semi_invulnerable(b, i, s)


@wp.func
def room_stat(b: Batch, i: int, s: int, k: int) -> int:
    """``storedStats`` as damage uses it: Wonder Room swaps Def and Sp. Def"""
    if (k == DEF or k == SPD) and has(b, i, 0, V.wonderroom):
        return b[0].stat[s, DEF + SPD - k, i] + 0
    return b[0].stat[s, k, i] + 0


@wp.func
def old_hidden_type(attack: int, defense: int) -> int:
    """Hidden Power's type in Gen 2, a place in HIDDEN_TYPES, from two IVs"""
    return 4 * (attack // 2 % 4) + defense // 2 % 4


@wp.func
def old_hidden_power(attack: int, defense: int, speed: int, special: int) -> int:
    return (5 * (special // 16 + 2 * (speed // 16) + 4 * (defense // 16) + 8 * (attack // 16)) + special // 2 % 4) // 2 + 31


@wp.func
def spread_stat(b: Batch, i: int, s: int, slot: int, species: int, k: int) -> int:
    """``statModify`` for atk to spe: the stat this Pokemon's own spread gives a species. ``raised`` and ``lowered`` are 0 without a nature effect."""
    value = (2 * b[0].species_stats[species, k] + b[0].spread[s, slot, k, i]) * b[0].level[s, slot, i] // 100 + 5
    if b[0].raised[s, slot, i] == k + 1:
        return value * 110 // 100
    if b[0].lowered[s, slot, i] == k + 1:
        return value * 90 // 100
    return value


@wp.func
def full_hp(b: Batch, i: int, s: int, slot: int) -> int:
    """The maximum HP of a Pokemon as the species it is now"""
    species = b[0].species[s, slot, i]
    if b[0].species_table[species, 9] != 0:
        return b[0].species_table[species, 9]
    return (2 * b[0].species_table[species, 8] + b[0].hp_spread[s, slot, i] + 100) * b[0].level[s, slot, i] // 100 + 10


@wp.func
def weaken(b: Batch, i: int, s: int):
    """What paralysis and burns take off a stat in Gen 1, again each time"""
    PAR; BRN; SPE; ATK  # Warp must meet constants before an `if`: tests/test_warp_constants.py
    if status(b, i, s) == PAR:
        b[0].modified[s, SPE, i] = wp.max(b[0].modified[s, SPE, i] // 4, 1)
    elif status(b, i, s) == BRN:
        b[0].modified[s, ATK, i] = wp.max(b[0].modified[s, ATK, i] // 2, 1)


@wp.func
def set_forme(b: Batch, i: int, s: int, forme: int):
    """``setSpecies``: the species' types and the stats from the Pokemon's own spread"""
    slot = active(b, i, s)
    b[0].forme[s, i] = forme
    b[0].own_forme[s, i] = forme
    b[0].types[s, 0, i] = b[0].species_table[forme, 1]
    b[0].types[s, 1, i] = b[0].species_table[forme, 2]
    b[0].extra_type[s, i] = 0
    b[0].weight[s, i] = b[0].species_table[forme, 3]
    see_types(b, i, s)
    for k in range(5):
        b[0].stat[s, k, i] = spread_stat(b, i, s, slot, forme, k)
    b[0].speed[s, i] = b[0].stat[s, SPE, i]
    if b[0].gen == 1:
        for k in range(5):
            b[0].modified[s, k, i] = b[0].stat[s, k, i]
        if b[0].carried[s, slot, i] == 0:  # a status from the battle before does not count until the Pokemon has left the field
            weaken(b, i, s)


# Moves


@wp.func
def find_move(b: Batch, i: int, s: int, row: int) -> int:
    """The move slot that holds a move, or -1"""
    for k in range(MOVES):
        if b[0].slot_move[s, k, i] == row:
            return k
    return -1


@wp.func
def set_pp(b: Batch, i: int, s: int, k: int, value: int):
    b[0].slot_pp[s, k, i] = value
    if b[0].slot_virtual[s, k, i] == 0:
        b[0].pp[s, active(b, i, s), k, i] = value


@wp.func
def deduct_pp(b: Batch, i: int, s: int, row: int, amount: int) -> int:
    """``deductPP``: returns how much was taken"""
    k = find_move(b, i, s, row)
    if k < 0:
        return 0
    b[0].slot_used[s, k, i] = 1
    taken = wp.min(amount, b[0].slot_pp[s, k, i])
    set_pp(b, i, s, k, b[0].slot_pp[s, k, i] - taken)
    return taken


@wp.func
def bench_left(b: Batch, i: int, s: int) -> int:
    """``canSwitch``: how many Pokemon could come in"""
    count = int(0)
    for position in range(1, b[0].size[s, i]):
        count += int(b[0].fainted[s, b[0].order[s, position, i], i] == 0)
    return count


@wp.func
def locked_move(b: Batch, i: int, s: int) -> int:
    """``getLockedMove``: the move the Pokemon has to use, -1 if none, -2 if it has to recharge"""
    first = int(1 << 30)
    row = int(-1)
    for k in range(7):
        condition = LOCKS[k]
        since = b[0].on[s, condition - CB, i]
        if condition == V.bide and b[0].gen < 3:  # the Pokemon may still switch: ``getSemiLockedMove``
            continue
        if since != 0 and since < first:
            first = since
            if condition == V.lockedmove and b[0].on[s, V.dynamax - CB, i] != 0:
                row = -1
            elif condition == V.lockedmove or condition == V.twoturnmove:
                row = b[0].data[s, condition - CB, i]
            elif condition == V.mustrecharge:
                row = -2
            elif condition == V.bide:
                row = M.bide
            elif condition == V.uproar:
                row = M.uproar
            elif condition == V.rollout:
                row = M.rollout
            else:
                row = M.iceball
    if b[0].gen == 1 and row == -1 and has(b, i, s, V.rage):
        row = M.rage
    return row


@wp.func
def only_move(b: Batch, i: int, s: int) -> int:
    """The same, and Bide in Gen 2 and trapping moves in Gen 1, with which the Pokemon may still switch"""
    if b[0].gen == 1 and has(b, i, s, V.partialtrappinglock):
        return data(b, i, s, V.partialtrappinglock)
    if b[0].gen < 3 and has(b, i, s, V.bide):
        return M.bide
    return locked_move(b, i, s)

