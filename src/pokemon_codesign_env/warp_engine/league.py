"""A Pokemon League: the trainers' teams, and what a hard League carries from one battle into the next."""

import warp as wp

from .state import MOVES, TEAM, Batch, Battles
from .view import EMPTY, FAINTED, UNKNOWN, Views, most_pp

wp.set_module_options({"enable_backward": False, "max_unroll": 1, "optimization_level": 2})


@wp.func(inline=False)
def copy_mon(source: Batch, j: int, t: int, place: int, b: Batch, i: int, s: int, slot: int):
    """Copy one Pokemon of a team sheet: all of ``state.TEAMS`` but the size"""
    b[0].level[s, slot, i] = source[0].level[t, place, j]
    b[0].hp_spread[s, slot, i] = source[0].hp_spread[t, place, j]
    b[0].start_gender[s, slot, i] = source[0].start_gender[t, place, j]
    b[0].happiness[s, slot, i] = source[0].happiness[t, place, j]
    b[0].hidden_type[s, slot, i] = source[0].hidden_type[t, place, j]
    b[0].hidden_power[s, slot, i] = source[0].hidden_power[t, place, j]
    b[0].raised[s, slot, i] = source[0].raised[t, place, j]
    b[0].lowered[s, slot, i] = source[0].lowered[t, place, j]
    b[0].shiny[s, slot, i] = source[0].shiny[t, place, j]
    b[0].start_species[s, slot, i] = source[0].start_species[t, place, j]
    b[0].start_item[s, slot, i] = source[0].start_item[t, place, j]
    b[0].start_ability[s, slot, i] = source[0].start_ability[t, place, j]
    b[0].tera_type[s, slot, i] = source[0].tera_type[t, place, j]
    b[0].gigantamax[s, slot, i] = source[0].gigantamax[t, place, j]
    b[0].start_hp[s, slot, i] = source[0].start_hp[t, place, j]
    b[0].start_status[s, slot, i] = source[0].start_status[t, place, j]
    for stat in range(5):
        b[0].spread[s, slot, stat, i] = source[0].spread[t, place, stat, j]
    for k in range(MOVES):
        b[0].start_moves[s, slot, k, i] = source[0].start_moves[t, place, k, j]
        b[0].start_pp[s, slot, k, i] = source[0].start_pp[t, place, k, j]


@wp.func(inline=False)
def copy_team(source: Batch, j: int, t: int, b: Batch, i: int, s: int):
    b[0].size[s, i] = source[0].size[t, j]
    for slot in range(TEAM):
        copy_mon(source, j, t, slot, b, i, s, slot)


@wp.func(inline=False)
def carry_over(v: Views, b: Batch, spare: Batch, i: int):
    """``_snapshot_team`` and ``_apply_team_state``: HP, status, PP and item as the player knows them, the fainted last"""
    me = v[0].me
    size = b[0].size[me, i]
    for k in range(size):
        b[0].start_hp[me, k, i] = v[0].hp[me, k, i]
        b[0].start_status[me, k, i] = wp.where(v[0].status[me, k, i] == FAINTED, 0, v[0].status[me, k, i])
        item = v[0].item[me, k, i]
        b[0].start_item[me, k, i] = wp.where(item == UNKNOWN or item == EMPTY, 0, item)
        for slot in range(MOVES):
            if b[0].start_moves[me, k, slot, i] >= 0 and b[0].start_pp[me, k, slot, i] < 0:  # unless the player never heard of it
                b[0].start_pp[me, k, slot, i] = most_pp(v, b[0].start_moves[me, k, slot, i])
            for n in range(v[0].moves_known[me, k, i]):
                if v[0].key[me, k, n, i] == b[0].start_moves[me, k, slot, i]:
                    b[0].start_pp[me, k, slot, i] = v[0].pp[me, k, n, i]
    copy_team(b, i, me, spare, i, 0)
    place = int(0)
    for fainted in range(2):
        for k in range(size):
            if int(spare[0].start_hp[0, k, i] == 0) == fainted:
                copy_mon(spare, i, 0, k, b, i, me, place)
                place += 1


@wp.kernel
def _carry_over(v: Views, b: Batch, spare: Batch):
    carry_over(v, b, spare, wp.tid())


@wp.kernel
def _copy_team(source: Batch, t: int, b: Batch, s: int):
    i = wp.tid()
    copy_team(source, i, t, b, i, s)


@wp.kernel
def _next_battle(v: Views, b: Batch, spare: Batch, last_of: wp.array(dtype=int), hard: bool, terminated: wp.array(dtype=bool),
        truncated: wp.array(dtype=bool),
                 trainer: wp.array(dtype=int), fresh: wp.array(dtype=bool), done: wp.array(dtype=bool)):
    """After a step: a won battle leads to the next trainer, any other end to a new episode"""
    i = wp.tid()
    fresh[i] = terminated[i] or truncated[i]
    done[i] = fresh[i]
    if last_of.shape[0] > 0 and terminated[i] and b[0].winner[i] == v[0].me and last_of[trainer[i]] == 0:
        done[i] = False
        trainer[i] = trainer[i] + 1
        if hard:
            carry_over(v, b, spare, i)


@wp.kernel
def _deal(v: Views, b: Batch, sheets: Batch, trainers: Batch, first_of: wp.array(dtype=int), trainer: wp.array(dtype=int),
          fresh: wp.array(dtype=bool), done: wp.array(dtype=bool), seeds: wp.array(dtype=int), ticks: wp.array(dtype=int)):
    """Hand out the teams of the battles that begin, but the player's own only at the start of an episode, which draws its League from those there are"""
    i = wp.tid()
    if done[i]:
        trainer[i] = 0
        if first_of.shape[0] > 1:
            trainer[i] = first_of[wp.randi(wp.rand_init(seeds[i], ticks[i]), 0, first_of.shape[0])]
            ticks[i] = ticks[i] + 1
        copy_team(sheets, i, 0, b, i, v[0].me)
    if fresh[i] and first_of.shape[0] > 0:
        copy_team(trainers, trainer[i], 0, b, i, 1 - v[0].me)


def blank(engine, teams: list | None = None) -> wp.array:
    """A batch that holds only team sheets: those given, on side 0, or empty ones for the engine's lanes"""
    b = Battles()
    if teams is None:
        for name in engine.sheet_names:
            setattr(b, name, wp.zeros_like(getattr(engine.battles, name)))
    else:
        for name, value in engine.team_arrays([[team, team] for team in teams]).items():
            setattr(b, name, engine.array(value))
    batch = wp.array([b], dtype=Battles, device=engine.device)
    batch.battles = b  # the struct holds bare pointers: this keeps the arrays alive
    return batch
