"""The Warp backend as an environment: designs become the teams that Showdown would play, and steps, infos and replays are those of the package"""

import dataclasses
import collections
import itertools
import re
import warnings

import numpy as np
import pytest

wp = pytest.importorskip("warp")
torch = pytest.importorskip("torch")

from gymnasium.vector.utils import batch_space  # noqa: E402
from test_warp_engine import SHOWDOWN, choice_of, needs_showdown, packed, play_in_showdown, told  # noqa: E402

from pokemon_codesign_env.configs import TeamSearchConfig  # noqa: E402
from pokemon_codesign_env.envs.pokemon_league_env import get_pokemon_league  # noqa: E402
from pokemon_codesign_env import bundled, showdown  # noqa: E402
from pokemon_codesign_env.gym_utils import make, make_vec  # noqa: E402
from pokemon_codesign_env.team_designer import TeamDesigner  # noqa: E402
from pokemon_codesign_env.warp_engine.designs import TeamDesigns, bundled_format, design_space  # noqa: E402
from pokemon_codesign_env.warp_engine.engine import Engine  # noqa: E402
from pokemon_codesign_env.warp_engine.play import SKIP  # noqa: E402
from pokemon_codesign_env.warp_engine.sheets import read_sheet  # noqa: E402
from pokemon_codesign_env.warp_engine.state import TEAMS  # noqa: E402
from pokemon_codesign_env.warp_engine.tables import ABILITY_IDS, GENERATIONS, ITEM_IDS, MOVE_IDS, SPECIES, STATS, STATUS, Tables  # noqa: E402
from pokemon_codesign_env.warp_engine.vector_env import SUPPORTED, WarpVecEnv  # noqa: E402

FORMAT = bundled_format("gen4customgame", SHOWDOWN)
ALL = dict.fromkeys(("species", "evs", "ivs", "moves", "items", "natures", "abilities", "happiness", "gender"), "optimized")


def optional(gen: int, mode: str) -> dict:
    return dict(tera_types=mode) if gen == 9 else {}


def sheets(config: TeamSearchConfig, lanes: int, designs: list | None = None) -> dict[str, np.ndarray]:
    """The teams that a batch of designs becomes, ``[slot, ..., lane]``"""
    engine = Engine(None, np.zeros((lanes, 4)), config.format.generation)
    maker = TeamDesigns(engine, config, np.random.default_rng(0).integers(0, 65536, (lanes, 4)))
    if designs:
        maker.give(dict(enumerate(designs)))
    maker.fill(engine._batch, 0, wp.ones(lanes, dtype=bool))
    return {name: getattr(engine.battles, name).numpy()[0] for name in TEAMS}


@pytest.mark.parametrize("gen", GENERATIONS)
@pytest.mark.parametrize("limits", [{}, dict(ev_budget=0), dict(ev_budget=300, iv_budget=60, level_mean=37, team_size=3)])
def test_designs_become_the_same_teams(limits, gen):
    config = TeamSearchConfig(format=bundled_format(f"gen{gen}pokemonleague", SHOWDOWN), **ALL, **limits, **optional(gen, "optimized"))
    space, designer, tables = design_space(config), TeamDesigner(config, validate_teams=False), Tables(gen)
    space.seed(0)
    designs, teams = [space.sample() for _ in range(200)], []
    for design in designs:
        assert space.contains(design)
        designer.set_optimizable_parameter_values(design)
        teams.append(read_sheet(designer.yield_team(), tables))
    got, want = sheets(config, 200, designs), Engine(None, np.zeros((200, 4)), gen).team_arrays([[team, team] for team in teams])
    size = config.team_size
    for name in TEAMS:
        ours, theirs = (got[name], want[name][0]) if name == "size" else (got[name][:size], want[name][0][:size])
        assert (ours == theirs).all(), name


@pytest.mark.parametrize("gen", GENERATIONS)
def test_random_attributes_follow_the_designer(gen):
    """Every draw is legal, and spread as the Python designer spreads it"""
    form = bundled_format(f"gen{gen}pokemonleague", SHOWDOWN)
    config = TeamSearchConfig(format=form, **optional(gen, "random"), ev_budget=700, iv_budget=90, level_mean=50, level_std=8, ivs="random", items="random",
                              natures="random", abilities="random", happiness="random")
    lanes, tables = 4096, Tables(gen)
    got = sheets(config, lanes)
    space = design_space(TeamSearchConfig(format=form, species="optimized"))
    drawn = [name for name in space["pokemon_0"]["species"].values if space.legal_values("moves", name)]
    names, rows = SPECIES, {tables.species_id[re.sub("[^a-z0-9]", "", x.lower())]: x for x in drawn if not x.endswith("-Gmax")}
    for lane in range(300):
        team = [rows[int(x)] for x in got["start_species"][:, lane]]
        assert space.team_is_trackable({f"pokemon_{k}": dict(species=name) for k, name in enumerate(team)})
        for slot, name in enumerate(team):
            moves = [int(x) for x in got["start_moves"][slot, :, lane] if x >= 0]
            legal = {MOVE_IDS[re.sub("[^a-z0-9]", "", move.lower())] for move in space.legal_values("moves", name)}
            assert len(set(moves)) == len(moves) == min(4, len(legal)) and set(moves) <= legal, name
    designer = TeamDesigner(config, validate_teams=False)
    designer.rng = np.random.default_rng(1)
    count = 1000
    teams = [read_sheet(designer.yield_team(), tables) for _ in range(count)]
    want = Engine(None, np.zeros((count, 4)), gen).team_arrays([[team, team] for team in teams])
    for name in ("level", "happiness", "raised", "lowered", "start_item", "start_species", "start_gender", "hidden_power", "hp_spread", *["tera_type"] * (gen == 9),
                 *(("spread", k) for k in range(len(STATS)))):
        ours, theirs = (x[name].astype(float) if isinstance(name, str) else x[name[0]][:, name[1]].astype(float) for x in
                        (got, {key: value[0] for key, value in want.items()}))
        error = np.hypot(ours.std() / ours.size ** 0.5, theirs.std() / theirs.size ** 0.5)
        assert abs(ours.mean() - theirs.mean()) <= 5 * error, name
        assert ours.std() == pytest.approx(theirs.std(), rel=0.1), name
    counts = np.bincount(got["start_species"].ravel(), minlength=len(names))[list(rows)]
    mean = counts.sum() / len(drawn) * np.array([1 + (f"{name}-Gmax" in drawn) for name in rows.values()])
    assert ((counts - mean) ** 2 / mean).sum() < len(rows) + 6 * (2 * len(rows)) ** 0.5  # close to uniform
    assert set(got["start_item"].flat) <= {0, *ITEM_IDS.values()}


def host(x):
    """Tensors as NumPy arrays"""
    return {name: host(value) for name, value in x.items()} if isinstance(x, dict) else x.cpu().numpy() if torch.is_tensor(x) else x


def play(env, steps: int, seed: int = 0):
    """Random legal actions; yields the result of every step, as NumPy arrays"""
    rng = np.random.default_rng(seed)
    observation, infos = map(host, env.reset(seed=seed))
    yield observation, None, None, None, infos
    for _ in range(steps):
        mask = observation["action_mask"]
        result = [host(x) for x in env.step((rng.random(mask.shape) * mask).argmax(1))]
        observation = result[0]
        yield result


@pytest.mark.parametrize("kind", [dict(opponent="random"), dict(opponent="max_base_power"), dict(opponent="simple_heuristics"),
                                  dict(opponent="simple_heuristics", format_config=FORMAT), *(
                                      dict(opponent="league", generation=gen, difficulty=hard) for gen in SUPPORTED for hard in (0, 1)),
                                  dict(opponent="league", random_league=True, difficulty=0), dict(opponent="league", random_league=True, difficulty=1)])
def test_environment_steps(kind):
    lanes = 32
    env = WarpVecEnv(lanes, render_mode="html", **kind)
    assert env.observation_space == batch_space(env.single_observation_space, lanes)
    seen, drawn, ended = collections.Counter(), set(), 0
    for k, (observation, reward, terminated, truncated, infos) in enumerate(play(env, (400 if kind.get("generation", 9) > 2 else 600) if "difficulty" in kind else 150)):
        assert env.observation_space.contains(observation) and observation["action_mask"].any(1).all()
        for name in infos:
            assert name.startswith("_") or infos[f"_{name}"].dtype == bool
        seen.update(name for name in infos if not name.startswith("_"))
        if k == 0:
            continue
        done = terminated | truncated
        ended += done.sum()
        assert reward.dtype == np.float64 and not (terminated & truncated).any()
        assert (infos.get("_final_obs", np.zeros(lanes, dtype=bool)) == done).all()
        for lane in np.flatnonzero(done):
            final = {name: value[lane] for name, value in infos["final_obs"].items()}
            assert env.single_observation_space.contains(final)
            if env.leagues and terminated[lane]:
                complete = infos["league_complete"][lane]
                assert complete == (infos["battle_won"][lane] and final["league"][1] == 1)
                assert infos["trainers_defeated"][lane] == final["league"][0] + complete
        if env.leagues and "_defeated_trainer" in infos:
            for lane in np.flatnonzero(infos["_defeated_trainer"]):
                assert infos["battle_won"][lane] and not done[lane] and infos["trainer_index"][lane] == observation["league"][lane, 0] > 0
                assert infos["defeated_trainer"][lane] == get_pokemon_league(infos["generation"][lane]).trainers[observation["league"][lane, 0] - 1].name
        if env.leagues:
            assert ((infos["generation"] == observation["league_generation"]) | done).all() and (infos["random_league"] == env.random_league).all()
            assert all(len(get_pokemon_league(g).trainers) == a + b for g, (a, b, _) in zip(observation["league_generation"], observation["league"]))
            drawn.update(observation["league_generation"].tolist())
    assert ended > lanes and not env.engine.battles.problem.numpy().any()
    pages = env.render()
    assert sum(page is not None for page in pages) > lanes // 2 and env.render(3) == pages[3]
    assert all("\n|start\n" in page and ("\n|win|" in page or "\n|tie" in page) for page in pages if page)
    common = {"embodiment_rejected", "final_obs", "final_info", "episode"}
    league = {"generation", "random_league", "difficulty", "trainer_index", "trainer", "trainers_defeated", "battle_won", "league_complete",
              "defeated_trainer"}
    assert set(seen) == (common | league if env.leagues else common)
    assert len(drawn) == (9 if kind.get("random_league") else len(env.leagues))


def test_seeds_and_designs():
    config = TeamSearchConfig(format=FORMAT, species="optimized", moves="optimized")
    env = WarpVecEnv(4, embodiment_config=config)
    runs = [[(o, r) for o, r, *_ in play(env, 60, seed)] for seed in (3, 3, 4)]
    same = [all(all((a[name] == b[name]).all() for name in a) and (r is None or (r == s).all()) for (a, r), (b, s) in zip(runs[0], run))
            for run in runs[1:]]
    assert same == [True, False]

    env.embodiment_space.seed(0)
    design, bad = env.embodiment_space.sample(), {"pokemon_0": {}}
    options = [dict(embodiment=x) for x in (design, bad, None, env.embodiment_space.to_index(design))]
    observation, infos = map(host, env.reset(seed=0, options=options))
    assert infos["embodiment_rejected"].tolist() == [False, True, False, False] and infos["embodiment_rejection_reason"][1]
    assert observation["action_mask"][1].tolist() == [1] + [0] * 9 and not observation["continuous"][1].any()
    with pytest.raises(RuntimeError, match="rejected"):
        env.step(np.zeros(4, dtype=int))
    species = env.engine.battles.start_species.numpy()[0]
    want = [env.engine.tables.species_id[re.sub("[^a-z0-9]", "", mon["species"].lower())] for mon in design.values()]
    assert species[:, 0].tolist() == species[:, 3].tolist() == want
    env.reset(options=dict(embodiment=design))
    for _ in range(200):  # an automatic reset keeps the design
        env.step(env.match.agent.encode()["action_mask"].numpy().argmax(1))
    assert (env.engine.battles.start_species.numpy()[0] == np.array(want)[:, None]).all()
    assert env.validate_embodiments([design, bad, None, 3])[0] is None and all(env.validate_embodiments([design, bad, None, 3])[1:])


def test_make_vec():
    """The Warp backend behind the package's own constructor and wrappers"""
    config = TeamSearchConfig(format=FORMAT, species="optimized")
    env, bases = make_vec(num_envs=8, embodiment_config=config)
    observation, infos, rejected = map(host, env.reset(seed=0, embodiment=bases))
    assert not rejected.any() and env.observation_space.contains(observation)
    total, length = np.zeros(8), np.zeros(8)
    ended = 0
    for _ in range(300):
        kept = env.step(torch.from_numpy(observation["action_mask"].argmax(1)))
        assert all(torch.is_tensor(x) and x.device == env.env.device for x in (*kept[0].values(), *kept[1:4]))
        observation, reward, terminated, truncated, infos = map(host, kept)
        total += reward
        length += 1
        for lane in np.flatnonzero(terminated | truncated):
            assert infos["episode"]["r"][lane] == pytest.approx(total[lane]) and infos["episode"]["l"][lane] == length[lane]
            total[lane] = length[lane] = 0
            ended += 1
    assert ended
    _, infos, rejected = env.reset(embodiment=[bases[0]] * 7 + [{}])
    assert rejected.tolist() == [False] * 7 + [True]
    env.close()
    with pytest.raises(ValueError, match="backend"):
        make_vec(backend="jax")


def test_tensors_are_kept_and_moved_safely():
    """What a step returned stays as it was, and Torch reads only finished work: both devices give the same episodes"""
    runs = {}
    for device in dict.fromkeys(("cuda" if torch.cuda.is_available() else "cpu", "cpu")):
        env = WarpVecEnv(16, device=device)
        observation, _ = env.reset(seed=5)
        kept = []
        for k in range(40):
            result = env.step((observation["action_mask"] * torch.arange(1, 11, device=device).roll(k)).argmax(1))
            observation = result[0]
            kept.append((observation, host(observation), result[1], host(result[1])))
        assert all((host(a)[name] == b[name]).all() for a, b, _, _ in kept for name in b) and all((host(r) == s).all() for _, _, r, s in kept)
        runs[device] = [(b, s) for _, b, _, s in kept]
    first, *others = runs.values()
    for other in others:
        for (a, r), (b, s) in zip(first, other):
            assert np.allclose(r, s, atol=1e-12) and all(np.allclose(a[name], b[name], atol=1e-6) for name in a)


def test_what_the_engine_does_not_play():
    with pytest.raises(NotImplementedError, match="backend='showdown'"):
        WarpVecEnv(2, format_config=dataclasses.replace(FORMAT, format_id="gen4ou"))
    with pytest.raises(ValueError, match="at most 6"):
        WarpVecEnv(2, embodiment_config=TeamSearchConfig(format=FORMAT, team_size=7))


@needs_showdown
@pytest.mark.parametrize("gen, difficulty", [(1, 1), (2, 1), (3, 1), (4, None), (4, 1), (5, 1), (6, None), (6, 1), (7, 1), (8, 1), (9, None), (9, 1)])
def test_replays_are_showdowns_logs(gen, difficulty):
    kind = dict(opponent={4: "random", 6: "max_base_power", 9: "simple_heuristics"}[gen]) if difficulty is None else dict(opponent="league", generation=gen, difficulty=difficulty)
    env, battles = WarpVecEnv(24, render_mode="html", **kind), []
    for _ in play(env, 120):
        battles += [battle for battle in env.recorder.finished if battle and not any(battle is x for x in battles)]
    tables, records = Tables(gen), []
    names = dict(species=SPECIES, item={0: "", **{k: name for name, k in ITEM_IDS.items()}}, move=list(MOVE_IDS))
    for k, battle in enumerate(battles):
        teams, asked = battle["teams"], []
        choices = [{f"p{s + 1}": choice_of(x) for s, x in enumerate(choice.tolist()) if x >= 0}
                   for choice in battle["choices"]]
        assert all(choice[0] != SKIP for choice in battle["choices"])
        for s in range(2):
            team = []
            for slot in range(teams["size"][s]):
                at = {name: teams[name][s, slot] for name in TEAMS if name != "size"}
                team.append(sheet_of(at, tables, names))
            asked.append(packed(team, tables))
        orders = ["".join(str(x + 1) for x in teams["start_order"][s, :teams["size"][s]]) for s in range(2)]
        records.append(dict(id=k, format=f"gen{gen}pokemonleague" if difficulty or gen == 4 else f"gen{gen}customgame", orders=orders, seed=",".join(map(str, battle["seed"])), teams=asked, choices=choices))
    assert len(battles) >= 24
    for page, result in zip(env.recorder.play(battles), play_in_showdown(records)):
        assert "error" not in result, result["error"]
        opening, log = page.split('class="battle-log-data">')[1].split("</script>")[0].split("\n|start\n")
        if "preview" in result:
            shown = [line for line in result["preview"]["told"] if line.startswith(("|clearpoke", "|poke|", "|teampreview"))]
            assert len(shown) > 3 and "\n".join(shown) in opening
        log = log.strip().split("\n")
        want = [line for part in result["told"] for line in ["|", *told(part)]][1:]
        assert result["ended"] and log == want


def sheet_of(at: dict, tables: Tables, names: dict) -> dict:
    """A team member with the arrays ``at``. The arrays hold IV + EV / 4, so this finds IVs that also give the Hidden Power."""
    raised, lowered = (STATS[at[name] - 1] if at[name] else None for name in ("raised", "lowered"))
    mon = dict(species=names["species"][at["start_species"]], level=int(at["level"]), item=names["item"][at["start_item"]],
               nature=next(name for name, pair in tables.natures.items() if (tuple(pair) == (raised, lowered) if raised else pair[0] == pair[1])),
               ability=next(name for name, k in ABILITY_IDS.items() if k == at["start_ability"]),
               moves=[names["move"][x] for x in at["start_moves"] if x >= 0], **(dict(teraType=list(tables.type_id)[at["tera_type"]]) if tables.gen == 9 else {}), gender={0: "N", 1: "M", 2: "F", -1: ""}[int(at["start_gender"])],
               happiness=int(at["happiness"]), shiny=bool(at["shiny"]), gigantamax=bool(at["gigantamax"]))
    if tables.gen < 3:  # it reads the two lowest bits of a DV, half an IV, and the highest one
        ways = itertools.product((0, 2), *(list({(dv // 8, dv % 4): 2 * dv for dv in range(16) if 0 <= total - 2 * dv < 64}.values()) for total in at["spread"]))
    else:  # it reads the two lowest bits
        ways = ([bits + (28 if k and at["spread"][k - 1] >= 28 + bits else 0) for k, bits in enumerate(low)] for low in itertools.product(range(4), repeat=6))
    for way in ways:
        ivs = dict(zip(("hp", *STATS), way))
        kind, power = tables.hidden_power(ivs)
        evs = {stat: 4 * int(at["spread"][k] - ivs[stat]) for k, stat in enumerate(STATS)}
        if (tables.type_id.get(kind, 0), power) == (at["hidden_type"], at["hidden_power"]) and all(0 <= ev <= 252 for ev in evs.values()):
            tries = (dict(ivs=ivs | dict(hp=way[0] + 4 * k), evs=evs | dict(hp=ev)) for k in range(8) for ev in range(0, 256, 4))
            if both := next((both for both in tries if both["ivs"]["hp"] + both["evs"]["hp"] // 4 == at["hp_spread"]), None):
                break
    else:
        raise AssertionError(f"no IVs give {at}")
    mon |= both
    if at["start_hp"] >= 0:
        mon |= dict(hp=int(at["start_hp"]), status=list(STATUS)[at["start_status"]], pp=at["start_pp"][:len(mon["moves"])].tolist())
    return mon


@pytest.mark.parametrize("kind", [dict(opponent="random"), dict(opponent="league", generation=1, difficulty=1)])
def test_make_plays_as_make_vec_does(kind):
    """One environment without the batch axis, which waits for a reset where the vector environment starts the next episode"""
    (env, base), (vec, _) = make(render_mode="html", **kind), make_vec(num_envs=1, **kind)
    assert base == {} and env.render() is None
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)
    (observation, info, rejected), (batch, *_) = env.reset(seed=7), vec.reset(seed=7)
    assert rejected.tolist() == [False] and info["embodiment_rejected"] is False
    for _ in range(2000):
        assert env.observation_space.contains(host(observation)) and all((observation[name] == batch[name][0]).all() for name in batch)
        action = int(observation["action_mask"].argmax())
        observation, reward, terminated, truncated, info = env.step(action)
        batch, rewards, *flags, infos = vec.step(torch.tensor([action]))
        assert type(reward) is float and reward == rewards.item() and (terminated, truncated) == tuple(x.item() for x in flags)
        assert info.get("trainer") == (infos["final_info"] if terminated or truncated else infos).get("trainer", [None])[0]
        if terminated or truncated:
            break
    assert all((observation[name] == value[0]).all() for name, value in infos["final_obs"].items())
    assert env.render().startswith("<!DOCTYPE html>") and "\n|win|" in env.render()
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)
    env.reset()
    env.step(int(env.reset()[0]["action_mask"].argmax()))
    env.close()


def test_make_with_designs():
    env, base = make(embodiment_config=TeamSearchConfig(format=FORMAT, species="optimized"))
    design = env.embodiment_space.sample()
    env.reset(seed=0)
    assert env.embodiment == base
    env.reset(seed=0, embodiment=design)
    assert env.embodiment == design and env.validate_embodiment(design) and not env.validate_embodiment({})
    observation, info, rejected = env.reset(embodiment={"pokemon_0": {}})
    assert rejected.tolist() == [True] and info["embodiment_rejected"] and info["embodiment_rejection_reason"]
    with pytest.raises(RuntimeError, match="rejected"):
        env.step(0)


def test_options_of_the_other_backend():
    for build in (make, make_vec):
        with pytest.raises(TypeError, match="max_action_space_size.*backend='showdown'"):
            build(max_action_space_size=26)
        with pytest.raises(ValueError, match="backend"):
            build(backend="jax")


@needs_showdown
@pytest.mark.parametrize("gen", GENERATIONS)
def test_bundled_answers_are_showdowns(gen, monkeypatch):
    """The files that stand in for Showdown where it is not built"""
    for name in (f"gen{gen}customgame", f"gen{gen}pokemonleague"):
        filters = [((), ()), ((1, gen), ()), ((), ("water", "Fire")), ((gen,), ("grass",))]
        answers = []
        for node in (True, False):
            with monkeypatch.context() as patch:
                patch.setattr(showdown, "_CATALOG_CACHE", {})
                if not node:
                    patch.setattr(showdown.shutil, "which", lambda name: None)
                    patch.setattr(showdown.subprocess, "run", None)
                answers.append([showdown.get_format_rules(name, SHOWDOWN), *[showdown.get_parameter_catalog(name, SHOWDOWN, *x)[1] for x in filters]])
        for asked, kept in zip(*answers):
            if "seen" in asked:  # numbered by the full list alone
                asked, kept = ({key: value for key, value in x.items() if key != "seen"} for x in (asked, kept))
            assert asked == kept
        assert name in bundled.FORMATS
    monkeypatch.setattr(showdown.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="needs Node.js"):
        showdown.get_format_rules(f"gen{gen}ou", SHOWDOWN)


def test_a_battle_past_a_limit_warns_once():
    env = WarpVecEnv(4)
    observation, _ = env.reset(seed=0)
    act = lambda observation: observation["action_mask"].int().argmax(1)  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        observation, *_ = env.step(act(observation))
    env.engine.battles.problem.assign(np.array([0, 6, 0, 0]))
    env.match.opponent.view.problem.assign(np.array([0, 0, 0, 1]))
    with pytest.warns(RuntimeWarning, match=r"2 battle.*messages between two choices, the moves known.*\[1, 3\]"):
        observation, *_ = env.step(act(observation))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env.step(act(observation))
        env.reset(seed=1)
    env.engine.battles.problem.assign(np.array([0, 1, 0, 0]))
    with pytest.warns(RuntimeWarning, match="handlers of one event"):
        env.step(act(env._observe()))
