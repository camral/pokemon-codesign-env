import logging
from types import SimpleNamespace

import numpy as np
import pytest
from gymnasium import spaces
from poke_env.battle import Battle, Pokemon

import pokemon_codesign_env.envs.pokemon_league_env as league_module
from pokemon_codesign_env import make
from pokemon_codesign_env.configs import FormatConfig, TeamSearchConfig
from pokemon_codesign_env.envs import LeagueTeam, PokemonLeagueEnv, get_pokemon_league
from pokemon_codesign_env.team_designer import TeamDesigner


def test_every_generation_has_four_league_opponents_and_a_champion():
    for generation in range(1, 10):
        league = get_pokemon_league(generation)

        assert len(league.trainers) == 5
        assert league.trainers[-1].role == "champion"
        assert all(1 <= len(trainer.team) <= 6 for trainer in league.trainers)


def test_league_and_trainer_selection():
    league = get_pokemon_league(4)

    assert league.region == "Sinnoh"
    assert league.battle_format == "gen4pokemonleague"
    assert league.get_trainer("CYNTHIA").name == "Cynthia"

    with pytest.raises(ValueError, match="Unknown Generation 4 League trainer"):
        league.get_trainer("Leon")


def test_league_sets_include_game_configuration():
    cynthia = get_pokemon_league(4).get_trainer("Cynthia").team[-1]
    molayne = get_pokemon_league(7).get_trainer("Molayne").team
    hau = get_pokemon_league(7).get_trainer("Hau").team[-1]
    geeta = get_pokemon_league(9).get_trainer("Geeta").team[-1]

    assert cynthia.moves == ("Dragon Rush", "Earthquake", "Flamethrower", "Giga Impact")
    assert cynthia.item == "Sitrus Berry"
    assert cynthia.nature == "Quirky"
    assert cynthia.ivs == (30, 30, 30, 30, 30, 30)
    assert molayne[0].ivs == (30, 25, 30, 25, 30, 25)
    assert molayne[-1].ability == "Tangling Hair"
    assert hau.item == "Waterium Z"
    assert hau.evs == (252, 0, 0, 252, 0, 0)
    assert geeta.ability == "Toxic Debris"
    assert geeta.tera_type == "Rock"


@pytest.mark.parametrize(
    ("generation", "opponent"),
    [(1, "Lorelei"), (6, "Diantha"), (8, "Leon"), (9, "Geeta")],
)
def test_representative_league_teams_are_valid(generation, opponent):
    league = get_pokemon_league(generation)
    trainer = league.get_trainer(opponent)

    packed_team = LeagueTeam(league, trainer).yield_team()

    assert packed_team
    assert len(packed_team.split("]")) == len(trainer.team)


def test_league_team_designer_excludes_future_generation_pokemon():
    league = get_pokemon_league(4)
    format_config = FormatConfig.from_showdown(league.battle_format)
    designer = TeamDesigner(TeamSearchConfig(format=format_config))

    species = designer.get_parameter_space("species")["values"]

    assert "Garchomp" in species
    assert "Zoroark" not in species


def test_random_league_team_designer_allows_every_generation():
    format_config = FormatConfig.from_showdown(PokemonLeagueEnv.RANDOM_BATTLE_FORMAT)
    designer = TeamDesigner(TeamSearchConfig(format=format_config))

    species = designer.get_parameter_space("species")["values"]

    assert "Bulbasaur" in species
    assert "Sprigatito" in species


class FakeAgent:
    def update_team(self, team):
        self.team = team.yield_team() if hasattr(team, "yield_team") else team


class FakeLeagueBattleEnv:
    def __init__(self, team, generation, opponent, showdown_path=None, **env_kwargs):
        self.action_space = spaces.Discrete(1)
        self.observation_space = spaces.Dict({"state": spaces.Box(0, 1, (1,))})
        self.format_config = SimpleNamespace(showdown_path=showdown_path)
        self.env = SimpleNamespace(
            agent1=FakeAgent(),
            agent2=FakeAgent(),
            battle1=None,
        )

    def reset(self, seed=None, options=None):
        return {"state": np.zeros(1)}, {}

    def step(self, action):
        self.env.battle1 = SimpleNamespace(won=True, team={})
        return {"state": np.zeros(1)}, 10.0, True, False, {}

    def render(self):
        return None

    def close(self):
        return None


def test_league_episode_advances_through_every_trainer(monkeypatch):
    monkeypatch.setattr(league_module, "PokemonLeagueBattleEnv", FakeLeagueBattleEnv)
    team = LeagueTeam(get_pokemon_league(1), get_pokemon_league(1).get_trainer("Blue"))
    env = PokemonLeagueEnv(team=team, generation=1)

    observation, info = env.reset()
    assert observation["league"].tolist() == [0, 5, 0]
    assert info["trainer"] == "Lorelei"

    for trainer_index in range(1, 5):
        observation, _, terminated, truncated, info = env.step(0)
        assert not terminated
        assert not truncated
        assert observation["league"].tolist() == [trainer_index, 5 - trainer_index, 0]

    _, _, terminated, truncated, info = env.step(0)
    assert terminated
    assert not truncated
    assert info["league_complete"]
    assert info["trainers_defeated"] == 5


def test_league_difficulty_is_validated(monkeypatch):
    monkeypatch.setattr(league_module, "PokemonLeagueBattleEnv", FakeLeagueBattleEnv)
    team = LeagueTeam(get_pokemon_league(1), get_pokemon_league(1).get_trainer("Blue"))

    with pytest.raises(ValueError, match="difficulty must be 0 or 1"):
        PokemonLeagueEnv(team=team, generation=1, difficulty=2)


def test_random_league_samples_once_per_episode(monkeypatch):
    monkeypatch.setattr(league_module, "PokemonLeagueBattleEnv", FakeLeagueBattleEnv)
    team = "Pikachu||lightball|static|thunderbolt|Hardy|||||50|"
    env = PokemonLeagueEnv(team=team, random_league=True)

    observation, info = env.reset(seed=3)
    sampled_generation = info["generation"]

    assert 1 <= sampled_generation <= 9
    assert observation["league_generation"] == sampled_generation
    assert info["random_league"]
    assert env.battle_format == "gen9pokemonleague"

    env.step(0)
    assert env.league.generation == sampled_generation


def test_random_league_and_fixed_generation_are_mutually_exclusive():
    team = "Pikachu||lightball|static|thunderbolt|Hardy|||||50|"

    with pytest.raises(ValueError, match="generation is required"):
        PokemonLeagueEnv(team=team)
    with pytest.raises(ValueError, match="generation must be omitted"):
        PokemonLeagueEnv(team=team, generation=4, random_league=True)


def test_hard_mode_state_uses_standard_packed_team_fields():
    team = "Pikachu||lightball|static|thunderbolt,quickattack|Hardy|||||50|"
    states = (
        league_module.LeaguePokemonState(
            hp=42,
            status="par",
            move_pp=(7, 18),
            item=None,
        ),
    )

    restored = league_module._apply_team_state(team, states)
    fields = restored.split("|")
    misc = fields[11].split(",")

    assert len(fields) == 12
    assert fields[2] == ""
    assert misc[2] == "pcg1016a070i"


def test_hard_mode_moves_fainted_pokemon_behind_survivors():
    team = "]".join(
        [
            "Pikachu||lightball|static|thunderbolt|Hardy|||||50|",
            "Raichu||lightball|static|thunderbolt|Hardy|||||50|",
        ]
    )
    states = (
        league_module.LeaguePokemonState(0, None, (0,), None),
        league_module.LeaguePokemonState(42, None, (7,), "lightball"),
    )

    restored = league_module._apply_team_state(team, states)

    assert restored.split("]")[0].startswith("Raichu|")
    assert restored.split("]")[1].startswith("Pikachu|")


def test_hard_mode_state_follows_the_team_sheet_and_reaches_showdown():
    """poke-env lists a benched Pokemon with a carried status first, and its own packing drops the state."""
    team = "|snorlax||noability|tackle,rest|Hardy|||||50|,,]|gengar||noability|surf|Hardy|||||50|,,"
    battle = Battle("battle-gen4pokemonleague-1", "Player 1", logging.getLogger("test"), gen=4)
    battle.player_role = "p1"
    battle.parse_message(["", "-status", "p1: Gengar", "brn"])
    mon = lambda name, moves, condition, active: dict(ident=f"p1: {name}", details=f"{name}, L50, M", condition=condition, active=active,  # noqa: E731
                                                      moves=moves, baseAbility="noability", item="", stats={})
    pokemon = [mon("Snorlax", ["tackle", "rest"], "200/220", True), mon("Gengar", ["surf"], "100/120 brn", False)]
    battle.parse_request(dict(side=dict(pokemon=pokemon)))
    assert [pokemon.species for pokemon in battle.team.values()] == ["gengar", "snorlax"]

    carried = league_module._apply_team_state(team, league_module._snapshot_team(battle, league_module._team_order(battle, team)))
    first, second = carried.split("]")

    assert first.startswith("|snorlax|") and first.endswith(",,pcg105k01k0g,,,")
    assert second.startswith("|gengar|") and second.endswith(",,pcg102sb0o,,,")
    assert league_module.CarriedTeam(carried).yield_team() == carried

    order, magikarp = league_module._team_order(battle, team), Pokemon(gen=4, species="magikarp")
    magikarp._add_move("splash")
    battle.team["p1: Snorlax"].transform(magikarp)  # a battle can end while a Pokemon has the moves of another
    assert league_module._snapshot_team(battle, order)[0].move_pp == (56, 16)


@pytest.mark.parametrize("generation", [1, 2])
def test_a_hard_league_battle_can_end_as_it_starts(generation, monkeypatch):
    """In Gens 1 and 2 a carried poison takes the last Pokemon as it enters: a loss, told by the next step. On a live server."""
    env, _ = make("league", generation=generation, difficulty=1, backend="showdown")
    try:
        env.reset(seed=0)
        league = env
        while not isinstance(league, PokemonLeagueEnv):
            league = league.env
        battle_env, snapshot = league._battle_env, league_module._snapshot_team

        def last_one_standing(battle, order):
            return tuple(league_module.LeaguePokemonState(int(k == 0), "psn" if k == 0 else None, state.move_pp, state.item)
                         for k, state in enumerate(snapshot(battle, order)))

        def win(action):
            battle_env.env.battle1._won = True
            return {}, 0.0, True, False, {}

        with monkeypatch.context() as patch:
            patch.setattr(league_module, "_snapshot_team", last_one_standing)
            patch.setattr(battle_env, "step", win)
            observation, _, terminated, truncated, info = env.step(0)
        assert battle_env.env.battle1.finished and not (terminated or truncated) and info["battle_won"]
        assert observation["action_mask"].tolist() == [1] + [0] * (len(observation["action_mask"]) - 1)

        _, reward, terminated, truncated, info = env.step(0)
        assert terminated and not truncated and reward < -10
        assert not info["battle_won"] and not info["league_complete"] and info["trainers_defeated"] == 1

        observation = env.reset(seed=1)[0]
        assert not battle_env.env.battle1.finished
        env.step(int(observation["action_mask"].argmax()))
    finally:
        env.close()
