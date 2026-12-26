import json
from dataclasses import dataclass
from enum import IntEnum
from importlib.resources import files
from pathlib import Path
from threading import Lock

import numpy as np
from gymnasium import Env, spaces
from poke_env.battle import Move
from poke_env.data import to_id_str
from poke_env.player import SimpleHeuristicsPlayer
from poke_env.teambuilder import ConstantTeambuilder, Teambuilder, TeambuilderPokemon

from pokemon_codesign_env.envs.base import BaselineOpponentEnv
from pokemon_codesign_env.showdown import validate_team

StatSpread = tuple[int, int, int, int, int, int]
LEAGUE_STATE_PREFIX = "pcg1"
STATUS_CODES = {
    None: "0",
    "brn": "b",
    "frz": "f",
    "par": "a",
    "psn": "p",
    "slp": "s",
    "tox": "t",
}


@dataclass(frozen=True, slots=True)
class LeaguePokemon:
    """One Pokemon exactly as configured by its source game."""

    species: str
    level: int
    moves: tuple[str, ...]
    ability: str | None = None
    item: str | None = None
    nature: str | None = None
    evs: StatSpread = (0, 0, 0, 0, 0, 0)
    ivs: StatSpread = (31, 31, 31, 31, 31, 31)
    gender: str | None = None
    gmax: bool = False
    tera_type: str | None = None


@dataclass(frozen=True, slots=True)
class LeagueTrainer:
    """One Elite Four, Champion Cup, or Champion opponent."""

    name: str
    team: tuple[LeaguePokemon, ...]
    role: str = "elite_four"


class LeagueDifficulty(IntEnum):
    EASY = 0
    HARD = 1


@dataclass(frozen=True, slots=True)
class LeaguePokemonState:
    hp: int
    status: str | None
    move_pp: tuple[int, ...]
    item: str | None


@dataclass(frozen=True, slots=True)
class PokemonLeague:
    """The representative Pokemon League used for one generation."""

    generation: int
    region: str
    game: str
    trainers: tuple[LeagueTrainer, ...]
    note: str | None = None

    @property
    def battle_format(self) -> str:
        return f"gen{self.generation}pokemonleague"

    def get_trainer(self, name: str) -> LeagueTrainer:
        trainer_id = to_id_str(name)
        for trainer in self.trainers:
            if to_id_str(trainer.name) == trainer_id:
                return trainer
        available = ", ".join(trainer.name for trainer in self.trainers)
        raise ValueError(
            f"Unknown Generation {self.generation} League trainer {name!r}. "
            f"Available: {available}."
        )


def _load_pokemon(data: dict) -> LeaguePokemon:
    return LeaguePokemon(
        species=data["species"],
        level=data["level"],
        moves=tuple(data["moves"]),
        ability=data["ability"],
        item=data["item"],
        nature=data["nature"],
        evs=tuple(data["evs"]),
        ivs=tuple(data["ivs"]),
        gender=data["gender"],
        gmax=data["gmax"],
        tera_type=data["tera_type"],
    )


def _load_league(generation: int) -> PokemonLeague:
    path = files(__package__).joinpath("leagues", f"gen{generation}.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    trainers = tuple(
        LeagueTrainer(
            name=trainer["name"],
            role=trainer["role"],
            team=tuple(_load_pokemon(pokemon) for pokemon in trainer["team"]),
        )
        for trainer in data["trainers"]
    )
    return PokemonLeague(
        generation=data["generation"],
        region=data["region"],
        game=data["game"],
        trainers=trainers,
        note=data["note"],
    )


POKEMON_LEAGUES = {generation: _load_league(generation) for generation in range(1, 10)}
LEAGUE_TEAM_CACHE = {}
LEAGUE_TEAM_CACHE_LOCK = Lock()


def get_pokemon_league(generation: int) -> PokemonLeague:
    """Return the representative League configuration for a generation."""
    try:
        return POKEMON_LEAGUES[generation]
    except KeyError:
        raise ValueError(f"generation must be 1-9, got {generation}") from None


class LeagueTeam(Teambuilder):
    """Build a deterministic legal Showdown team for a League trainer."""

    def __init__(
        self,
        league: PokemonLeague,
        trainer: LeagueTrainer,
        showdown_path: Path | None = None,
        battle_format: str | None = None,
    ):
        super().__init__()
        self.league = league
        self.trainer = trainer
        self.battle_format = battle_format or league.battle_format
        self.showdown_path = (
            showdown_path or Path(__file__).resolve().parents[3] / "pokemon-showdown"
        )
        self._packed_team = None

    def pack(self) -> str:
        """The trainer's team in Showdown's packed format, not validated"""
        return self.join_team(
            [
                TeambuilderPokemon(
                    species=pokemon.species,
                    item=pokemon.item,
                    ability=pokemon.ability,
                    moves=list(pokemon.moves),
                    nature=pokemon.nature,
                    evs=list(pokemon.evs),
                    ivs=list(pokemon.ivs),
                    gender=pokemon.gender,
                    level=pokemon.level,
                    gmax=pokemon.gmax,
                    tera_type=pokemon.tera_type,
                )
                for pokemon in self.trainer.team
            ]
        )

    def yield_team(self) -> str:
        cache_key = (self.league.generation, self.trainer.name, self.battle_format)
        if cache_key in LEAGUE_TEAM_CACHE:
            return LEAGUE_TEAM_CACHE[cache_key]
        with LEAGUE_TEAM_CACHE_LOCK:
            if cache_key in LEAGUE_TEAM_CACHE:
                return LEAGUE_TEAM_CACHE[cache_key]
            self._packed_team = self.pack()
            validate_team(self.battle_format, self._packed_team, self.showdown_path)
            LEAGUE_TEAM_CACHE[cache_key] = self._packed_team
        return self._packed_team


class PokemonLeagueBattleEnv(BaselineOpponentEnv):
    """Battle one configured Pokemon League trainer."""

    BATTLE_FORMAT = "gen9customgame"
    OPPONENT_TEAM_FORMAT = "gen9randombattle"
    OPPONENT_CLASS = SimpleHeuristicsPlayer

    def __init__(
        self,
        team,
        generation: int,
        opponent: str,
        showdown_path: Path | None = None,
        battle_format: str | None = None,
        **env_kwargs,
    ):
        self.league = get_pokemon_league(generation)
        self.league_trainer = self.league.get_trainer(opponent)
        battle_format = battle_format or self.league.battle_format
        opponent_team = LeagueTeam(
            self.league,
            self.league_trainer,
            showdown_path,
            battle_format,
        )
        super().__init__(
            team=team,
            battle_format=battle_format,
            showdown_path=showdown_path,
            opponent_team=opponent_team,
            **env_kwargs,
        )


def _resolve_team(team: str | Teambuilder) -> str:
    return team.yield_team() if isinstance(team, Teambuilder) else team


class CarriedTeam(ConstantTeambuilder):
    """A packed team sent exactly as given: poke-env's own packing drops the field that holds the carried state."""

    def __init__(self, packed_team: str):
        super().__init__(packed_team)
        self.packed_team = packed_team


def _team_order(battle, team: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Each Pokemon's identifier in ``battle.team`` and its moves, in the order of the packed ``team``.

    Read it from a battle's first request, before switches reorder the team. ``battle.team`` itself is in the order in
    which poke-env first heard of each Pokemon, which a carried status changes. The request's moves are of no use: those
    of a lead with Imposter are already the foe's.
    """
    pokemon = battle.last_request["side"]["pokemon"]
    return tuple((mon["ident"], tuple(packed.split("|")[4].split(","))) for mon, packed in zip(pokemon, team.split("]"), strict=True))


def _snapshot_team(battle, team_order) -> tuple[LeaguePokemonState, ...]:
    states = []
    for identifier, moves in team_order:
        pokemon = battle.team[identifier]
        own_moves = pokemon._moves._base_moves  # `base_moves` holds the copied moves of a transformed Pokemon
        status = None
        if not pokemon.fainted and pokemon.status is not None:
            status = pokemon.status.name.lower()
        item = pokemon.item
        if item in {None, "unknown_item"}:
            item = None
        states.append(
            LeaguePokemonState(
                hp=pokemon.current_hp,
                status=status,
                # poke-env never heard of the moves of a Pokemon that had those of another all along, and never used them
                move_pp=tuple(own_moves.get(Move.retrieve_id(move), Move(Move.retrieve_id(move), battle.gen)).current_pp for move in moves),
                item=item,
            )
        )
    return tuple(states)


def _apply_team_state(team: str, states: tuple[LeaguePokemonState, ...]) -> str:
    packed_pokemon = team.split("]")
    if len(packed_pokemon) != len(states):
        raise ValueError(
            f"Persistent team contains {len(packed_pokemon)} Pokemon but state contains "
            f"{len(states)}."
        )

    restored_team = []
    for packed, state in zip(packed_pokemon, states, strict=True):
        fields = packed.split("|")
        if len(fields) != 12:
            raise ValueError("Cannot apply persistent state to an invalid packed team.")
        try:
            status_code = STATUS_CODES[state.status]
        except KeyError:
            raise ValueError(f"Cannot persist unsupported status {state.status!r}.") from None
        if not 0 <= state.hp < 36**3:
            raise ValueError(f"Cannot persist HP outside 0-{36**3 - 1}: {state.hp}")
        if any(not 0 <= pp < 36**2 for pp in state.move_pp):
            raise ValueError(f"Cannot persist move PP outside 0-{36**2 - 1}.")

        encoded_state = "".join(
            [
                LEAGUE_STATE_PREFIX,
                np.base_repr(state.hp, base=36).lower().zfill(3),
                status_code,
                *(np.base_repr(pp, base=36).lower().zfill(2) for pp in state.move_pp),
            ]
        )
        fields[2] = state.item or ""
        misc = fields[11].split(",")
        misc.extend([""] * (6 - len(misc)))
        misc[2] = encoded_state
        fields[11] = ",".join(misc[:6])
        restored_team.append((state.hp == 0, "|".join(fields)))
    restored_team.sort(key=lambda pokemon: pokemon[0])
    return "]".join(packed for _, packed in restored_team)


class PokemonLeagueEnv(Env):
    """Face every trainer in a fixed or randomly sampled League as one episode."""

    metadata = {"render_modes": ["html"]}
    RANDOM_BATTLE_FORMAT = "gen9pokemonleague"

    def __init__(
        self,
        team,
        generation: int | None = None,
        difficulty: int = 0,
        random_league: bool = False,
        showdown_path: Path | None = None,
        **env_kwargs,
    ):
        if team is None:
            raise ValueError("team must contain the co-design agent's designed team")
        if random_league and generation is not None:
            raise ValueError("generation must be omitted when random_league is enabled")
        if not random_league and generation is None:
            raise ValueError("generation is required when random_league is disabled")
        try:
            self.difficulty = LeagueDifficulty(difficulty)
        except ValueError:
            raise ValueError(f"difficulty must be 0 or 1, got {difficulty}") from None

        self.team = team
        self.random_league = random_league
        initial_generation = 9 if random_league else generation
        self.league = get_pokemon_league(initial_generation)
        self.battle_format = (
            self.RANDOM_BATTLE_FORMAT if random_league else self.league.battle_format
        )
        self.current_trainer_index = 0
        self._base_team = None
        self._current_team = None
        self._episode_active = False
        self._battle_env = PokemonLeagueBattleEnv(
            team=team,
            generation=initial_generation,
            opponent=self.league.trainers[0].name,
            showdown_path=showdown_path,
            battle_format=self.battle_format,
            **env_kwargs,
        )
        self.action_space = self._battle_env.action_space
        self.observation_space = spaces.Dict(
            {
                **self._battle_env.observation_space.spaces,
                "league": spaces.MultiDiscrete(
                    [len(self.league.trainers), len(self.league.trainers) + 1, 2]
                ),
                "league_generation": spaces.Discrete(10),
            }
        )

    @property
    def current_trainer(self) -> LeagueTrainer:
        return self.league.trainers[self.current_trainer_index]

    def _league_observation(self, observation):
        return {
            **observation,
            "league": np.asarray(
                [
                    self.current_trainer_index,
                    len(self.league.trainers) - self.current_trainer_index,
                    int(self.difficulty),
                ],
                dtype=np.int64,
            ),
            "league_generation": np.int64(self.league.generation),
        }

    def _league_info(self, info, **updates):
        return {
            **info,
            "generation": self.league.generation,
            "random_league": self.random_league,
            "difficulty": int(self.difficulty),
            "trainer_index": self.current_trainer_index,
            "trainer": self.current_trainer.name,
            "trainers_defeated": self.current_trainer_index,
            **updates,
        }

    def _prepare_battle(self, team: str):
        battle = self._battle_env.env
        carried = self.difficulty is LeagueDifficulty.HARD and self.current_trainer_index > 0
        battle.agent1.update_team(CarriedTeam(team) if carried else team)
        battle.agent2.update_team(
            LeagueTeam(
                self.league,
                self.current_trainer,
                self._battle_env.format_config.showdown_path,
                self.battle_format,
            )
        )

    def _note_team_order(self) -> None:
        """Note the order for the next battle. One that ended before its first request has none, and no next battle."""
        if self.difficulty is LeagueDifficulty.HARD:
            battle = self._battle_env.env.battle1
            self._sheet_order = None if battle.finished else _team_order(battle, self._current_team)

    def _with_carried_pp(self, observation, states):
        """Tell poke-env the PP that the team starts with, which Showdown never sends, and encode the battle again."""
        battle = self._battle_env.env.battle1
        for (identifier, moves), state in zip(self._sheet_order, sorted(states, key=lambda state: state.hp == 0), strict=True):
            own_moves = battle.team[identifier]._moves._base_moves  # without those of a lead with Imposter, see `_team_order`
            for move, pp in zip(moves, state.move_pp, strict=True):
                move_id = Move.retrieve_id(move)
                own_moves.setdefault(move_id, Move(move_id, battle.gen, raw_id=move))._current_pp = pp
        return {**observation, **self._battle_env.observation_encoder.encode(battle)}

    def set_learner_team(self, team: str) -> None:
        """Use a new learner embodiment from the next League episode onward."""
        self.team = team
        self._base_team = None
        self._current_team = None
        self._battle_env.set_learner_team(team)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.random_league:
            generation = int(self.np_random.integers(1, 10))
            self.league = get_pokemon_league(generation)
        self.current_trainer_index = 0
        self._base_team = _resolve_team(self.team)
        self._current_team = self._base_team
        self._prepare_battle(self._current_team)
        observation, info = self._battle_env.reset(seed=seed, options=options)
        self._note_team_order()
        self._episode_active = True
        return self._league_observation(observation), self._league_info(info)

    def step(self, action):
        if not self._episode_active:
            raise RuntimeError("reset() must be called before step().")

        observation, reward, terminated, truncated, info = self._battle_env.step(action)
        if truncated:
            self._episode_active = False
            return (
                self._league_observation(observation),
                reward,
                False,
                True,
                self._league_info(info, league_complete=False),
            )
        if not terminated:
            return (
                self._league_observation(observation),
                reward,
                False,
                False,
                self._league_info(info),
            )

        battle = self._battle_env.env.battle1
        won = bool(battle and battle.won)
        if not won or self.current_trainer_index == len(self.league.trainers) - 1:
            self._episode_active = False
            return (
                self._league_observation(observation),
                reward,
                True,
                False,
                self._league_info(
                    info,
                    battle_won=won,
                    league_complete=won,
                    trainers_defeated=self.current_trainer_index + int(won),
                ),
            )

        if self.difficulty is LeagueDifficulty.HARD:
            states = _snapshot_team(battle, self._sheet_order)
            next_team = _apply_team_state(self._current_team, states)
        else:
            next_team = self._base_team
        self._current_team = next_team

        defeated_trainer = self.current_trainer.name
        self.current_trainer_index += 1
        self._prepare_battle(next_team)
        observation, next_info = self._battle_env.reset()
        self._note_team_order()
        if self.difficulty is LeagueDifficulty.HARD and self._sheet_order is not None:
            observation = self._with_carried_pp(observation, states)
        return (
            self._league_observation(observation),
            reward,
            False,
            False,
            self._league_info(
                {**info, **next_info},
                battle_won=True,
                defeated_trainer=defeated_trainer,
                league_complete=False,
            ),
        )

    def render(self):
        return self._battle_env.render()

    def close(self):
        self._episode_active = False
        self._battle_env.close()
