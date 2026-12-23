"""The package's environments on the Warp engine: every battle in one process on the GPU, without Showdown servers."""

import numpy as np
import warp as wp
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from ..configs import FormatConfig, ObservationConfig, TeamSearchConfig
from ..envs.pokemon_league_env import LeagueDifficulty, LeagueTeam, get_pokemon_league
from ..observations import HumanVisibleBattleEncoder
from .designs import TeamDesigns, bundled_format, design_space
from .engine import ACTIONS, Engine
from .play import Match
from .replays import Recorder
from .sheets import read_sheet
from .tables import Tables

# What each opponent's environment plays by default: ``PokEnv.default_battle_format``
FORMATS = {"random": "gen4customgame", "max_base_power": "gen6customgame", "simple_heuristics": "gen9customgame"}
SUPPORTED = (4,)


class WarpVecEnv(VectorEnv):
    """The Warp counterpart of ``ShardedVecEnv`` over ``PokEnv``s: the same spaces, observations, rewards, infos and SAME_STEP autoreset.

    ``reset`` takes the designs in ``options``, one dictionary with an ``embodiment`` per environment. A seed fixes whole battles."""

    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP, "render_modes": ["html"]}

    def __init__(self, num_envs: int, opponent: str = "random", format_config: FormatConfig | None = None,
                 embodiment_config: TeamSearchConfig | None = None, observation_config: ObservationConfig | None = None, is_eval_env: bool = False,
                 render_mode: str | None = None, generation: int | None = None, random_league: bool = False, difficulty: int = 0, device=None,
                 showdown_path=None):
        if render_mode not in (None, "html"):
            raise ValueError(f"unsupported render_mode {render_mode!r}; choose None or 'html'")
        if opponent not in (*FORMATS, "league"):
            raise ValueError(f"opponent must be one of {sorted((*FORMATS, 'league'))}, got {opponent!r}")
        if opponent == "league" and random_league == (generation is not None):
            raise ValueError("the league opponent requires either generation or random_league=True")
        plays = format_config.format_id if format_config else FORMATS.get(opponent) or f"gen{generation or 9}pokemonleague"
        if random_league or plays not in [f"gen{gen}{kind}" for gen in SUPPORTED for kind in ("customgame", "pokemonleague")]:
            raise NotImplementedError(f"the Warp engine does not play {'random Leagues' if random_league else plays} yet; use backend='showdown'")
        if format_config is None:
            from ..gym_utils import default_showdown_path
            format_config = bundled_format(plays, showdown_path or default_showdown_path())
        self.format_config = format_config
        if embodiment_config is None:
            embodiment_config = TeamSearchConfig(format=format_config)
        elif embodiment_config.format.format_id != format_config.format_id:
            raise ValueError(f"embodiment_config designs teams for {embodiment_config.format.format_id!r} but the environment battles in "
                             f"{format_config.format_id!r}")
        self.num_envs, self.opponent, self.is_eval_env, self.render_mode = num_envs, opponent, is_eval_env, render_mode
        self.embodiment_config, gen = embodiment_config, format_config.generation
        self.embodiment_space = design_space(embodiment_config)
        self.base_embodiment = self.embodiment_space.sample() if self.embodiment_space.pokemon_keys else {}

        encoder = HumanVisibleBattleEncoder.from_showdown(format_config, observation_config=observation_config or ObservationConfig())
        self.league, self.difficulty = get_pokemon_league(gen) if opponent == "league" else None, LeagueDifficulty(difficulty)
        inner = dict(encoder.observation_space.spaces, action_mask=spaces.MultiBinary(ACTIONS))
        trainers = None
        if self.league:
            last = len(self.league.trainers)
            inner |= dict(league=spaces.MultiDiscrete([last, last + 1, 2]), league_generation=spaces.Discrete(10))
            trainers = [read_sheet(LeagueTeam(self.league, trainer).pack(), Tables(gen)) for trainer in self.league.trainers]
            self.names = np.array([trainer.name for trainer in self.league.trainers], dtype=object)
        self.single_observation_space, self.single_action_space = spaces.Dict(inner), spaces.Discrete(ACTIONS)
        self.observation_space, self.action_space = (batch_space(space, num_envs) for space in (self.single_observation_space,
                                                                                                self.single_action_space))
        self.engine = Engine(None, np.zeros((num_envs, 4)), gen, device)
        self.designs = TeamDesigns(self.engine, embodiment_config, np.zeros((num_envs, 4)))
        policy = "simple_heuristics" if opponent == "league" else opponent
        self.match = Match(self.engine, encoder, policy, self._entropy(), trainers, bool(difficulty), self.designs)
        self.recorder = Recorder(self.match, format_config.format_name) if render_mode == "html" else None
        self.embodiments, self.started = [None] * num_envs, False
        self.rejected = np.zeros(num_envs, dtype=bool)

    def _entropy(self) -> np.ndarray:
        return np.random.default_rng().integers(0, 2 ** 63, self.num_envs)

    # Designs

    def reason(self, embodiment) -> tuple[dict | None, str | None]:
        """The design as a dictionary, or why it cannot be played"""
        try:
            values = embodiment if isinstance(embodiment, dict) else self.embodiment_space.from_index(embodiment)
            if self.embodiment_space.contains(values):
                return values, None
            return None, "embodiment is not a member of embodiment_space"
        except (TypeError, ValueError) as error:
            return None, str(error)

    def _read(self, embodiments) -> list[tuple[dict | None, str | None]]:
        known = {}
        return [known[id(x)] if id(x) in known else known.setdefault(id(x), self.reason(x)) for x in embodiments]

    def validate_embodiments(self, embodiments) -> list[str | None]:
        """Why each design cannot be battled with, or None. Showdown's validator accepts every member of the design space."""
        return [problem for _, problem in self._read(embodiments)]

    def set_embodiments(self, embodiments) -> None:
        """Install one design per environment for its next episode, raising if one cannot be played"""
        read = self._read(embodiments)
        for _, problem in read:
            if problem:
                raise ValueError(problem)
        self._install({lane: design for lane, (design, _) in enumerate(read)})

    def _install(self, designs: dict[int, dict]):
        for lane, design in designs.items():
            self.embodiments[lane] = design
        if self.embodiment_space.pokemon_keys and designs:
            self.designs.give(designs)

    # Gymnasium

    def reset(self, *, seed=None, options=None):
        n = self.num_envs
        seeds = [seed] * n if seed is None else [seed + k for k in range(n)] if isinstance(seed, (int, np.integer)) else list(seed)
        options = [options] * n if options is None or isinstance(options, dict) else list(options)
        if len(seeds) != n or len(options) != n:
            raise ValueError(f"Expected one seed and one option dictionary per environment, got {len(seeds)} and {len(options)}")
        asked = [(option or {}).get("embodiment") for option in options]
        read = self._read([self.base_embodiment if design is None and self.embodiments[lane] is None else design
                           for lane, design in enumerate(asked)]) if any(x is not None for x in asked) or None in self.embodiments else None
        problems = [None] * n
        if read:
            kept = [design is None and self.embodiments[lane] is not None for lane, design in enumerate(asked)]
            problems = [None if kept[lane] else problem for lane, (_, problem) in enumerate(read)]
            self._install({lane: design for lane, (design, problem) in enumerate(read) if not kept[lane] and problem is None})
        self.rejected = np.array([problem is not None for problem in problems])
        if any(x is not None for x in seeds):
            fresh = self._entropy()
            seeds = np.array([fresh[k] if x is None else int(x) for k, x in enumerate(seeds)], dtype=object)
            self.match.reset(seeds)
        else:
            self.match.reset()
        if self.recorder:
            self.recorder.forget()
        self.started = True
        observation, infos = self._observe(), self._league_info()
        infos |= self._some("embodiment_rejected", self.rejected)
        if self.rejected.any():
            for value in observation.values():
                value[self.rejected] = 0
            observation["action_mask"][self.rejected, 0] = 1
            infos |= self._some("embodiment_rejection_reason", np.array(problems, dtype=object), self.rejected)
        return observation, infos

    def step(self, actions):
        if not self.started:
            raise RuntimeError("reset() must be called before step()")
        if self.rejected.any():
            raise RuntimeError(f"environments {np.flatnonzero(self.rejected).tolist()} were given an embodiment that was rejected; reset them")
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs,) or not np.issubdtype(actions.dtype, np.integer) or (actions < 0).any() or (actions >= ACTIONS).any():
            raise ValueError(f"actions must be {self.num_envs} integers from 0 to {ACTIONS - 1}")
        match = self.match
        match.play(wp.array(actions, dtype=int, device=self.engine.device))
        terminated, truncated = match.terminated.numpy(), match.truncated.numpy()
        over, before = terminated | truncated, match.trainer.numpy() if self.league else None
        won = self.engine.battles.winner.numpy() == 0 if self.league and over.any() else None
        if self.recorder:
            self.recorder.step(over)
        if not over.any():
            return self._observe(), match.reward.numpy(), terminated, truncated, self._league_info()
        ended = np.flatnonzero(over)
        last = self._observe(ended)
        match.restart()
        done = match.done.numpy()
        infos = self._ended_info(over, done, terminated, won, before)
        if done.any():
            final = np.full(self.num_envs, None, dtype=object)
            for k, lane in enumerate(ended):
                if done[lane]:
                    final[lane] = {name: value[k] for name, value in last.items()}
            infos |= self._some("final_obs", final, done) | self._some("final_info", self._masked(infos, done), done)
        return self._observe(), match.reward.numpy(), terminated & done, truncated, infos

    def _observe(self, lanes: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """The observations of all lanes, or of some"""
        out, trainer = self.match.agent.encode(), self.match.trainer
        if lanes is not None:
            rows = wp.array(lanes, dtype=int, device=self.engine.device)
            out, trainer = {name: value[rows] for name, value in out.items()}, trainer[rows]
        host = np.copy if self.engine.device.is_cpu else np.asarray  # an array on the GPU is copied by ``numpy`` already
        out = {name: host(value.numpy()) for name, value in out.items()}
        if self.league:
            trainer, count = trainer.numpy(), len(self.names)
            out["league"] = np.stack([trainer, count - trainer, np.full_like(trainer, int(self.difficulty))], -1).astype(np.int64)
            out["league_generation"] = np.full(len(trainer), self.league.generation, np.int64)
        return out

    @staticmethod
    def _some(name: str, values, where=None) -> dict:
        """An entry of Gymnasium's vector infos, with its mask"""
        return {name: values, f"_{name}": np.ones(len(values), dtype=bool) if where is None else where.copy()}

    @staticmethod
    def _masked(infos: dict, where: np.ndarray) -> dict:
        """The infos of some lanes, the others as Gymnasium leaves them: 0 or None"""
        names = [name for name in infos if not name.startswith("_") and (infos[f"_{name}"] & where).any()]
        out = {}
        for name in names:
            mask = infos[f"_{name}"] & where
            value = np.zeros_like(infos[name]) if infos[name].dtype != object else np.full(len(where), None, dtype=object)
            value[mask] = infos[name][mask]
            out |= {name: value, f"_{name}": mask}
        return out

    def _league_info(self, trainer=None) -> dict:
        if not self.league:
            return {}
        trainer, full = (self.match.trainer.numpy() if trainer is None else trainer).astype(np.int64), lambda x: np.full(self.num_envs, x)
        entries = dict(generation=full(self.league.generation), random_league=full(False), difficulty=full(int(self.difficulty)),
                       trainer_index=trainer, trainer=self.names[trainer], trainers_defeated=trainer.copy())
        return {key: value for name, values in entries.items() for key, value in self._some(name, values).items()}

    def _ended_info(self, over, done, terminated, won, before) -> dict:
        if not self.league:
            return {}
        infos = self._league_info(np.where(done, before, self.match.trainer.numpy()))
        won, complete = won & terminated, won & terminated & done
        infos["trainers_defeated"][complete] += 1
        infos |= self._some("battle_won", won, terminated) | self._some("league_complete", complete, over)
        ahead = over & ~done
        if ahead.any():
            infos |= self._some("defeated_trainer", np.where(ahead, self.names[before], None), ahead)
        return infos

    def render(self, env_idx: int | None = None):
        """The replay of each environment's last finished battle as HTML, None before the first. It plays those battles again, so ask when you need
        them: ``info`` has no ``replay_html``."""
        if self.recorder is None:
            return None
        return tuple(self.recorder.html(range(self.num_envs))) if env_idx is None else self.recorder.html([env_idx])[0]

    # What the package's wrappers and codesign_gym ask of a ``ShardedVecEnv``

    def get_attr(self, name: str, indices=None) -> list:
        lanes = range(self.num_envs) if indices is None else [indices] if isinstance(indices, int) else indices
        return [self.embodiments[lane] if name == "embodiment" else getattr(self, name) for lane in lanes]

    def env_method(self, name: str, *arguments, indices=None, **keywords) -> list:
        lanes = range(self.num_envs) if indices is None else [indices] if isinstance(indices, int) else indices
        if name != "validate_embodiments":
            raise NotImplementedError(f"the Warp backend has no {name!r} per environment")
        return [self.validate_embodiments(*arguments, **keywords)] * len(lanes)

    def close_extras(self, **kwargs) -> None:
        pass
