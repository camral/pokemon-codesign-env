"""The package's environments on the Warp engine: every battle in one process on the GPU, without Showdown servers."""

import functools
import time
import warnings

import numpy as np
import torch
import warp as wp
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from ..configs import FormatConfig, ObservationConfig, TeamSearchConfig
from ..envs.pokemon_league_env import LeagueDifficulty, LeagueTeam, get_pokemon_league
from ..observations import HumanVisibleBattleEncoder
from .designs import TeamDesigns, bundled_format, design_space
from .engine import Engine, action_count
from .play import Match
from .replays import Recorder
from .sheets import read_sheet
from .tables import Tables

# What each opponent's environment plays by default: ``PokEnv.default_battle_format``
FORMATS = {"random": "gen4customgame", "max_base_power": "gen6customgame", "simple_heuristics": "gen9customgame"}
# What ``problem`` says a battle had more of than the engine's arrays hold
LIMITS = {1: "handlers of one event", 2: "secondary effects of a move", 3: "moves that call moves", 4: "actions waiting in a turn",
          5: "effects at the end of a turn", 6: "messages between two choices"}
SUPPORTED = (1, 2, 3, 4, 5, 6, 7, 8, 9)


def on_torch_stream(method):
    """Run a method's Warp kernels on Torch's current CUDA stream, so that neither library reads what the other has not finished"""
    @functools.wraps(method)
    def run(self, *args, **kwargs):
        if not self.device.type == "cuda":
            return method(self, *args, **kwargs)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.device))):
            return method(self, *args, **kwargs)
    return run


class WarpVecEnv(VectorEnv):
    """The Warp counterpart of ``ShardedVecEnv`` over ``PokEnv``s: the same spaces, observations, rewards, infos and SAME_STEP autoreset.

    Everything but names is a Torch tensor on ``device``, CUDA by default when there is a GPU. ``info["final_obs"]`` is one dictionary of tensors
    for all lanes, zero where ``info["_final_obs"]`` is False. ``reset`` takes the designs in ``options``, one dictionary with an ``embodiment``
    per environment. A seed fixes whole battles."""

    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP, "render_modes": ["html"]}

    def __init__(self, num_envs: int, opponent: str = "random", format_config: FormatConfig | None = None,
                 embodiment_config: TeamSearchConfig | None = None, observation_config: ObservationConfig | None = None, is_eval_env: bool = False,
                 render_mode: str | None = None, generation: int | None = None, random_league: bool = False, difficulty: int = 0, device=None,
                 showdown_path=None, monitor: bool = True):
        if render_mode not in (None, "html"):
            raise ValueError(f"unsupported render_mode {render_mode!r}; choose None or 'html'")
        if opponent not in (*FORMATS, "league"):
            raise ValueError(f"opponent must be one of {sorted((*FORMATS, 'league'))}, got {opponent!r}")
        if opponent == "league" and random_league == (generation is not None):
            raise ValueError("the league opponent requires either generation or random_league=True")
        plays = format_config.format_id if format_config else FORMATS.get(opponent) or f"gen{generation or 9}pokemonleague"
        if plays not in [f"gen{gen}{kind}" for gen in SUPPORTED for kind in ("customgame", "pokemonleague")]:
            raise NotImplementedError(f"the Warp engine does not play {plays} yet; use backend='showdown'")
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
        # A random League is drawn for each episode from those of all generations, played by the rules of Gen 9
        self.leagues = [get_pokemon_league(g) for g in (range(1, 10) if random_league else [gen])] if opponent == "league" else []
        self.random_league, self.difficulty = random_league, LeagueDifficulty(difficulty)
        self.actions = action_count(gen)
        inner = dict(encoder.observation_space.spaces, action_mask=spaces.MultiBinary(self.actions))
        teams = None
        if self.leagues:
            last = len(self.leagues[-1].trainers)
            inner |= dict(league=spaces.MultiDiscrete([last, last + 1, 2]), league_generation=spaces.Discrete(10))
            teams = [[read_sheet(LeagueTeam(league, trainer).pack(), Tables(gen)) for trainer in league.trainers] for league in self.leagues]
            self.names = np.array([trainer.name for league in self.leagues for trainer in league.trainers], dtype=object)
        self.single_observation_space, self.single_action_space = spaces.Dict(inner), spaces.Discrete(self.actions)
        self.observation_space, self.action_space = (batch_space(space, num_envs) for space in (self.single_observation_space,
                                                                                                self.single_action_space))
        preview = gen > 4 and format_config.format_id.endswith("customgame")
        self.engine = Engine(None, np.zeros((num_envs, 4)), gen, str(device) if device is not None else None, preview)
        self.device = torch.device(wp.device_to_torch(self.engine.device))
        # Of each trainer, counted through all Leagues: the place in the League, the League's size and its generation
        self.places = torch.tensor([(k, len(league.trainers), league.generation) for league in self.leagues for k in range(len(league.trainers))],
                                   device=self.device).view(-1, 3)
        self.monitor, zeros = monitor, functools.partial(torch.zeros, num_envs, device=self.device)
        self.returns, self.lengths, self.began = zeros(dtype=torch.float64), zeros(dtype=torch.int64), zeros(dtype=torch.float64)
        self.designs = TeamDesigns(self.engine, embodiment_config, np.zeros((num_envs, 4)))
        policy = "simple_heuristics" if opponent == "league" else opponent
        self.match = Match(self.engine, encoder, policy, self._entropy(), teams, bool(difficulty), self.designs)
        self.recorder = Recorder(self.match, format_config.format_name) if render_mode == "html" else None
        self.embodiments, self.started, self.past_limit = [None] * num_envs, False, zeros(dtype=torch.bool)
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

    @on_torch_stream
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
        self.past_limit.zero_()
        self.returns.zero_()
        self.lengths.zero_()
        self.began.fill_(time.perf_counter())
        observation, infos, rejected = self._observe(), self._league_info(), torch.tensor(self.rejected, device=self.device)
        infos |= self._some("embodiment_rejected", rejected)
        if self.rejected.any():
            for value in observation.values():
                value[rejected] = 0
            observation["action_mask"][rejected, 0] = 1
            infos |= self._some("embodiment_rejection_reason", np.array(problems, dtype=object), self.rejected)
        return observation, infos

    @on_torch_stream
    def step(self, actions):
        if not self.started:
            raise RuntimeError("reset() must be called before step()")
        if self.rejected.any():
            raise RuntimeError(f"environments {np.flatnonzero(self.rejected).tolist()} were given an embodiment that was rejected; reset them")
        actions = torch.as_tensor(actions, device=self.device)
        if actions.shape != (self.num_envs,) or actions.is_floating_point() or actions.dtype == torch.bool \
                or ((actions < 0) | (actions >= self.actions)).any():
            raise ValueError(f"actions must be {self.num_envs} integers from 0 to {self.actions - 1}")
        match = self.match
        before = self._read_out(match.trainer)
        match.play(wp.from_torch(actions.to(torch.int32).contiguous()))
        reward, terminated, truncated = (self._read_out(x) for x in (match.reward, match.terminated, match.truncated))
        over = terminated | truncated
        self._warn_of_limits()
        self.returns += reward
        self.lengths += 1
        if self.recorder:
            self.recorder.step(over.cpu().numpy())
        if not over.any():
            return self._observe(), reward, terminated, truncated, self._league_info()
        won, last = self._read_out(self.engine.battles.winner) == 0, self._observe()
        match.restart()
        self.past_limit[over] = False
        done = self._read_out(match.done)
        infos = self._ended_info(over, done, terminated, won, before)
        if done.any():
            final = {name: torch.where(done.view(-1, *[1] * (value.ndim - 1)), value, 0) for name, value in last.items()}
            infos |= self._some("final_info", self._masked(infos, done), done) | self._some("final_obs", final, done)
            if self.monitor:
                infos |= self._episode(done)
        return self._observe(), reward, terminated & done, truncated, infos

    def _warn_of_limits(self):
        """Warn once per battle that needed more than the engine's arrays hold, which drops the rest"""
        match = self.match
        codes = torch.stack([self._read_out(x.problem) for x in (self.engine.battles, match.agent.view, match.opponent.view)])
        past = (codes != 0).any(0)
        new = past & ~self.past_limit
        self.past_limit |= past
        if new.any():
            rules, *known = codes[:, new].cpu().numpy()
            names = [LIMITS[code] for code in np.unique(rules) if code] + ["the moves known of a Pokemon"] * bool(np.any(known))
            lanes = torch.nonzero(new).flatten().tolist()
            warnings.warn(f"{len(lanes)} battle(s) went past a fixed limit of the Warp engine ({', '.join(names)}) and may differ from Showdown "
                          f"until they end: environments {lanes[:10]}{'...' if len(lanes) > 10 else ''}", RuntimeWarning, stacklevel=4)

    @staticmethod
    def _read_out(array: wp.array) -> torch.Tensor:
        """A copy of an engine array, which the next step overwrites"""
        return wp.to_torch(array).clone()

    def _observe(self) -> dict[str, torch.Tensor]:
        out = {name: self._read_out(value) for name, value in self.match.agent.encode().items()}
        if self.leagues:
            place, size, out["league_generation"] = self.places[wp.to_torch(self.match.trainer).long()].unbind(-1)
            out["league"] = torch.stack([place, size - place, torch.full_like(place, int(self.difficulty))], -1)
        return out

    def _episode(self, done: torch.Tensor) -> dict:
        """What ``RecordEpisodeStatistics`` tells of the episodes that ended"""
        now = time.perf_counter()
        stats = {name: torch.where(done, value, 0) for name, value in dict(r=self.returns, l=self.lengths, t=now - self.began).items()}
        self.returns[done], self.lengths[done], self.began[done] = 0.0, 0, now
        return self._some("episode", stats, done)

    def _some(self, name: str, values, where=None) -> dict:
        """An entry of Gymnasium's vector infos, with its mask"""
        return {name: values, f"_{name}": torch.ones(self.num_envs, dtype=torch.bool, device=self.device) if where is None else where}

    def _masked(self, infos: dict, where: torch.Tensor) -> dict:
        """The infos of some lanes, the others as Gymnasium leaves them: 0 or None"""
        out = {}
        for name in [name for name in infos if not name.startswith("_")]:
            mask, value = infos[f"_{name}"] & where, infos[name]
            if mask.any():
                named = isinstance(value, np.ndarray)
                out |= self._some(name, np.where(mask.cpu().numpy(), value, None) if named else torch.where(mask, value, 0), mask)
        return out

    def _league_info(self, trainer: torch.Tensor | None = None) -> dict:
        if not self.leagues:
            return {}
        trainer = (self._read_out(self.match.trainer) if trainer is None else trainer).long()
        full, (place, _, generation) = functools.partial(torch.full_like, trainer), self.places[trainer].unbind(-1)
        entries = dict(generation=generation, random_league=full(self.random_league, dtype=torch.bool), difficulty=full(int(self.difficulty)),
                       trainer_index=place, trainer=self.names[trainer.cpu().numpy()], trainers_defeated=place.clone())
        return {key: value for name, values in entries.items() for key, value in self._some(name, values).items()}

    def _ended_info(self, over, done, terminated, won, before) -> dict:
        if not self.leagues:
            return {}
        infos = self._league_info(torch.where(done, before, self._read_out(self.match.trainer)))
        won = won & terminated
        infos["trainers_defeated"] += won & done
        infos |= self._some("battle_won", won, terminated) | self._some("league_complete", won & done, over)
        ahead = over & ~done
        if ahead.any():
            infos |= self._some("defeated_trainer", np.where(ahead.cpu().numpy(), self.names[before.cpu().numpy()], None), ahead)
        return infos

    @on_torch_stream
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
