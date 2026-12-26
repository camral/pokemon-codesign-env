"""One environment on the Warp engine, for ``make``"""

import warnings

import gymnasium
import numpy as np
import torch

from .vector_env import WarpVecEnv


class WarpEnv(gymnasium.Env):
    """The Warp counterpart of ``PokEnv``: a ``WarpVecEnv`` of one battle, without the batch axis and without autoreset.

    Observations are Torch tensors on ``device``, as those of ``WarpVecEnv``; rewards, flags and infos are plain Python values."""

    metadata = {"render_modes": ["html"]}
    SUPPORTS_TRANSITION_EMBODIMENT = False

    def __init__(self, opponent: str = "random", **options):
        self.env = WarpVecEnv(1, opponent, monitor=False, **options)
        self.observation_space, self.action_space = self.env.single_observation_space, self.env.single_action_space
        self.embodiment_space, self.base_embodiment = self.env.embodiment_space, self.env.base_embodiment
        self.opponent, self.is_eval_env, self.render_mode = opponent, self.env.is_eval_env, self.env.render_mode
        self.format_config, self.embodiment_config = self.env.format_config, self.env.embodiment_config
        self._started = False

    @property
    def embodiment(self) -> dict | None:
        """The design of the current battle, None before the first"""
        return self.env.embodiments[0]

    def set_embodiment(self, embodiment) -> None:
        """Install a design for the next episode, raising if it cannot be played"""
        self.env.set_embodiments([embodiment])

    def validate_embodiment(self, embodiment=None) -> bool:
        return self.validate_embodiments([self.base_embodiment if embodiment is None else embodiment])[0] is None

    def validate_embodiments(self, embodiments) -> list[str | None]:
        """Why each design cannot be battled with, or None"""
        return self.env.validate_embodiments(embodiments)

    def reset(self, *, seed=None, options=None, embodiment=None):
        """Start an episode. Returns the observation, the info and ``embodiment_rejected``, an array of one flag. No design keeps the last one."""
        super().reset(seed=seed)
        if seed is not None:
            self.embodiment_space.seed(seed)
        options = dict(options or {})
        if embodiment is not None:
            options["embodiment"] = embodiment
        observation, infos = self.env.reset(seed=seed, options=options)
        self._started = True
        return self._only(observation), self._info(infos), self.env.rejected.copy()

    def step(self, action=None, embodiment=None):
        """Take one battle action. A design given here is ignored with a warning: the team is fixed until the next reset."""
        if not self._started:
            raise RuntimeError("reset() must be called before step()")
        if embodiment is not None:
            warnings.warn("this environment fixes the team for the duration of a battle, so the embodiment given to step is ignored; "
                          "pass it to reset instead", stacklevel=2)
        if action is None:
            raise ValueError("step requires an action")
        observation, reward, terminated, truncated, infos = self.env.step(torch.tensor([int(action)]))
        terminated, truncated = terminated.item(), truncated.item()
        if terminated or truncated:  # the next episode has begun already
            self._started = False
            observation, infos = infos["final_obs"], infos["final_info"]
        return self._only(observation), reward.item(), terminated, truncated, self._info(infos)

    def render(self):
        """The replay of the last finished battle as HTML, None before the first"""
        return self.env.render(0)

    def close(self) -> None:
        self.env.close()

    @staticmethod
    def _only(observation: dict) -> dict:
        return {name: value[0] for name, value in observation.items()}

    @staticmethod
    def _info(infos: dict) -> dict:
        """The entries that Gymnasium's vector infos mark as given"""
        given = {name: value[0] for name, value in infos.items() if not name.startswith("_") and infos[f"_{name}"][0]}
        return {name: value.item() if isinstance(value, (torch.Tensor, np.generic)) else value for name, value in given.items()}
