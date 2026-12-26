"""Replays of an environment's battles. Only what decides a battle is kept, its seed, teams and choices: a replay plays it again and writes it down.
"""

import numpy as np
import warp as wp
from poke_env.data import to_id_str
from poke_env.data.replay_template import REPLAY_TEMPLATE

from .engine import SKIP, Engine
from .messages import Script
from .state import TEAMS


class Recorder:
    """Keeps the last battle that each lane of a ``Match`` finished"""

    def __init__(self, match, format_name: str, players=("Player 1", "Player 2")):
        self.match, self.format_name, self.players = match, format_name, players
        self.open, self.finished, self.count = [None] * match.engine.lanes, [None] * match.engine.lanes, 0
        match.before = self.begin

    def begin(self):
        """Note the seeds and teams of the battles about to begin"""
        b, lanes = self.match.engine.battles, np.flatnonzero(self.match.fresh.numpy())
        if len(lanes):
            seeds, teams = b.seed.numpy(), {name: getattr(b, name).numpy() for name in TEAMS}
            for lane in lanes:
                self.count += 1
                self.open[lane] = dict(number=self.count, seed=seeds[lane].copy(), choices=[],
                                       teams={name: value[..., lane].copy() for name, value in teams.items()})

    def step(self, ended: np.ndarray):
        """Note the choices of a step, and which battles they ended"""
        for lane, choice in enumerate(self.match.chosen.numpy().T):
            if choice[0] != SKIP:
                self.open[lane]["choices"].append(choice.copy())
        for lane in np.flatnonzero(ended):
            self.finished[lane] = self.open[lane]

    def forget(self):
        self.finished = [None] * len(self.finished)

    def html(self, lanes) -> list[str | None]:
        """The replays of the last battles that these lanes finished"""
        battles = {lane: self.finished[lane] for lane in lanes if self.finished[lane] is not None}
        pages = dict(zip(battles, self.play(list(battles.values())))) if battles else {}
        return [pages.get(lane) for lane in lanes]

    def play(self, battles: list[dict]) -> list[str]:
        """Play recorded battles again and write their pages"""
        engine = Engine(None, np.array([battle["seed"] for battle in battles]), self.match.engine.tables.gen, self.match.engine.device,
                        self.match.engine.preview)
        for name in TEAMS:
            getattr(engine.battles, name).assign(np.stack([battle["teams"][name] for battle in battles], -1))
        engine.reset()
        starts, previews = engine.lines(players=self.players), engine.previews()
        logs = [[f">{self._tag(battle)}", *self._opening(battle["teams"], shown), *lines] for battle, shown, lines in zip(battles, previews, starts)]
        for turn in range(max(len(battle["choices"]) for battle in battles)):
            choices = [battle["choices"][turn] if turn < len(battle["choices"]) else (SKIP, SKIP) for battle in battles]
            engine.step(wp.array(np.array(choices).T, dtype=int, device=engine.device))
            for log, lines in zip(logs, engine.lines(players=self.players)):
                log += ["|", *lines] if lines else []
        return [self._page(battle, log) for battle, log in zip(battles, logs)]

    def _tag(self, battle: dict) -> str:
        return f"battle-{to_id_str(self.format_name)}-{battle['number']}"

    def _opening(self, teams: dict, preview: list[str]) -> list[str]:
        """What Showdown says before ``|start``"""
        gen, (one, two) = self.match.engine.tables.gen, self.players
        return ["|gametype|singles", f"|player|p1|{one}|1|", f"|player|p2|{two}|101|", f"|gen|{gen}", f"|tier|{self.format_name}", *preview, "|",
                *(f"|teamsize|p{s + 1}|{size}" for s, size in enumerate(teams["size"])), "|start"]

    def _page(self, battle: dict, log: list[str]) -> str:
        one, two = self.players
        filled = dict(BATTLE_TAG=self._tag(battle), PLAYER_USERNAME=one, OPPONENT_USERNAME=two, REPLAY_LOG="\n".join(log))
        page = REPLAY_TEMPLATE
        for name, value in filled.items():
            page = page.replace(f"{{{name}}}", value)
        return page
