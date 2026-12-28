"""Shared interface for deterministic Hard 10 episodes."""

import re
from dataclasses import dataclass
from types import SimpleNamespace


@dataclass(frozen=True)
class Step:
    reward: int
    finished: bool
    score: int
    success: bool


class World:
    def taskdescription(self):
        return f"{self.goal}\nCommands (some require preparation)\n" + " | ".join(self.commands)

    @property
    def env(self):
        return self

    @staticmethod
    def parse_action(output):
        line = re.sub(r"^\s*(?:action\s*:\s*|>\s*)", "", output, flags=re.I)
        return " ".join(line.lower().strip().rstrip(".").split())

    def __init__(self, number, name, variation, limit):
        if limit < 1:
            raise ValueError("Positive command limit required")
        self.number = number
        self.task = SimpleNamespace(sub_task_name=name, variation_idx=variation)
        self.v = variation % 2
        self.limit = limit
        self.reset()

    def reset(self):
        self.steps = self.score = 0
        self.success = self.finished = False
        self.setup()
        self.commands = sorted(self.commands)
        return self.taskdescription()

    def end(self, won, observation):
        self.finished = True
        self.success = bool(won)
        if won:
            self.score = 100
        return observation

    def step(self, output):
        if self.finished:
            raise RuntimeError("Attempt ended. Reset before acting.")
        action = self.parse_action(output)
        self.steps += 1
        before = self.score
        obs = self.act(action if action in self.commands else "")
        if action not in self.commands:
            obs = "Unknown command. " + obs
        self.finished |= self.steps >= self.limit
        return obs, Step(self.score - before, self.finished, self.score, self.success)
