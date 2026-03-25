import random
from dataclasses import dataclass, field
from typing import List

from envs.bandit import Bandit


@dataclass
class BernoulliBandit(Bandit):
    probs: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5, 0.7, 0.75])

    def pull(self, arm: int) -> float:
        return 1.0 if random.random() < self.probs[arm] else 0.0

    @property
    def K(self) -> int:
        return len(self.probs)

    @property
    def best_mean(self) -> float:
        return max(self.probs)
