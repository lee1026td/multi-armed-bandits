import random
from dataclasses import dataclass, field
from typing import List

from envs.bandit import Bandit


@dataclass
class GaussianBandit(Bandit):
    means: List[float] = field(default_factory=lambda: [-1.0, 0.0, 1.0, 2.0, 2.2])

    def pull(self, arm: int) -> float:
        return self.means[arm] + random.gauss(0, 1)

    @property
    def K(self) -> int:
        return len(self.means)

    @property
    def best_mean(self) -> float:
        return max(self.means)
