from abc import ABC, abstractmethod
from typing import List


class Bandit(ABC):
    @abstractmethod
    def pull(self, arm: int) -> float:
        pass

    @property
    @abstractmethod
    def K(self) -> int:
        pass

    @property
    @abstractmethod
    def best_mean(self) -> float:
        pass
