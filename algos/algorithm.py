import numpy as np
import random

from envs.bandit import Bandit


def set_rnd_seed(seed: int):
    np.random.seed(seed)
    random.seed(seed)


class Algorithm:
    def __init__(self, env: Bandit):
        self.env = env
        self.means = env.means if hasattr(env, "means") else env.probs
        self.N = env.K
        self.opt_mean = env.best_mean
        self.reset()

    def reset(self):
        self.regret = 0.0
        self.rewards = np.zeros(self.N)
        self.emp_means = np.zeros(self.N)
        self.num_pulls = np.zeros(self.N)

    def get_regret(self, *args, **kwargs):
        raise NotImplementedError

    def update(self, arm: int):
        self.num_pulls[arm] += 1
        self.rewards[arm] += self.env.pull(arm)
        self.emp_means[arm] = self.rewards[arm] / self.num_pulls[arm]
        self.regret += self.opt_mean - self.means[arm]
