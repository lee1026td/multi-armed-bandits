import math
import numpy as np

from algos.algorithm import Algorithm, set_rnd_seed


class UCB(Algorithm):
    def get_regret(self, T: int, max_iter=100):
        regrets = np.zeros((T, max_iter))
        for k in range(max_iter):
            self.reset()
            set_rnd_seed(k)

            for i in range(self.N):
                self.update(i)
                regrets[i, k] = self.regret

            for t in range(self.N + 1, T + 1):
                confidence_bounds = np.sqrt(8.0 * math.log(t) / np.maximum(self.num_pulls, 1))
                ucb = self.emp_means + confidence_bounds

                arm = np.argmax(ucb)

                self.update(arm)
                regrets[t - 1, k] = self.regret

        mean_regrets = regrets.mean(axis=1)

        return mean_regrets
