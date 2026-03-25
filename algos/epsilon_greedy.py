import math
import numpy as np

from algos.algorithm import Algorithm, set_rnd_seed


class EpsilonGreedy(Algorithm):
    def get_regret(self, T: int, alpha_list: list, max_iter=100):
        regrets = np.zeros((len(alpha_list), max_iter))

        for a_idx, alpha in enumerate(alpha_list):
            for k in range(max_iter):
                self.reset()
                set_rnd_seed(k)

                for t in range(1, T + 1):
                    logt = max(math.log(max(t, 2)), 1e-12)

                    eps = (t ** (-alpha) * (5.0 * logt) ** (-alpha))

                    is_explore = np.random.binomial(1, eps) == 1

                    if is_explore:
                        arm = np.random.randint(self.N)
                    else:
                        arm = np.argmax(self.emp_means)

                    self.update(arm)
                regrets[a_idx, k] = float(self.regret)

        mean_regret = regrets.mean(axis=1)
        return mean_regret
