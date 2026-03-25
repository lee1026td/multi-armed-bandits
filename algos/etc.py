import numpy as np

from algos.algorithm import Algorithm, set_rnd_seed


class ETC(Algorithm):
    def get_regret(self, T: int, m_list: list, max_iter=100):
        regrets = np.zeros((len(m_list), max_iter))

        for m_idx, m in enumerate(m_list):
            for k in range(max_iter):
                self.reset()
                set_rnd_seed(k)

                for _ in range(m):
                    for i in range(self.N):
                        self.update(i)

                commit_arm = np.argmax(self.emp_means)

                exploit_steps = T - m * self.N
                for _ in range(exploit_steps):
                    self.update(commit_arm)

                regrets[m_idx, k] = float(self.regret)

        mean_regret = regrets.mean(axis=1)
        return mean_regret
