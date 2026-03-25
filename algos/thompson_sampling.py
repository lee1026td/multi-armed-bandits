import numpy as np

from algos.algorithm import Algorithm, set_rnd_seed


class ThompsonSampling(Algorithm):
    def __init__(self, env, use_beta: bool):
        super().__init__(env)
        self.use_beta = use_beta

        if use_beta:
            self.reset_beta()

    def reset_beta(self):
        self.alpha = np.ones(self.N)
        self.beta = np.ones(self.N)

    def get_regret(self, T: int, max_iter=100):
        regrets = np.zeros((T, max_iter))
        for k in range(max_iter):
            self.reset()
            set_rnd_seed(k)

            if self.use_beta:
                self.reset_beta()

            for t in range(1, T + 1):
                if self.use_beta:
                    samples = np.array([np.random.beta(self.alpha[i], self.beta[i]) for i in range(self.N)])
                else:
                    samples = np.array([np.random.normal(self.emp_means[i], 1.0) for i in range(self.N)])

                arm = np.argmax(samples)

                reward = self.env.pull(arm)

                self.num_pulls[arm] += 1
                self.rewards[arm] += reward
                self.emp_means[arm] = self.rewards[arm] / self.num_pulls[arm]

                if self.use_beta:
                    if reward == 1:
                        self.alpha[arm] += 1
                    else:
                        self.beta[arm] += 1

                self.regret += self.opt_mean - self.means[arm]
                regrets[t - 1, k] = self.regret

        mean_regret = regrets.mean(axis=1)

        return mean_regret
