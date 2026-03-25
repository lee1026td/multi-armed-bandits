import math
import numpy as np

from algos.algorithm import Algorithm, set_rnd_seed


class KLUCB(Algorithm):
    def get_regret(self, T: int, max_iter=100):
        regrets = np.zeros((T, max_iter))
        for k in range(max_iter):
            self.reset()
            set_rnd_seed(k)

            for i in range(self.N):
                self.update(i)
                regrets[i, k] = self.regret

            is_gauss = hasattr(self.env, "means")

            for t in range(self.N + 1, T + 1):
                if is_gauss:
                    ucb_vals = np.array([self.kl_ucb_gaussian(t, self.emp_means[i], self.num_pulls[i]) for i in range(self.N)])
                else:
                    ucb_vals = np.array([self.kl_ucb_bernoulli(t, self.emp_means[i], self.num_pulls[i]) for i in range(self.N)])

                arm = int(np.random.choice(np.flatnonzero(ucb_vals == ucb_vals.max())))

                self.update(arm)
                regrets[t - 1, k] = self.regret

        mean_regret = regrets.mean(axis=1)

        return mean_regret

    def kl_divergence_bernoulli(self, p, q, eps=1e-12):
        p = min(max(p, eps), 1 - eps)
        q = min(max(q, eps), 1 - eps)
        return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))

    def kl_ucb_bernoulli(self, t, emp_means, num_pulls, eps=1e-3):
        emp_means = min(max(emp_means, 1e-6), 1 - 1e-6)
        lo, hi = emp_means, 1.0
        ft = 1.0 + t * math.log(t) ** 2.0

        while hi - lo > eps:
            mid = (lo + hi) / 2
            if num_pulls * self.kl_divergence_bernoulli(emp_means, mid) <= ft:
                lo = mid
            else:
                hi = mid

        return (lo + hi) / 2

    def kl_ucb_gaussian(self, t, emp_means, num_pulls, c=3.0):
        if num_pulls == 0:
            return float('inf')

        confidence_interval = math.sqrt(2.0 * (math.log(t) + c * np.log(np.log(t))) / num_pulls)
        return emp_means + confidence_interval
