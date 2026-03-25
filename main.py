import os
import numpy as np
import matplotlib.pyplot as plt

from envs.bernoulli_bandit import BernoulliBandit
from envs.gaussian_bandit import GaussianBandit
from algos.etc import ETC
from algos.epsilon_greedy import EpsilonGreedy
from algos.ucb import UCB
from algos.kl_ucb import KLUCB
from algos.thompson_sampling import ThompsonSampling


RUNS_DIR = "runs"


def ensure_runs_dir():
    if not os.path.exists(RUNS_DIR):
        os.makedirs(RUNS_DIR)


def plot(x_values, y_values, xlabel, ylabel, title, filename):
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, y_values, marker='o', linewidth=2, markersize=4)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RUNS_DIR, f"{filename}.png"), dpi=150)
    plt.close()
    print(f"  Saved: {RUNS_DIR}/{filename}.png")


def line_double_plot(x_values, y1_values, y2_values, label1, label2, xlabel, ylabel, title, filename,
                     log_y_scale=False):
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, y1_values, label=label1, linewidth=2)
    plt.plot(x_values, y2_values, label=label2, linewidth=2)
    if log_y_scale:
        plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RUNS_DIR, f"{filename}.png"), dpi=150)
    plt.close()
    print(f"  Saved: {RUNS_DIR}/{filename}.png")


def get_user_input():
    print("=" * 60)
    print("Multi-Armed Bandit Experiment")
    print("=" * 60)

    print("\nSelect bandit environment:")
    print("  1. Gaussian Bandit")
    print("  2. Bernoulli Bandit")
    print("  3. Both")

    while True:
        choice = input("\nEnter choice (1/2/3) [default: 3]: ").strip()
        if choice == "":
            choice = "3"
        if choice in ["1", "2", "3"]:
            break
        print("Invalid choice. Please enter 1, 2, or 3.")

    env_choice = int(choice)

    gBandit = None
    bBandit = None

    if env_choice in [1, 3]:
        print("\n--- Gaussian Bandit Configuration ---")
        default_means = [-1.0, 0.0, 1.0, 2.0, 2.2]
        print(f"Default arm means: {default_means}")
        custom = input("Enter custom means (comma-separated) or press Enter for default: ").strip()

        if custom:
            try:
                means = [float(x.strip()) for x in custom.split(",")]
                gBandit = GaussianBandit(means=means)
            except ValueError:
                print("Invalid input. Using default means.")
                gBandit = GaussianBandit()
        else:
            gBandit = GaussianBandit()

        print(f"Gaussian Bandit arms: {gBandit.means}")

    if env_choice in [2, 3]:
        print("\n--- Bernoulli Bandit Configuration ---")
        default_probs = [0.1, 0.3, 0.5, 0.7, 0.75]
        print(f"Default arm probabilities: {default_probs}")
        custom = input("Enter custom probabilities (comma-separated, 0-1) or press Enter for default: ").strip()

        if custom:
            try:
                probs = [float(x.strip()) for x in custom.split(",")]
                if all(0 <= p <= 1 for p in probs):
                    bBandit = BernoulliBandit(probs=probs)
                else:
                    print("Probabilities must be between 0 and 1. Using default.")
                    bBandit = BernoulliBandit()
            except ValueError:
                print("Invalid input. Using default probabilities.")
                bBandit = BernoulliBandit()
        else:
            bBandit = BernoulliBandit()

        print(f"Bernoulli Bandit arms: {bBandit.probs}")

    T_input = input("\nEnter horizon T [default: 2000]: ").strip()
    T = int(T_input) if T_input else 2000

    return gBandit, bBandit, T


def run_experiments(gBandit, bBandit, T):
    ensure_runs_dir()
    print("\n" + "=" * 60)
    print("Running Experiments...")
    print("=" * 60)

    if gBandit is not None:
        print("\n[1/6] ETC Algorithm (Gaussian Bandit)")
        m_values = list(range(20, 201, 10))
        etc = ETC(gBandit)
        cum_regrets = etc.get_regret(T, m_values)
        plot(m_values, cum_regrets, "Exploration rounds (m)", "Cumulative Regret",
             f"ETC - Gaussian Bandits (T = {T})", "ETC")

        print("\n[2/6] Epsilon-Greedy Algorithm (Gaussian Bandit)")
        alpha_values = [round(a, 2) for a in np.arange(0.18, 0.49, 0.03)]
        eps_greedy = EpsilonGreedy(gBandit)
        regrets = eps_greedy.get_regret(T, alpha_values)
        plot(alpha_values, regrets, r"$\alpha$", "Cumulative Regret",
             f"Epsilon-Greedy - Gaussian Bandit (T = {T})", "EpsGreedy")

        print("\n[3/6] UCB & KL-UCB (Gaussian Bandit)")
        ucb = UCB(gBandit)
        kl_ucb = KLUCB(gBandit)
        ucb_regrets = ucb.get_regret(T)
        kl_ucb_regrets = kl_ucb.get_regret(T)
        line_double_plot(range(1, T + 1), ucb_regrets, kl_ucb_regrets, "UCB", "KL-UCB",
                         f"t (1-{T})", "Cumulative Regret",
                         f"UCB & KL-UCB - Gaussian Bandit (T = {T})", "Gauss_UCB",
                         log_y_scale=True)

        print("\n[5/6] Thompson Sampling (Gaussian Bandit)")
        ts_gaussian_beta = ThompsonSampling(gBandit, True)
        ts_gaussian = ThompsonSampling(gBandit, False)
        beta_regrets = ts_gaussian_beta.get_regret(T)
        gauss_regrets = ts_gaussian.get_regret(T)
        line_double_plot(range(1, T + 1), beta_regrets, gauss_regrets,
                         "Beta Prior", "Gaussian Prior : N(emp_mean, 1.0)",
                         f"t (1-{T})", "Cumulative Regret",
                         f"Thompson Sampling - Gaussian Bandit (T = {T}) with Beta & Gaussian Prior",
                         "Gauss_TS", log_y_scale=True)

    if bBandit is not None:
        print("\n[4/6] UCB & KL-UCB (Bernoulli Bandit)")
        ucb = UCB(bBandit)
        kl_ucb = KLUCB(bBandit)
        ucb_regrets = ucb.get_regret(T)
        kl_ucb_regrets = kl_ucb.get_regret(T)
        line_double_plot(range(1, T + 1), ucb_regrets, kl_ucb_regrets, "UCB", "KL-UCB",
                         f"t (1-{T})", "Cumulative Regret",
                         f"UCB & KL-UCB - Bernoulli Bandit (T = {T})", "Bern_UCB",
                         log_y_scale=True)

        print("\n[6/6] Thompson Sampling (Bernoulli Bandit)")
        ts_bern_beta = ThompsonSampling(bBandit, True)
        ts_bern_gauss = ThompsonSampling(bBandit, False)
        beta_regrets = ts_bern_beta.get_regret(T)
        gauss_regrets = ts_bern_gauss.get_regret(T)
        line_double_plot(range(1, T + 1), beta_regrets, gauss_regrets,
                         "Beta Prior", "Gaussian Prior : N(emp_mean, 1.0)",
                         f"t (1-{T})", "Cumulative Regret",
                         f"Thompson Sampling - Bernoulli Bandit (T = {T}) with Beta & Gaussian Prior",
                         "Bern_TS", log_y_scale=True)

    print("\n" + "=" * 60)
    print(f"All experiments completed! Results saved in '{RUNS_DIR}/' directory.")
    print("=" * 60)


def main():
    gBandit, bBandit, T = get_user_input()
    run_experiments(gBandit, bBandit, T)


if __name__ == "__main__":
    main()
