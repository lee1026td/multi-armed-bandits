# Multi-Armed Bandits

Multi-Armed Bandit 알고리즘 실험을 위한 Python 프레임워크입니다.

## 구조

```
multi-armed-bandits/
├── main.py                  # 메인 실행 파일
├── envs/                    # Bandit 환경
│   ├── bandit.py            # 추상 베이스 클래스
│   ├── bernoulli_bandit.py  # Bernoulli Bandit
│   └── gaussian_bandit.py   # Gaussian Bandit
├── algos/                   # 알고리즘
│   ├── algorithm.py         # 알고리즘 베이스 클래스
│   ├── etc.py               # Explore-Then-Commit
│   ├── epsilon_greedy.py    # Epsilon-Greedy
│   ├── ucb.py               # UCB (Upper Confidence Bound)
│   ├── kl_ucb.py            # KL-UCB
│   └── thompson_sampling.py # Thompson Sampling
└── runs/                    # 실험 결과 (그래프)
```

## 요구사항

```bash
pip install numpy matplotlib
```

## 실행

```bash
python main.py
```

실행 시 대화형 인터페이스가 제공됩니다:

1. **Bandit 환경 선택**: Gaussian, Bernoulli, 또는 둘 다
2. **Arm의 mean/probability 설정**: 기본값 사용 또는 커스텀 입력
3. **Horizon T 설정**: 실험 횟수 (기본값: $2000$)

## 알고리즘

### ETC (Explore-Then-Commit)
- 탐색 단계에서 모든 arm을 $m$번씩 당긴 후, 가장 높은 평균 보상을 가진 arm만 선택
- m 값에 따른 cumulative regret 변화를 분석

### Epsilon-Greedy
- 확률 $\epsilon$ 로 Explore(랜덤 arm), $1-\epsilon$ 으로 Exploit(best arm)
- $\alpha$ 파라미터에 따른 $\epsilon$ 감소율 조절

### UCB (Upper Confidence Bound)
- 각 arm의 신뢰 상한을 계산하여 가장 높은 값을 가진 arm 선택
- 불확실성이 높은 arm에 가중치 부여

### KL-UCB
- KL divergence 기반의 UCB
- Bernoulli Bandit에서 더 효과적

### Thompson Sampling
- 베이지안 접근: 각 arm의 보상 분포에서 샘플링
- Beta Prior (Bernoulli용) 또는 Gaussian Prior 사용 가능

## 출력

실험 결과는 `runs/` 디렉토리에 PNG 파일로 저장됩니다:

- `ETC.png` - ETC 알고리즘 (m vs Cumulative Regret)
- `EpsGreedy.png` - Epsilon-Greedy (α vs Cumulative Regret)
- `Gauss_UCB.png` - Gaussian Bandit에서 UCB vs KL-UCB
- `Bern_UCB.png` - Bernoulli Bandit에서 UCB vs KL-UCB
- `Gauss_TS.png` - Gaussian Bandit에서 Thompson Sampling
- `Bern_TS.png` - Bernoulli Bandit에서 Thompson Sampling

## 예시

```bash
$ python main.py
============================================================
Multi-Armed Bandit Experiment
============================================================

Select bandit environment:
  1. Gaussian Bandit
  2. Bernoulli Bandit
  3. Both

Enter choice (1/2/3) [default: 3]: 3

--- Gaussian Bandit Configuration ---
Default arm means: [-1.0, 0.0, 1.0, 2.0, 2.2]
Enter custom means (comma-separated) or press Enter for default:

--- Bernoulli Bandit Configuration ---
Default arm probabilities: [0.1, 0.3, 0.5, 0.7, 0.75]
Enter custom probabilities (comma-separated, 0-1) or press Enter for default:

Enter horizon T [default: 2000]:

============================================================
Running Experiments...
============================================================

[1/6] ETC Algorithm (Gaussian Bandit)
  Saved: runs/ETC.png
...
```
