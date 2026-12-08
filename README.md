# Planning smarter training weeks for runners with reinforcement learning

> Used training logs from 74 competitive runners to learn when to cut, hold, build or spike weekly training load. The learned plans score about **27% higher** than the athletes' own choices on a reward built from training volume and the runners' own rating of training success.

![Policy comparison](reports/figures/policy_comparison.png)

## The problem
Coaches decide every week whether an athlete should increase, hold or reduce training. Get it wrong and the athlete either stalls or risks overload. This project asks: **can a decision-making model learn a sensible weekly training-load strategy from historical logs?**

The same technique (learning a decision policy from historical data) applies to business problems such as pricing, inventory reorder decisions and marketing spend.

## The data
- **Source:** [Injury Prediction for Competitive Runners (Kaggle)](https://www.kaggle.com/datasets/shashwatwork/injury-prediction-for-competitive-runners), from Lövdal, den Hartigh & Azzopardi (2021), DOI: 10.34894/UWU9PV
- **Size:** 42,798 weekly records from 74 athletes, 72 features (distance, hard-session volume, perceived recovery and success, etc.)
- **Split:** 60 athletes for learning, 14 held out for checking

## Approach
1. **Turn logs into a decision problem (MDP):** 36 states built from load level, acute:chronic workload ratio (ACWR), recovery and session intensity, and 4 actions based on the change in weekly load (cut, hold, build, spike).
2. **Solve it exactly** with dynamic programming (value and policy iteration) to get a benchmark.
3. **Learn from simulation** with Monte Carlo, TD(0), SARSA and Q-learning in a custom Gym-style `RunnerEnv`.
4. **Deep RL:** a Deep Q-Network on the continuous features, with ablations of experience replay and the target network.
5. **Policy gradient methods:** REINFORCE, REINFORCE with baseline, actor-critic and PPO.
6. **Exploration:** bandit strategies (ε-greedy, softmax, UCB1, Thompson sampling) compared by regret.

## Results
| Policy | Value on training athletes | Held-out diagnostic | Agrees with optimum |
|---|---|---|---|
| Optimal (dynamic programming) | **9.38** | 9.00 | 1.00 |
| Q-learning | 9.37 | 8.98 | 0.98 |
| SARSA | 9.37 | 8.98 | 0.95 |
| PPO | 9.36 | 8.98 | 0.97 |
| Actor-critic | 9.35 | 9.00 | 1.00 |
| REINFORCE + baseline | 9.17 | 8.97 | 0.96 |
| Always hold load | 8.54 | **9.19** | 0.31 |
| DQN | 7.81 | 7.71 | 0.33 |
| Athletes' actual choices | 7.39 | 7.91 | 0.31 |

## Key findings
- **Learned policies clearly beat the historical behaviour** on the training athletes (9.38 vs 7.39).
- **Q-learning, SARSA, actor-critic and PPO all recover almost exactly the optimal plan**, which shows the methods were implemented correctly.
- **Adding a baseline cut the noise in policy-gradient updates by about 99%**, which is why it trains so much better than plain REINFORCE.
- **Honest limitation:** on held-out athletes a simple "always hold" plan scores slightly higher, and injury labels could not be reliably time-aligned, so this study makes **no injury-prevention claim**. A real deployment would need validated injury timing and a prospective trial.

![DQN ablation](reports/figures/dqn_ablation.png)

## Tools
Python · NumPy · pandas · PyTorch · matplotlib · scikit-learn · Google Colab

## How to run
1. Open [`notebooks/runner_training_load_rl.ipynb`](notebooks/runner_training_load_rl.ipynb) in Google Colab.
2. Download `week_approach_maskedID_timeseries.csv` from the Kaggle link above and upload it.
3. Run all cells.

## Contact
**Sivam Nachiappan** · [LinkedIn](https://www.linkedin.com/in/sivamnachiappan/) · sivamn256@gmail.com
