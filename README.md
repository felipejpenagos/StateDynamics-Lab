## StateDynamics Lab
#### An ongoing interdisciplinary project within Duke's DSML, Data Science and Machine Learning (CEE690) course.
This project builds a data-driven control framework where a firm's quarterly financial condition is treated as a **state variable** evolving under uncertainty. Using supervised learning, probabilistic modeling, and reinforcement learning, we estimate how firms transition across states and how different managerial actions influence long-run financial health.

We model the system as a controlled stochastic process:

```math
x_{t+1} = f(x_t, a_t) + \varepsilon_t,
```

where:
- $x_t \in \mathbb{R}^d$ represents a vector of engineered financial ratios (profitability, leverage, liquidity, etc.),
- $a_t$ represents discrete interventions available to management,
- $f$ is an empirically learned transition function,
- $\varepsilon_t$ captures shocks and unmodeled structure.

---

## 1. Learning the Environment (Supervised ML)

To approximate the transition map $f(x_t, a_t)$, we train regression models on historical firm-quarter data. This step converts raw financial statements into a **stochastic simulator** capable of generating realistic future trajectories under any action sequence.

Formally, the model provides:

```math
\hat{x}_{t+1} = \mathbb{E}[x_{t+1}\mid x_t, a_t], \qquad \varepsilon_t \sim \hat{p}(\cdot \mid x_t, a_t)
```

enabling Monte Carlo evaluation of alternative policies. This replaces closed-form structural models with a purely data-driven dynamics estimator.

---

## 2. Defining a Health or Value Function

A key component is a continuous **state evaluation function** mapping financial conditions to a scalar "health score":

```math
V(x_t) = g\!\left(\hat{r}_{t+1}, \hat{p}_{\text{distress}}(x_t)\right)
```

where $g(\cdot)$ combines ML-based forecasts of future returns and distress risk into a single interpretable metric. This score serves two purposes:

1. It provides smooth gradients between "healthy" and "distressed" states.
2. It becomes the **reward signal** for optimal control.

---

## 3. Optimal Decision-Making (Control + RL)

With $V(x)$ defined and transitions learned, the corporate decision problem becomes a finite-horizon stochastic control problem:

```math
V^\pi(x_t) = \mathbb{E}\left[ \sum_{k=0}^{T} \gamma^k \, r(x_{t+k}, a_{t+k}) \;\middle|\; \pi \right],
```

where $\pi$ is a policy mapping states to actions. The optimal policy satisfies the Bellman equation:

```math
V(x_t) = \max_{a \in \mathcal{A}} \left[ r(x_t, a) + \gamma \, \mathbb{E}[V(x_{t+1})\mid x_t, a] \right].
```

We approximate this by Q-learning:

```math
Q(x_t,a_t) \leftarrow r(x_t,a_t) + \gamma \max_{a'} Q(x_{t+1}, a'),
```

yielding a data-driven policy $\pi^*(x_t)=\arg\max_{a} Q(x_t,a)$.

This helps infer *which interventions tend to produce healthier firms over time*, conditional on current financial structure.

<img width="552" height="696" alt="workflow_proposed" src="https://github.com/user-attachments/assets/ff32a824-c515-4023-b134-735147a38286" />

---

## 4. Motivation/Deliverables
The approach integrates:
- **Supervised learning** for empirical learning,  
- **Probabilistic modeling** for uncertainty quantification,  
- **Reinforcement learning** for sequential decision-making,  
- **Corporate finance** for mapping actions to financial trajectories.

A huge subset of machine learning research or applications focuses in forecasting. With this project, we aim to generalize a framework for reacting.
That is, given that an uncertain situation occurs, we must answer: what is the optimal decision (or set of decisions) a company can take to increase its probabilities
of reaching a predetermined success benchmark? Alternatively, the set of steps (turnaround) that minimizes (addresses) the probability of financial distress.

The resulting system can:
- simulate paths for thousands of firm-years,  
- evaluate counterfactual strategies,  
- and learn policies that reduce distress risk over multi-quarter horizons.
