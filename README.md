<div align="center">

# StateDynamics Lab

### A Health Score and Optimal Interventions for Firms, Learned from Financial Statements

[![Report](https://img.shields.io/badge/Progress%20report-PDF-B31B1B?style=flat-square&logo=adobeacrobatreader&logoColor=white)](DSML_Control_Theory_RL_Progress_Report.pdf)
[![Duke](https://img.shields.io/badge/Duke-CEE%20690%20Data%20Science%20%26%20ML-00539B?style=flat-square)](#about)
[![Status](https://img.shields.io/badge/status-in%20progress-555555?style=flat-square)](#status)

**Felipe Jaramillo** and **Saemin Kim** · Duke University · Fall 2025

</div>

---

Most distress models answer a yes-or-no question: will this firm fail? This project asks the question a manager or restructuring investor actually faces: given where the firm stands today, how healthy is it, and which action makes it stronger next quarter?

The idea borrows from chess engines, which score a position and then search for the move that improves it. Here, a firm's quarterly financial condition is the **state**, management decisions are **actions**, and the goal is a policy that maps one to the other.

$$
x_{t+1} = f(x_t, a_t) + \varepsilon_t
$$

- $x_t \in \mathbb{R}^d$ is a vector of financial ratios: profitability, leverage, and liquidity
- $a_t \in$ {Reinvest, Refinance, Cost-cut, Hold}, inferred from changes in capex, debt, and SG&A
- $f$ is a transition function learned from historical firm-quarters
- $\varepsilon_t$ captures shocks and unmodeled structure

<div align="center">
<img width="460" alt="Two-layer workflow: learned environment and optimal control" src="https://github.com/user-attachments/assets/ff32a824-c515-4023-b134-735147a38286" />
</div>

## Layer A: learning the environment

Supervised models (logistic regression, random forest, gradient boosting) learn the transition map and turn raw statements into a **stochastic simulator** that can roll a firm forward under any sequence of actions:

$$
\hat{x}_{t+1} = \mathbb{E}[x_{t+1} \mid x_t, a_t], \qquad \varepsilon_t \sim \hat{p}(\cdot \mid x_t, a_t)
$$

The same models produce a continuous **health score** that combines forecast returns and distress probability:

$$
V(x_t) = \alpha\, \hat{r}_{t+1} - \beta\, \hat{P}(\text{distress})_t
$$

Validation uses expanding-window time-series cross-validation, so no future data leaks into training.

## Layer B: optimal decisions

With transitions learned and $V$ as the reward, choosing interventions becomes a finite-horizon stochastic control problem:

$$
V(x_t) = \max_{a \in \mathcal{A}} \Big[ r(x_t, a) + \gamma\, \mathbb{E}\big[V(x_{t+1}) \mid x_t, a\big] \Big]
$$

It is approximated with tabular Q-learning over states clustered into about 50 prototypes with k-means:

$$
Q(x_t,a_t) \leftarrow r(x_t,a_t) + \gamma \max_{a'} Q(x_{t+1}, a'), \qquad \pi^*(x_t) = \arg\max_a Q(x_t, a)
$$

## Status

The [progress report](DSML_Control_Theory_RL_Progress_Report.pdf) covers a pilot on 10 large-cap firms across five sectors (67 firm-quarters from SEC filings). Early results, which the report treats as preliminary given the small sample:

| Component | Result |
|---|---|
| Distress classification (random forest, 5-fold CV) | 78% accuracy |
| Transition model, out-of-sample R² | ROA 0.76 · Debt/Equity 0.71 · Current ratio 0.68 |
| Most predictive features for distress | Operating margin, debt/equity, current ratio |
| Early policy behavior | High-leverage states favor refinancing; low-liquidity states favor cost cuts |

Next steps in the report: expand to 50+ firms from WRDS Compustat, add macro features (Fed funds rate, VIX, GDP growth), and evaluate policies with Monte Carlo rollouts and bootstrap confidence intervals.

## Repository contents

```
DSML_Control_Theory_RL_Progress_Report.pdf   progress report (7 pages)
```

## About

Course project for CEE 690, Data Science and Machine Learning, at Duke University (Fall 2025).
