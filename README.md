# The Reality Game

[![tests](https://github.com/karthikkriishna/the-reality-game/actions/workflows/tests.yml/badge.svg)](https://github.com/karthikkriishna/the-reality-game/actions/workflows/tests.yml)

A recreation and extension of **Cherkashin, Farmer & Lloyd (2009), "The Reality Game"**,
*Journal of Economic Dynamics and Control* 33(5), 1091–1105 ([arXiv:0902.0100](https://arxiv.org/abs/0902.0100)).
It is a betting game where the bets change the odds: a toy model of markets in which beliefs feed back into the outcome.

This repo reproduces all of the paper's figures and Table 1, then takes up the question the paper ends on:
**how fast does the market's inefficiency die out?**

![q_t over time for the five reality maps](figures/fig2_trajectories.png)

## Findings

1. **All of the paper's figures and its Table 1 reproduce.** The simulated decay exponents land within 0.13 of the paper's "observed" column.
2. **The purely subjective game is exactly Bayesian updating.** When the coin's bias equals the market's bet ($q = p$),
   the toss sequence is a mixture of ordinary coins: pick strategy $i$ with probability equal to its initial wealth,
   then flip a coin with bias $s_i$ forever. That gives the paper's Figure 3 in closed form, and it means each
   strategy ends up owning everything with probability equal to its starting wealth.
3. **With infinitely many agents, the game is a generalised Pólya urn** (Hill, Lane & Sudderth 1980). The market's bet
   becomes Laplace's rule of succession, $p_t = (h_t + 1)/(t + 2)$. The paper's approximate mean-field equation (its eq. 15) becomes exact, with $t+3$ in place of $t$, and a
   toss costs $O(1)$ to simulate, so $10^6$ tosses × 2000 runs take seconds.
4. **The paper's predicted convergence exponents (Section 7.3) are too small.** On reality maps
   where the local theory applies cleanly, the measured exponents are $\gamma = \min(1, 2(1-\mu))$ at an interior fixed
   point and $\gamma = 1-\mu$ at an endpoint, as the standard stochastic-approximation calculation predicts. The paper
   predicts $1-\mu$ and $(1-\mu)/2$, a factor of 2 too small at endpoints and at interior fixed points with $\mu \ge 1/2$. The paper's qualitative conclusion holds (a power law that slows down as $\mu \to 1$), but the convergence is faster than predicted.
5. **On the paper's own maps (the arctan family), the asymptotic exponent mostly isn't visible within $10^6$ tosses.** A few runs make large
   early excursions toward the edges, where the arctan maps hug the diagonal $q = p$ and pull back very weakly. Those
   runs carry about half the average inefficiency, which explains why the paper's measured exponents (e.g. 0.13 for
   $\alpha = 0.75$) sit below the local prediction.

## The game

$N$ agents bet all their wealth on a coin each round. Agent $i$ always puts a fraction $s_i$ of its wealth $w_i$ on heads
and $1 - s_i$ on tails; wealth is normalised so $\sum_i w_i = 1$. The total bet on heads is

$$p = \sum_i s_i w_i .$$

The coin lands heads with probability $q(p)$, given by the **reality map** $q$. Betting is pari-mutuel with no house cut,
so the winners split the pot in proportion to what they bet on the winning side:

$$\text{heads: } w_i \leftarrow \frac{s_i w_i}{p}, \qquad \text{tails: } w_i \leftarrow \frac{(1-s_i)\, w_i}{1-p}.$$

The map decides how much "reality" depends on belief: constant $q$ is an ordinary coin, $q = p$ is purely subjective,
$q'(p) < 0$ is self-defeating and $q'(p) > 0$ is self-reinforcing. The paper's family
$q_\alpha(p) = \tfrac12 + \tfrac1\pi \arctan\!\big(\pi\alpha(p - \tfrac12)/(1 - (2p-1)^2)\big)$ has slope $\alpha$ at $p = 1/2$.

The **inefficiency** at time $t$ is the expected log-return available to a tiny rational player, who bets $s = q$:
$r_t = q_t \log\frac{q_t}{p_t} + (1-q_t)\log\frac{1-q_t}{1-p_t}$, i.e. the KL divergence between reality and the market.

## Part 1: recreating the paper

**Figures 1 and 2: reality maps and how $q_t$ evolves.** 29 agents with $s = 1/30, \dots, 29/30$, 2000 tosses, 12 runs per panel.
Self-defeating maps converge to $q = 1/2$; strongly self-reinforcing ones lock onto 0 or 1; in the subjective game the
first few tosses decide where the market settles. For the multimodal map, panel (e) above plots the wager $p_t$
instead of $q_t$, because $q_t$ jumps between ≈0 and ≈1 every round; $p_t$ locks onto a discontinuity at 1/3 or 2/3, as in the paper.

![reality maps](figures/fig1_reality_maps.png)

**Figure 3: the purely subjective game.** (a) and (b) show the distribution of the number of heads; (c) is new and is explained in Part 2.

![subjective game](figures/fig3_subjective_game.png)

**Figure 4: when can a rational player move the market?** With $\alpha = 2$, a rational log-utility player facing a
fixed $s = 1/2$ player can push the market off $1/2$ and profit once her wealth exceeds $w^* = 1/(2\alpha-1) = 1/3$.
This is where the curvature in the paper's eq. (25) changes sign; the code checks that formula against finite differences.

<img src="figures/fig4_rational_player.png" width="560" alt="rational player">

**Figure 5 and Table 1: decay of the inefficiency.** Left: the paper's setting ($N = 3000$). Right: the $N \to \infty$ limit (Part 2), run to $10^6$ tosses.

![inefficiency decay](figures/fig5_inefficiency.png)

| map | slope μ at the attractor | γ predicted (paper) | γ observed (paper) | γ here, N = 3000, t ∈ [10³, 10⁵] | γ here, N → ∞, t ∈ [10⁴, 10⁶] | γ, stochastic approximation |
|---|---|---|---|---|---|---|
| q = 1/2 | 0 (interior) | 1 | 0.99 | 0.97 ± 0.04 | 0.99 ± 0.01 | 1 |
| q = 1 − p | −1 (interior) | 1 | 1.03 | 1.02 ± 0.02 | 0.98 ± 0.01 | 1 |
| α = 0.5 | 0.5 (interior) | 0.5 | 0.49 | 0.39 ± 0.18 | 0.75 ± 0.13 | 1 (log-corrected) |
| α = 0.75 | 0.75 (interior) | 0.25 | 0.13 | 0.21 ± 0.02 | 0.18 ± 0.01 | 0.5 |
| α = 1.5 | 0.54 (endpoint) | 0.23 | 0.20 | 0.33 ± 0.02 | 0.36 ± 0.01 | 0.46 |
| α = 2 | 0.41 (endpoint) | 0.30 | 0.42 | 0.49 ± 0.04 | 0.59 ± 0.00 | 0.59 |

Errors are bootstrap standard errors over runs. The simulations here roughly match the paper's observed values for $N = 3000$.
The disagreement is with the predicted column, which Part 2 looks into.
For $\alpha > 1$ the attractors are the endpoints, where the slope of $q_\alpha$ is $8/(\pi^2\alpha)$.

## Part 2: extensions

### The subjective game is Bayes' rule

With $q = p$, the update $w_i \leftarrow s_i w_i / p$ is Bayes' rule for "which $s_i$ is the coin's true bias?", and $p$ is
the posterior predictive probability of heads. So the tosses have exactly the law of a de Finetti mixture: draw
$\theta = s_i$ with probability $w_i(0)$, then toss iid Bernoulli($\theta$) coins. Two consequences:

$$P\big(m \text{ heads in } t \text{ tosses}\big) = \sum_i w_i(0)\binom{t}{m} s_i^m (1-s_i)^{t-m},$$

which is the paper's Figure 3 in closed form (black curve in Fig. 3a; Fig. 3b is computed straight from it). Also, each
$w_i(t)$ is a bounded martingale, so **strategy $i$ ends up with all the wealth with probability $w_i(0)$.**
Fig. 3(c) checks this with unequal starting wealth over 10,000 runs; every frequency matches within sampling error
([`results/fig3_checks.md`](results/fig3_checks.md)).

In other words, a market in which reality is whatever the market believes does not learn anything. It replays its own prior.

### The continuum limit is a Pólya urn

Take strategies spread uniformly over $[0, 1]$ with equal wealth. After $h$ heads in $t$ tosses the wealth density is
proportional to $s^h(1-s)^{t-h}$, a Beta$(h+1, t-h+1)$ density, so

$$p_t = \frac{h_t+1}{t+2}, \qquad p_{t+1} - p_t = \frac{X_t - p_t}{t+3}, \quad X_t \sim \text{Bernoulli}(q(p_t)).$$

This is the generalised urn of Hill, Lane & Sudderth (1980): start with one red and one black ball, and add a red ball with
probability $q(\text{fraction red})$. Under mild conditions on $q$, their theorem says the fraction converges to a fixed point
of $q$, and each fixed point with $q' < 1$ has positive probability of being the limit. Taking expectations turns the paper's approximate mean-field eq. (15), $E[\Delta p] \approx (q - p)/t$, into the exact
$E[\Delta p_t] = (q_t - p_t)/(t+3)$. The fast simulator in [`fast.py`](src/realitygame/fast.py) uses this reduction.

### How fast does the inefficiency vanish?

Near a fixed point $p^*$ with slope $\mu = q'(p^*) < 1$, write $y_t = p_t - p^*$. Then

$$y_{t+1} = \Big(1 - \frac{1-\mu}{t}\Big)\, y_t + \frac{\xi_t}{t}, \qquad \operatorname{Var}\xi_t \approx p^*(1-p^*),$$

which is a Robbins–Monro stochastic-approximation recursion. Squaring and taking expectations,
$v_{t+1} \approx (1 - 2(1-\mu)/t)\, v_t + \sigma^2/t^2$ for $v_t = E[y_t^2]$, so

* $\mu < 1/2$: $v_t \sim \sigma^2 / ((1-2\mu)\,t)$, the usual $t^{-1/2}$ fluctuations;
* $\mu > 1/2$: $v_t \sim t^{-2(1-\mu)}$, dominated by kicks from early on;
* $\mu = 1/2$: $v_t \sim \log t / t$.

At an interior point $r_t \approx \tfrac12 (1-\mu)^2\, y_t^2 / (p^*(1-p^*))$, so $\gamma = \min(1, 2(1-\mu))$. At an endpoint,
$r_t$ is linear in $p_t$ and $E[p_t]$ follows $E[p_{t+1}] = E[p_t](1 - (1-\mu)/(t+3))$ exactly, so $\gamma = 1-\mu$.
For $\mu < 1/2$ this also predicts the constant: $t\, r_t \to (1-\mu)^2 / (2(1-2\mu))$, i.e. 1/2 for a fair coin and 2/3 for
$q = 1-p$. The simulations (Fig. 5b, $t = 10^6$) give 0.53 and 0.67.

To test this without the arctan family's nonlinearity, Fig. 6 uses two new families: **linear** maps $q = \tfrac12 + \mu(p - \tfrac12)$
(only an interior fixed point) and **proportional** maps $q = \mu p$ (only an endpoint). The fitted exponents follow the
stochastic-approximation line, including the log correction at $\mu = 1/2$ (simulated 0.90 against 0.905 from iterating
the exact recursion). The paper's predictions (Section 7.3) are half as large at endpoints and at interior fixed points with $1/2 \le \mu < 1$; for interior $0 < \mu < 1/2$ the true exponent is 1, between one and two times the paper's $1-\mu$. Full numbers: [`results/exponents.md`](results/exponents.md).

![exponents](figures/fig6_exponents.png)

**Where the derivations part ways.** As I read it, Section 5.5 of the paper (eq. 22) writes the deviation at time $t$ as a sum of independent
kicks, $\Delta_t \propto t^{\mu-1}\sum_{k \le t} \pm k^{-\mu}$, and takes the size of that sum to be $t^{(1-\mu)/2}$.
That is the square root of $\sum_k k^{-\mu}$. A sum of independent $\pm a_k$ has standard deviation $(\sum_k a_k^2)^{1/2}$,
which here is $\sim t^{1/2-\mu}$ for $\mu < 1/2$ and $O(1)$ for $\mu > 1/2$; that gives the rates above. The qualitative
conclusion of the paper stands: convergence is a power law that gets arbitrarily slow as $\mu \to 1$.

### Why the arctan maps look slower still

For $\alpha = 0.5$, 0.75 and 1.5 the arctan maps in Table 1 decay more slowly than the local theory (e.g. $\alpha = 0.75$: measured 0.18,
local theory 0.5). Fig. 7(a) shows why: since $q_\alpha(0) = 0$ and $q_\alpha(1) = 1$, the effective slope
$(q - \tfrac12)/(p - \tfrac12)$ climbs back to 1 near the edges, where the pull back toward the fixed point all but vanishes.
A run that drifts out there in its first few hundred tosses returns very slowly. For $\alpha = 0.75$ the top 5% of runs carry
48% of the mean inefficiency at $t = 10^6$; those runs had wandered a median 0.46 away from 1/2 by $t = 1000$, against 0.30 for
all runs. The *median* run decays at 0.46, close to the local prediction and to the linear map with the same slope (Fig. 7b).
So the measured exponents in the paper describe these transients, not the asymptotics.

![arctan tail](figures/fig7_arctan_tail.png)

### A die instead of a coin

The idea for this extension, including the set-up below, comes from Tyler's blog post
[*Recreating the Reality Game*](https://tylerb23.github.io/technical/2026/06/14/reality-game.html).
Six outcomes, 720 agents, each betting a different ordering of $(1, \dots, 6)/21$, so every agent bets on every face, no
two bet the same way, and the market starts out uniform. With the self-defeating map $q_l = (1 - p_l)/5$ the probabilities
keep wandering within about ±0.02 of 1/6 without settling, and wealth stays spread out (no agent bets uniformly, so none can
take over; the richest holds 8% after 2000 rolls). With $q = p$ one agent ends up with everything. By the Bayes argument
above, each of the 720 is equally likely to be that agent.

![dice](figures/ext_dice.png)

<img src="figures/dice.gif" width="520" alt="dice animation">

## Running it

```bash
git clone https://github.com/karthikkriishna/the-reality-game.git
cd the-reality-game
pip install -e ".[dev]"
pytest                              # 28 tests, under a minute
python experiments/run_all.py       # every figure and table, ~10 min on a laptop
python experiments/run_all.py --quick   # tiny version, ~1 min (note: overwrites figures/)
```

Quick use:

```python
from realitygame import arctan_map, play, uniform_strategies
traj = play(arctan_map(1.5), uniform_strategies(29), n_rounds=2000, n_runs=10, seed=0)
traj.q        # probability of heads, shape (2000, 10)
traj.wealth   # final wealth of each strategy in each run
```

## Layout

```
src/realitygame/
  maps.py       reality maps (one numba-compiled definition shared by all simulators)
  game.py       reference NumPy simulation of the coin game
  fast.py       compiled simulators: N agents, and the N → ∞ urn limit
  rational.py   rational player: log-return, eq. (25), critical wealth
  theory.py     predicted exponents (paper vs stochastic approximation)
  multi.py      L-outcome (dice) version
experiments/    one script per figure; run_all.py runs them all
figures/        generated figures
results/        generated tables (Markdown / CSV)
tests/          pytest suite
```

## References

* D. Cherkashin, J. D. Farmer, S. Lloyd (2009). The reality game. *J. Economic Dynamics and Control* 33(5), 1091–1105. [arXiv:0902.0100](https://arxiv.org/abs/0902.0100)
* B. M. Hill, D. Lane, W. Sudderth (1980). A strong law for some generalized urn processes. *Annals of Probability* 8(2), 214–226.
* R. Pemantle (2007). A survey of random processes with reinforcement. *Probability Surveys* 4, 1–79.
* H. Robbins, S. Monro (1951). A stochastic approximation method. *Annals of Mathematical Statistics* 22(3), 400–407.
