# Theory primer

A 5-minute refresher on what DEA is and what the most common models compute.

## The setup

You have $n$ Decision-Making Units (DMUs), each consuming $m$ inputs and producing $s$ outputs:

$$
\mathbf{x}_j = (x_{1j}, \dots, x_{mj})^\top, \quad
\mathbf{y}_j = (y_{1j}, \dots, y_{sj})^\top, \quad j = 1, \dots, n.
$$

DEA constructs an empirical production frontier from the observed data and measures how far each DMU sits from that frontier.

## CCR (input-oriented, CRS)

For DMU $j_0$ the input-oriented CCR efficiency $\theta^*$ solves:

$$
\begin{aligned}
\min_{\theta, \boldsymbol{\lambda}} \quad & \theta \\
\text{s.t.} \quad & \theta \mathbf{x}_{j_0} - \mathbf{X}\boldsymbol{\lambda} \ge \mathbf{0} \\
& \mathbf{Y}\boldsymbol{\lambda} \ge \mathbf{y}_{j_0} \\
& \boldsymbol{\lambda} \ge \mathbf{0}
\end{aligned}
$$

$\theta^* = 1$ means DMU $j_0$ is on the frontier; $\theta^* < 1$ means inputs could be proportionally reduced to $\theta^* \mathbf{x}_{j_0}$ while still producing $\mathbf{y}_{j_0}$. The non-zero entries of $\boldsymbol{\lambda}^*$ identify the **peers** that benchmark $j_0$.

## BCC (input-oriented, VRS)

Add the convexity constraint:

$$
\sum_{j=1}^{n} \lambda_j = 1.
$$

This restricts the reference set to convex combinations of observed DMUs, allowing variable returns to scale. **Scale efficiency** is then $\theta_{\text{CCR}} / \theta_{\text{BCC}}$.

## SBM (slacks-based)

Where radial models contract all inputs proportionally, SBM optimises the slacks directly:

$$
\rho^* = \min \frac{1 - \frac{1}{m}\sum_i s_i^- / x_{i, j_0}}{1 + \frac{1}{s}\sum_r s_r^+ / y_{r, j_0}}
$$

Subject to feasibility constraints. SBM is invariant to units of measurement and treats input/output excesses symmetrically — useful when slacks matter for managerial recommendations.

## Orientation

Most models support three orientations: **input** (minimise inputs holding outputs fixed), **output** (maximise outputs holding inputs fixed), and **non-oriented** (improve both simultaneously, used by SBM, additive, DDF).

## Returns to scale

| RTS | Meaning |
|---|---|
| CRS (CCR) | Doubling inputs doubles outputs. Conservative — efficiency includes scale effects. |
| VRS (BCC) | Returns to scale vary with size. Isolates **technical** efficiency. |
| NIRS / NDRS | Constrains scale to be non-increasing / non-decreasing — used to detect direction of scale inefficiency. |
| FDH | Drops convexity — frontier built only from observed points. Most permissive. |

## What DEA does **not** do

- **Causal inference.** DEA tells you who's on the frontier, not why. For attribution, pair with regression on contextual variables (`pydeax.stats.tobit`, OLS, …).
- **Statistical confidence intervals.** The basic LP is deterministic. For CIs, use the [Simar–Wilson bootstrap](tutorials/bootstrap.md).
- **Out-of-sample prediction.** DEA describes the observed frontier; it does not extrapolate to new DMUs.

## Suggested reading

- Cooper, W. W., Seiford, L. M., & Tone, K. (2007). *Data Envelopment Analysis: A Comprehensive Text with Models, Applications, References and DEA-Solver Software*. Springer.
- Cooper, W. W., Seiford, L. M., & Zhu, J. (eds.) (2011). *Handbook on Data Envelopment Analysis* (2nd ed.). Springer.
- Bogetoft, P., & Otto, L. (2011). *Benchmarking with DEA, SFA, and R*. Springer.

For per-model references, see [All 49+ models](models.md).
