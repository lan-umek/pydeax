# All 49+ models

Every model below is registered in `pydeax.models` and reachable from both the Python API and the desktop GUI dropdown. Models are grouped by family. Use the [API reference](api/index.md) for full signatures.

## Radial (proportional contraction / expansion)

| Model | Returns to scale | Function | Reference |
|---|---|---|---|
| CCR | CRS | `ccr` | Charnes, Cooper, Rhodes (1978) |
| BCC | VRS | `bcc` | Banker, Charnes, Cooper (1984) |
| NIRS | NIRS | `nirs` | Färe, Grosskopf, Lovell (1985) |
| NDRS | NDRS | `ndrs` | Färe, Grosskopf, Lovell (1985) |
| FDH | Free disposal hull | `fdh` | Tulkens (1993) |

## Non-radial (slack-based)

| Model | Function | Reference |
|---|---|---|
| Additive | `additive` | Charnes et al. (1985) |
| SBM (slacks-based measure) | `sbm` | Tone (2001) |
| RDM / Modified SBM (negatives) | `rdm`, `modified_sbm` | Portela, Thanassoulis, Simpson (2004) |
| DDF (directional distance) | `ddf` | Chambers, Chung, Färe (1996) |
| Russell measure | `russell` | Färe, Lovell (1978) |
| ERM (enhanced Russell) | `erm` | Pastor, Ruiz, Sirvent (1999) |

## Super-efficiency

| Model | Function | Reference |
|---|---|---|
| Andersen–Petersen super-efficiency | `super_efficiency` | Andersen, Petersen (1993) |
| Super-efficiency SBM | `super_sbm` | Tone (2002) |

## Cross-efficiency & weights

| Model | Function | Reference |
|---|---|---|
| Cross-efficiency (aggressive / benevolent) | `cross_efficiency` | Sexton, Silkman, Hogan (1986); Doyle, Green (1994) |
| Game cross-efficiency | `game_cross` | Liang, Wu, Cook, Zhu (2008) |
| Weight restrictions (assurance regions) | `weight_restrictions` | Thompson et al. (1986); Allen et al. (1997) |
| Cone-ratio | `cone_ratio` | Charnes, Cooper et al. (1989) |
| Common Set of Weights (CSW) — max-min, aggregate, compromise | `csw_max_min`, `csw_aggregate`, `csw_compromise` | Roll, Cook, Golany (1991); Liu, Peng (2008); Kao, Hung (2005) |

## Partial frontiers (probabilistic)

| Model | Function | Reference |
|---|---|---|
| Order-*m* | `order_m` | Cazals, Florens, Simar (2002) |
| Order-α | `order_alpha` | Aragon, Daouia, Thomas-Agnan (2005) |
| Conditional efficiency | `conditional_efficiency` | Daraio, Simar (2005) |

## Inverse / planning

| Model | Function | Reference |
|---|---|---|
| Inverse DEA (target inputs given output) | `inverse_dea` | Wei, Zhang, Zhang (2000); Hadi-Vencheh, Foroughi (2006) |
| Centralized resource allocation | `centralized_dea` | Lozano, Villa (2004) |
| Goal programming DEA | `goal_programming_dea` | Athanassopoulos (1995); Joro, Korhonen, Wallenius (1998) |

## Productivity & panel

| Model | Function | Reference |
|---|---|---|
| Malmquist productivity index | `malmquist` | Färe et al. (1994) |
| Hicks–Moorsteen index | `hicks_moorsteen` | Bjurek (1996) |
| Färe–Primont index | `fare_primont` | O'Donnell (2008) |
| Window analysis | `window_dea` | Charnes et al. (1985) |
| Dynamic SBM (carry-overs) | `dynamic_sbm` | Tone, Tsutsui (2010) |

## Network / multi-stage

| Model | Function | Reference |
|---|---|---|
| Two-stage relational | `two_stage_relational` | Kao, Hwang (2008) |
| Three-stage | `three_stage` | Tone, Tsutsui (2009) |
| General network DEA | `network_dea` | Färe, Grosskopf (2000) |

## Stochastic / fuzzy / imprecise

| Model | Function | Reference |
|---|---|---|
| Fuzzy DEA (α-cut) | `fuzzy_dea` | Lertworasirikul et al. (2003) |
| Simar–Wilson bootstrap | `simar_wilson_bootstrap` | Simar, Wilson (1998) |
| Stochastic DEA | `stochastic_dea` | Land, Lovell, Thore (1993) |
| Imprecise DEA | `imprecise_dea` | Cooper, Park, Yu (1999) |

## Specialised

| Model | Function | Reference |
|---|---|---|
| Undesirable outputs | `undesirable_dea` | Seiford, Zhu (2002) |
| Categorical / hierarchical | `categorical_dea` | Banker, Morey (1986) |
| Dual frontier | `dual_frontier` | Doyle, Green (1995) |

## Composite / post-DEA

| Model | Function | Reference |
|---|---|---|
| Benefit-of-the-Doubt composite indicator | `benefit_of_the_doubt` | Cherchye et al. (2007) |
| Tobit regression on efficiency | `pydeax.stats.tobit` | Hoff (2007) |
| OLS / Logit on efficiency | `pydeax.stats.{ols,logit}` | — |
| Hypothesis tests (RTS, group) | `pydeax.tests.{rts_test, group_test}` | Banker (1996); Kneip et al. (2016) |

---

For matched pairs (input vs output orientation, primal vs dual), check the `orientation=` and `form=` keyword arguments in each model. The full signatures are in the [API reference](api/index.md).
