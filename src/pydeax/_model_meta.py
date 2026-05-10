"""Curated metadata for every DEA model exposed in the GUI / library."""

MODEL_META = {
    "CCR (CRS)": {
        "long_name": "Charnes-Cooper-Rhodes (constant returns to scale)",
        "year": 1978,
        "reference": "Charnes, A., Cooper, W. W., & Rhodes, E. (1978). "
                      "Measuring the efficiency of decision making units. EJOR, 2(6), 429-444.",
        "what":  "The seminal radial efficiency measure under constant returns to scale. "
                  "Each DMU's score is the smallest scale factor by which inputs can be "
                  "shrunk while keeping outputs >= observed (input-oriented).",
        "when_use":  "Use when the production technology is plausibly CRS, when scale is "
                      "not a concern, or as a baseline before adding scale flexibility.",
        "when_avoid": "Avoid if firms operate at very different sizes - the CRS assumption "
                       "may unfairly penalise smaller / larger DMUs. Use BCC instead.",
        "needs": "Inputs (>=1), Outputs (>=1), all > 0.",
    },
    "BCC (VRS)": {
        "long_name": "Banker-Charnes-Cooper (variable returns to scale)",
        "year": 1984,
        "reference": "Banker, R. D., Charnes, A., & Cooper, W. W. (1984). Management "
                      "Science, 30(9), 1078-1092.",
        "what":  "Radial efficiency under variable returns to scale (sum of lambda = 1). "
                  "Reveals pure technical efficiency separately from scale efficiency. "
                  "RTS classification (CRS, IRS, DRS) is reported.",
        "when_use":  "Use when DMU sizes vary substantially or when scale effects matter "
                      "(public sector, healthcare, education). Standard 'workhorse' VRS model.",
        "when_avoid": "Avoid for very small samples (n < 2 * (m + s)) - VRS is data-hungry.",
        "needs": "Inputs (>=1), Outputs (>=1), all > 0.",
    },
    "NIRS": {
        "long_name": "Non-Increasing Returns to Scale",
        "year": 1984,
        "reference": "Fare, R. & Grosskopf, S. (1985). Management Science 31, 124-126.",
        "what":  "Frontier under sum of lambda <= 1 - allows DRS but not IRS.",
        "when_use":  "Use jointly with BCC and CCR for the Banker-Thrall RTS test.",
        "when_avoid": "Rarely used standalone.",
        "needs": "Inputs, Outputs.",
    },
    "NDRS": {
        "long_name": "Non-Decreasing Returns to Scale",
        "year": 1984,
        "reference": "Fare, R. & Grosskopf, S. (1985).",
        "what":  "Frontier under sum of lambda >= 1 - allows IRS but not DRS.",
        "when_use":  "RTS diagnostics together with NIRS / BCC.",
        "when_avoid": "Rarely used standalone.",
        "needs": "Inputs, Outputs.",
    },
    "FDH": {
        "long_name": "Free Disposal Hull (Deprins-Simar-Tulkens)",
        "year": 1984,
        "reference": "Deprins, D., Simar, L., & Tulkens, H. (1984). The Performance of Public "
                      "Enterprises (pp. 243-267). North-Holland.",
        "what":  "Drops the convexity assumption - the frontier is a step function "
                  "of dominating DMUs only.",
        "when_use":  "When convex combinations are not economically meaningful (indivisible "
                      "technologies). Always >= CCR/BCC scores.",
        "when_avoid": "Don't use as the only model - it discriminates poorly (many DMUs end up "
                       "100% efficient).",
        "needs": "Inputs, Outputs.",
    },
    "Additive": {
        "long_name": "Additive DEA (Charnes et al.)",
        "year": 1985,
        "reference": "Charnes, A., Cooper, W. W., Golany, B., Seiford, L., & Stutz, J. (1985). "
                      "Foundations of data envelopment analysis. Journal of Econometrics, 30(1-2), 91-107.",
        "what":  "Maximises the L1 sum of all input + output slacks. A DMU is efficient "
                  "iff all slacks are zero. Non-oriented and translation-invariant under VRS.",
        "when_use":  "When you want to identify ALL inefficiency (not just radial), or "
                      "when data contain zeros / negative values (with appropriate weights).",
        "when_avoid": "Score is not [0, 1] bounded - harder to interpret cross-paper.",
        "needs": "Inputs, Outputs.",
    },
    "SBM (CRS)": {
        "long_name": "Slacks-Based Measure (CRS) - Tone",
        "year": 2001,
        "reference": "Tone, K. (2001). EJOR, 130(3), 498-509.",
        "what":  "Unit-invariant non-radial measure that fully accounts for slacks. "
                  "Score in [0, 1]; SBM = 1 iff DMU is fully efficient (all slacks zero).",
        "when_use":  "Modern preferred non-radial efficiency measure - good when both "
                      "radial and slack inefficiencies matter.",
        "when_avoid": "Requires positive data; non-linear (solved via Charnes-Cooper).",
        "needs": "Inputs, Outputs (all > 0).",
    },
    "SBM (VRS)": {
        "long_name": "Slacks-Based Measure (VRS) - Tone",
        "year": 2001, "reference": "Tone, K. (2001).",
        "what":  "Same as SBM (CRS) but with the convexity constraint sum lambda = 1.",
        "when_use":  "When VRS is appropriate AND non-radial inefficiency matters.",
        "when_avoid": "See SBM (CRS).",
        "needs": "Inputs, Outputs (positive).",
    },
    "DDF": {
        "long_name": "Directional Distance Function (Chambers-Chung-Fare)",
        "year": 1996,
        "reference": "Chambers, R. G., Chung, Y., & Fare, R. (1996). Benefit and "
                      "distance functions. Journal of Economic Theory, 70(2), 407-419.",
        "what":  "Generalises radial measures by choosing an arbitrary direction in "
                  "input/output space; particularly natural for undesirable outputs.",
        "when_use":  "Environmental / pollution applications, custom 'improvement direction'.",
        "when_avoid": "Default direction can mask which input/output drives inefficiency.",
        "needs": "Inputs, Outputs, optional direction vector.",
    },
    "Super-efficiency CRS": {
        "long_name": "Andersen-Petersen super-efficiency",
        "year": 1993,
        "reference": "Andersen, P., & Petersen, N. C. (1993). A procedure for ranking "
                      "efficient units in DEA. Management Science, 39(10), 1261-1264.",
        "what":  "Removes each DMU from its own reference set; efficient DMUs receive a "
                  "score >= 1 enabling unique ranking.",
        "when_use":  "When you must rank multiple efficient DMUs (e.g. award best-in-class).",
        "when_avoid": "Can be infeasible under VRS for some DMUs - use the input-oriented "
                       "version cautiously.",
        "needs": "Inputs, Outputs.",
    },
    "Cross-efficiency": {
        "long_name": "Cross-efficiency (Sexton-Silkman-Hogan)",
        "year": 1986,
        "reference": "Sexton, T. R., Silkman, R. H., & Hogan, A. J. (1986). "
                      "New Directions for Program Evaluation, 1986(32), 73-105.",
        "what":  "Each DMU is scored using the optimal weights of EVERY OTHER DMU; the "
                  "average is its 'peer-reviewed' efficiency.",
        "when_use":  "When you want a robust ranking that respects peer judgement; "
                      "common in benchmarking competitions and award schemes.",
        "when_avoid": "Sensitive to alternative optima - choose 'benevolent' or 'aggressive' "
                       "secondary objective deliberately.",
        "needs": "Inputs, Outputs.",
    },
    "Two-stage (Kao-Hwang)": {
        "long_name": "Two-stage relational DEA (Kao-Hwang)",
        "year": 2008,
        "reference": "Kao, C., & Hwang, S.-N. (2008). Efficiency decomposition in "
                      "two-stage data envelopment analysis. EJOR, 185(1), 418-429.",
        "what":  "Decomposes overall efficiency into stage 1 (inputs -> intermediates) "
                  "and stage 2 (intermediates -> outputs); overall = product of stage scores.",
        "when_use":  "When the production process has a natural intermediate variable "
                      "(loans in banks, RD in firms, etc.).",
        "when_avoid": "If there are no genuine intermediates, use a standard model.",
        "needs": "Inputs, Intermediates, Outputs.",
    },
    "Three-stage (Fried)": {
        "long_name": "Three-stage DEA (Fried-Lovell-Schmidt-Yaisawarng)",
        "year": 2002,
        "reference": "Fried, H. O., Lovell, C. A. K., Schmidt, S. S., & Yaisawarng, S. "
                      "(2002). Accounting for environmental effects and statistical noise "
                      "in DEA. Journal of Productivity Analysis, 17(1-2), 157-174.",
        "what":  "Removes environmental & noise effects from stage-1 slacks via SFA, "
                  "then re-runs DEA on adjusted inputs.",
        "when_use":  "When DMUs operate in heterogeneous environments and you want to "
                      "isolate manager-controlled efficiency.",
        "when_avoid": "Sensitive to SFA model specification; needs reasonable n.",
        "needs": "Inputs, Outputs, environmental variables (as Intermediates in GUI).",
    },
    "Fuzzy alpha-cut": {
        "long_name": "Kao-Liu fuzzy DEA (alpha-cut method)",
        "year": 2000,
        "reference": "Kao, C., & Liu, S.-T. (2000). Fuzzy efficiency measures in DEA. "
                      "Fuzzy Sets and Systems, 113(3), 427-437.",
        "what":  "Treats input/output values as triangular fuzzy numbers and reports a "
                  "[lower, upper] efficiency interval at the chosen alpha-cut level.",
        "when_use":  "When measurement is imprecise (survey data, expert judgement).",
        "when_avoid": "If data are precise, fuzzy DEA adds complexity without insight.",
        "needs": "Inputs, Outputs (auto-fuzzified +/- 5%) and an alpha in [0, 1].",
    },

    "Malmquist (panel)": {
        "long_name": "Malmquist productivity index (panel)",
        "year": 1992,
        "reference": "Fare, R., Grosskopf, S., Lindgren, B., & Roos, P. (1992). "
                      "Productivity changes in Swedish pharmacies: A non-parametric "
                      "Malmquist approach. Journal of Productivity Analysis, 3(1-2), 85-101.",
        "what":  "For consecutive period pairs (t, t+1) computes the Malmquist productivity "
                  "index MI = sqrt( D^t(t+1)/D^t(t) * D^t+1(t+1)/D^t+1(t) ) and decomposes "
                  "it into efficiency change (EC) and technical change (TC). Under VRS also "
                  "PEC and SEC.",
        "when_use":  "When you have panel data (multiple time periods) and want to track "
                      "productivity change over time.",
        "when_avoid": "If only one period is available, use radial DEA instead.",
        "needs": "Panel data: a Time column + DMU column + Inputs + Outputs.",
    },
    "Window analysis (panel)": {
        "long_name": "Window DEA (Charnes-Clark-Cooper-Golany)",
        "year": 1985,
        "reference": "Charnes, A., Clark, C. T., Cooper, W. W., & Golany, B. (1985). "
                      "A developmental study of data envelopment analysis in measuring "
                      "the efficiency of maintenance units. Annals of OR 2(1), 95-112.",
        "what":  "Slides a window of W consecutive periods across the panel and runs a "
                  "pooled DEA inside each window. Each DMU appears multiple times - useful "
                  "for studying stability of efficiency.",
        "when_use":  "Panel data when you want a SMOOTH efficiency trajectory rather than a "
                      "single-shot productivity index.",
        "when_avoid": "When sample is too small (each window must have enough DMUs).",
        "needs": "Panel data: Time + DMU + Inputs + Outputs; choose a window size W.",
    },
    "Dynamic DEA (panel)": {
        "long_name": "Dynamic DEA (Tone-Tsutsui)",
        "year": 2010,
        "reference": "Tone, K., & Tsutsui, M. (2010). Dynamic DEA: A slacks-based measure "
                      "approach. Omega, 38(3-4), 145-156.",
        "what":  "Treats the entire panel as a single LP per DMU, with carry-over "
                  "variables linking consecutive periods. The first column of intermediates "
                  "is interpreted as the carry-over variable.",
        "when_use":  "When some quantity (capital stock, work-in-progress, inventory) carries "
                      "over from one period to the next.",
        "when_avoid": "If there is no carry-over - use Malmquist instead.",
        "needs": "Panel data: Time + DMU + Inputs + Outputs + Intermediates (carry-over).",
    },
    "Simar-Wilson bootstrap": {
        "long_name": "Simar-Wilson smoothed bootstrap",
        "year": 1998,
        "reference": "Simar, L., & Wilson, P. W. (1998). Sensitivity analysis of efficiency "
                      "scores: How to bootstrap in nonparametric frontier models. "
                      "Management Science, 44(1), 49-61.",
        "what":  "Resamples a smoothed reflected distribution of efficiency scores, "
                  "computes bias-corrected scores and confidence intervals.",
        "when_use":  "Whenever you need rigorous statistical inference on DEA scores.",
        "when_avoid": "Computationally intensive (B times n LPs); for very large samples "
                       "consider subsampling.",
        "needs": "Inputs, Outputs, # bootstrap replicates B (>= 1000 in practice).",
    },
    "Super-SBM": {
        "long_name": "Super-efficiency Slacks-Based Measure",
        "year": 2002,
        "reference": "Tone, K. (2002). EJOR 143, 32-41.",
        "what":  "SBM where the DMU under evaluation is removed from the reference set; "
                  "previously-efficient DMUs receive scores >= 1 and can be ranked.",
        "when_use":  "When you need to rank the efficient DMUs, not just classify them.",
        "when_avoid": "Can be infeasible when a DMU strictly dominates all peers; "
                       "the GUI flags those rows.",
        "needs": "Strictly positive inputs / outputs.",
    },
    "Game cross-efficiency": {
        "long_name": "Game cross-efficiency (Liang-Wu-Cook-Zhu Nash equilibrium)",
        "year": 2008,
        "reference": "Liang, L., Wu, J., Cook, W. D., & Zhu, J. (2008). OR 56, 1278-1288.",
        "what":  "Iterative cross-efficiency that solves the Nash equilibrium: "
                  "no DMU can improve its score by switching weights without "
                  "lowering at least one peer's achieved score.",
        "when_use":  "When standard cross-efficiency gives many tied or unstable scores.",
        "when_avoid": "Slow on large n (n^2 LPs per iteration).",
        "needs": "Inputs, Outputs.",
    },
    "CSW (aggregate)": {
        "long_name": "Common Set of Weights - aggregate (Liu-Peng 2008)",
        "year": 2008,
        "reference": "Liu, F. F., & Peng, H. H. (2008). C&OR 35, 1624-1637.",
        "what":  "Single LP that finds one (u, v) weight vector for ALL DMUs by "
                  "maximising the aggregate efficiency. Eliminates the 'each DMU "
                  "picks its own weights' criticism of standard DEA.",
        "when_use":  "When fair, comparable ranking matters more than self-best scoring.",
        "when_avoid": "If you specifically need each DMU's weights free.",
        "needs": "Inputs, Outputs.",
    },
    "CSW (maxmin)": {
        "long_name": "Common Set of Weights - max-min (Roll-Cook-Golany 1991)",
        "year": 1991,
        "reference": "Roll, Y., Cook, W. D., & Golany, B. (1991). IIE Trans 23, 2-9.",
        "what":  "Common weights that maximise the SMALLEST DMU efficiency. "
                  "Solved by bisection on alpha.",
        "when_use":  "When you want a guarantee that no DMU is unfairly low under "
                      "common weights.",
        "when_avoid": "Slower than CSW-aggregate (multiple feasibility LPs).",
        "needs": "Inputs, Outputs.",
    },
    "Order-m (robust)": {
        "long_name": "Order-m partial frontier (Cazals-Florens-Simar 2002)",
        "year": 2002,
        "reference": "Cazals, C., Florens, J.-P., & Simar, L. (2002). J. Econom. 106, 1-25.",
        "what":  "Robust frontier estimator: B random subsamples of m peers each, "
                  "average the FDH efficiency. As m -> infinity converges to FDH; "
                  "for finite m, outliers do not dominate.",
        "when_use":  "When the data may contain outliers or measurement noise.",
        "when_avoid": "When you want the strict (envelope) frontier.",
        "needs": "Inputs, Outputs.",
    },
    "Order-alpha (robust)": {
        "long_name": "Order-alpha quantile frontier (Daouia-Simar 2007)",
        "year": 2007,
        "reference": "Daouia, A., & Simar, L. (2007). J. Econom. 140, 375-400.",
        "what":  "(1 - alpha) quantile of peer efficiency ratios. alpha = 1 reproduces "
                  "FDH; smaller alpha trims the tail and gives a robust frontier.",
        "when_use":  "Robust alternative to FDH. alpha in [0.9, 0.99] is common.",
        "when_avoid": "When the tail observations carry real information.",
        "needs": "Inputs, Outputs.",
    },
    "RDM (negative data)": {
        "long_name": "Range Directional Measure (Portela-Thanassoulis-Simpson 2004)",
        "year": 2004,
        "reference": "Portela, M. C. A. S., Thanassoulis, E., & Simpson, G. (2004). "
                      "JORS 55, 1111-1121.",
        "what":  "Directional distance measure with the direction vector set to "
                  "(R^-, R^+) = ranges of inputs / outputs. Naturally handles "
                  "negative values without translation.",
        "when_use":  "When inputs or outputs can be negative (deficits, growth rates, "
                      "BoP balances). Default for negative-data DEA.",
        "when_avoid": "Strictly positive data: standard CCR/BCC are simpler.",
        "needs": "Inputs and Outputs (positive or negative).",
    },
    "Modified SBM (negative data)": {
        "long_name": "Modified SBM (Sharp-Liu-Meng 2007)",
        "year": 2007,
        "reference": "Sharp, J. A., Liu, W., & Meng, W. (2007). JORS 58, 1672-1677.",
        "what":  "SBM where the divisor x_io / y_ro is replaced by ranges, removing "
                  "the positivity requirement. Returns score in (0, 1].",
        "when_use":  "Negative-data alternative to RDM with non-radial slack structure.",
        "when_avoid": "Strictly positive data: standard SBM is simpler.",
        "needs": "Inputs and Outputs (positive or negative).",
    },
    "Hicks-Moorsteen (panel)": {
        "long_name": "Hicks-Moorsteen TFP index (Bjurek 1996)",
        "year": 1996,
        "reference": "Bjurek, H. (1996). Scand. J. Economics 98, 303-313.",
        "what":  "Multiplicatively-complete productivity index: HM = HM_O / HM_I. "
                  "Does not require CRS - usable with VRS technology.",
        "when_use":  "Panel data with VRS technology where Malmquist's CRS bias matters.",
        "when_avoid": "Single-period analysis.",
        "needs": "Time role, panel inputs and outputs.",
    },
    "Fare-Primont TFP (panel)": {
        "long_name": "Fare-Primont metafrontier TFP (O'Donnell 2008, simplified)",
        "year": 2008,
        "reference": "O'Donnell, C. J. (2008). DPIN: A Program for Decomposing "
                      "Productivity Index Numbers. CEPA WP.",
        "what":  "TFP measured against the pooled metafrontier of all periods. "
                  "Higher score = closer to the best technology of any period.",
        "when_use":  "Cross-period TFP comparison without choosing a specific reference.",
        "when_avoid": "When you specifically need within-period scores.",
        "needs": "Time role, panel inputs and outputs.",
    },
    "Dynamic SBM (panel)": {
        "long_name": "Dynamic SBM with carry-over (Tone-Tsutsui 2010)",
        "year": 2010,
        "reference": "Tone, K., & Tsutsui, M. (2010). Omega 38, 145-156.",
        "what":  "Single LP across all periods; carry-over variable links period t and "
                  "t+1 (capital stock, debt, pollution). Returns one efficiency per DMU.",
        "when_use":  "When inter-period links matter (capital, intangibles).",
        "when_avoid": "When periods are truly independent.",
        "needs": "Time role, panel inputs/outputs, and an Intermediate column "
                  "(used as the carry-over).",
    },
}


def get_model_info(name: str) -> dict:
    return MODEL_META.get(name, {
        "long_name": name, "year": None,
        "reference": "", "what": "(no description)",
        "when_use": "", "when_avoid": "", "needs": "",
    })


__all__ = ["MODEL_META", "get_model_info"]
