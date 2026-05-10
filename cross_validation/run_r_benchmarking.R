# pydeax cross-validation against R's DEA packages.
#
# Runs the same models in **two independent R packages** so that the
# comparison is not just pydeax-vs-Benchmarking but Benchmarking-vs-deaR
# as well. If both R packages and pydeax all agree, the math is solid.
#
# Reproduces the same models as pydeax for every shipped dataset and
# writes one CSV per (dataset, model, RTS, orientation) combination that
# the Python compare script consumes. The two implementations should
# agree to ~1e-6 relative tolerance because they solve the same
# standard LP formulations.
#
# This script is meant to be run ONCE per pydeax release on a machine
# with R + Benchmarking installed; the resulting r_reference/*.csv files
# are committed to the repo so that everyday CI does not need R.
#
# Usage:
#   cd <pydeax repo root>
#   Rscript cross_validation/run_r_benchmarking.R
#
# Requirements:
#   install.packages(c("Benchmarking", "deaR"))
#
# References:
#   Bogetoft, P. & Otto, L. (2011). Benchmarking with DEA, SFA, and R.
#   Springer. ISBN 978-1-4419-7960-5.

suppressPackageStartupMessages(library(Benchmarking))
have_deaR <- requireNamespace("deaR", quietly = TRUE)
if (have_deaR) {
    suppressPackageStartupMessages(library(deaR))
} else {
    cat("NOTE: deaR not installed; skipping second-R-package cross-check.\n")
    cat("      install.packages('deaR') to enable it.\n\n")
}

out_dir <- "cross_validation/r_reference"
data_dir <- "src/pydeax/datasets/data"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("=== pydeax / Benchmarking cross-validation ===\n")
cat("R version:           ", R.version.string, "\n")
cat("Benchmarking version:", as.character(packageVersion("Benchmarking")), "\n")
cat("Output directory:    ", out_dir, "\n\n")

# ===========================================================================
# Helpers
# ===========================================================================

# Run dea() (radial / FDH) and write the efficiency vector
run_radial <- function(label, X, Y, RTS, ORIENTATION, dmu_names) {
    res <- dea(X, Y, RTS = RTS, ORIENTATION = ORIENTATION)
    df <- data.frame(DMU = dmu_names, efficiency = res$eff,
                     check.names = FALSE)
    out <- file.path(out_dir, paste0(label, "_R.csv"))
    write.csv(df, out, row.names = FALSE)
    cat(sprintf("  %-50s n=%2d  mean=%.4f  min=%.4f\n",
                label, length(res$eff), mean(res$eff), min(res$eff)))
}

# Run the same model in deaR for an independent second R cross-check.
# Writes <label>_R2.csv. Skipped silently if deaR isn't installed.
run_dear <- function(label, X, Y, RTS, ORIENTATION, dmu_names) {
    if (!have_deaR) return(invisible(NULL))
    # deaR expects a data frame with DMU names + inputs + outputs in
    # named columns; build it on the fly.
    in_cols  <- paste0("x", seq_len(ncol(X)))
    out_cols <- paste0("y", seq_len(ncol(Y)))
    df <- data.frame(DMU = dmu_names, X, Y, check.names = FALSE)
    colnames(df) <- c("DMU", in_cols, out_cols)
    deadat <- deaR::make_deadata(df, ni = ncol(X), no = ncol(Y),
                                  dmus = 1, inputs = 2:(1 + ncol(X)),
                                  outputs = (2 + ncol(X)):(1 + ncol(X) + ncol(Y)))
    rts_dear <- if (RTS == "crs") "crs" else if (RTS == "vrs") "vrs" else "fdh"
    ori_dear <- if (ORIENTATION == "in") "io" else "oo"
    res <- deaR::model_basic(deadat, orientation = ori_dear, rts = rts_dear)
    eff <- as.numeric(deaR::efficiencies(res))
    out <- file.path(out_dir, paste0(label, "_R2.csv"))
    write.csv(data.frame(DMU = dmu_names, efficiency = eff,
                          check.names = FALSE),
              out, row.names = FALSE)
    cat(sprintf("    deaR: %-40s n=%2d  mean=%.4f\n",
                label, length(eff), mean(eff)))
}

# Run sdea() = super-efficiency
run_super <- function(label, X, Y, RTS, ORIENTATION, dmu_names) {
    res <- sdea(X, Y, RTS = RTS, ORIENTATION = ORIENTATION)
    df <- data.frame(DMU = dmu_names, efficiency = res$eff,
                     check.names = FALSE)
    out <- file.path(out_dir, paste0(label, "_R.csv"))
    write.csv(df, out, row.names = FALSE)
    n_inf <- sum(!is.finite(res$eff))
    cat(sprintf("  %-50s n=%2d  mean(finite)=%.4f  inf=%d\n",
                label, length(res$eff),
                mean(res$eff[is.finite(res$eff)]), n_inf))
}

# Read a bundled CSV; returns list with X, Y matrices and DMU names.
load_dataset <- function(name, x_cols, y_cols) {
    df <- read.csv(file.path(data_dir, paste0(name, ".csv")),
                   check.names = FALSE)
    list(
        X     = as.matrix(df[, x_cols, drop = FALSE]),
        Y     = as.matrix(df[, y_cols, drop = FALSE]),
        names = as.character(df$DMU)
    )
}

# ===========================================================================
# Cross-section datasets and the models we cross-validate per dataset
# ===========================================================================

# A list-of-lists: name + the role spec from pydeax/verification/dataset_manifest.py
cases <- list(
    list(name = "charnes1978",
         x = c("x1_capital", "x2_labour"),
         y = "y1_output"),
    list(name = "charnes1981",
         x = c("x1", "x2", "x3", "x4", "x5"),
         y = c("y1", "y2", "y3")),
    list(name = "banker1984",
         x = "x", y = "y"),
    list(name = "sherman_gold_1985",
         x = c("x_FTE_tellers", "x_FTE_other",
                 "x_floor_area", "x_total_expense"),
         y = c("y_loan_apps", "y_account_changes",
                 "y_deposits",  "y_loans")),
    list(name = "hospitals",
         x = c("x_doctors", "x_beds"),
         y = c("y_outpatients", "y_inpatients")),
    list(name = "universities",
         x = c("x_academic_staff", "x_admin_staff", "x_budget_meur"),
         y = c("y_graduates", "y_publications", "y_grants_meur")),
    list(name = "airlines",
         x = c("x_pilots", "x_aircraft", "x_fuel_kt"),
         y = c("y_pax_millions", "y_revenue_busd", "y_freight_kt")),
    list(name = "insurance",
         x = c("x_employees", "x_branches", "x_capital_meur"),
         y = c("y_premiums_meur", "y_invest_income_meur",
                 "y_policies_k")),
    list(name = "farms",
         x = c("x_land_ha", "x_labour_hours",
                 "x_machinery_keur", "x_fertilizer_t"),
         y = c("y_crop_t