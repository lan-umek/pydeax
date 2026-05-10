"""
==========================================================================
pydeax — interaktivni demo za Spyder
==========================================================================

Skripta je razdeljena na celice z `# %%`. V Spyderju jih posamezno poženeš
s **Ctrl+Enter** (Run cell) ali **Shift+Enter** (Run cell and advance).
Vse rezultate izpisujemo v terminal in grafe v Plots tab.

Predpogoj:
    cd "A:\\OneDrive - Univerza v Ljubljani\\Claude Cowork projekti\\DEA\\DEA software"
    pip install -e ".[all,dev]"

Nato to skripto preprosto odpri v Spyderju in poženi celice po vrsti.
"""

# %% [0] uvozi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pydeax
from pydeax import (ccr, bcc, sbm, super_efficiency, cross_efficiency,
                    two_stage_relational, malmquist, fuzzy_alpha_cut,
                    simar_wilson_bootstrap, returns_to_scale)
from pydeax.datasets import (load_charnes1981, load_banker1984,
                             load_hospitals, load_banks, list_datasets)
from pydeax.viz import (plot_efficiency_bar, plot_efficiency_box,
                        plot_frontier_2d, plot_reference_set,
                        plot_slack_chart, plot_malmquist, dashboard)

print("pydeax verzija:", pydeax.__version__)
print("Razpoložljivi vgrajeni dataseti:", list_datasets())


# %% [1] Pogled na vgrajeni dataset
df = load_hospitals()
print("Število DMU (bolnišnic):", len(df))
df.head()


# %% [2] Najpreprostejša analiza: CCR (CRS) na bolnišnicah
X = df[["x_doctors", "x_beds"]].to_numpy(float)
Y = df[["y_outpatients", "y_inpatients"]].to_numpy(float)
names = df.index.tolist()

res_crs = ccr(X, Y, orientation="input",
              dmu_names=names,
              input_names=["doctors", "beds"],
              output_names=["outpatients", "inpatients"])

print(res_crs)
res_crs.to_frame().round(4)


# %% [3] Vizualizacija učinkovitosti
fig, ax = plt.subplots(figsize=(8, 6))
plot_efficiency_bar(res_crs, ax=ax, title="CCR — bolnišnice (input-orientacija)")
plt.show()


# %% [4] Reference set (peer matrix) za vsako neučinkovito DMU
fig, ax = plt.subplots(figsize=(9, 6))
plot_reference_set(res_crs, ax=ax)
plt.show()

# Peers ene konkretne DMU (najbolj neučinkovita)
worst = int(np.argmin(res_crs.efficiency))
print(f"\nNajmanj učinkovita: {names[worst]} (eff = {res_crs.efficiency[worst]:.4f})")
print("Peers (referenčni set):", res_crs.peers(worst))


# %% [5] Primerjava CRS vs VRS in klasifikacija RTS (returns-to-scale)
res_vrs = bcc(X, Y, orientation="input", dmu_names=names,
              input_names=["doctors", "beds"],
              output_names=["outpatients", "inpatients"])

# Funkcija, ki naredi celotno RTS klasifikacijo (CCR/BCC/scale eff./RTS)
rts_table = returns_to_scale(X, Y, orientation="input", dmu_names=names)
print(rts_table.round(4))

fig, ax = plt.subplots(figsize=(7, 5))
plot_efficiency_box([res_crs, res_vrs], labels=["CCR", "BCC"], ax=ax)
plt.show()


# %% [6] Slack chart — izboljšave za neučinkovito DMU
fig, ax = plt.subplots(figsize=(8, 4))
plot_slack_chart(res_crs, dmu=worst, ax=ax,
                 title=f"Slacks za {names[worst]} (radialna projekcija)")
plt.show()

# Tarčne (idealne) vrednosti vhodov in izhodov
print("\nTrenutni vhodi:", X[worst])
print("Tarčni  vhodi: ", res_crs.targets_input[worst].round(2))
print("Trenutni izhodi:", Y[worst])
print("Tarčni  izhodi: ", res_crs.targets_output[worst].round(2))


# %% [7] SBM (Slack-Based Measure) — neradialni model
res_sbm = sbm(X, Y, rts="vrs", orientation="non-oriented",
              dmu_names=names,
              input_names=["doctors", "beds"],
              output_names=["outpatients", "inpatients"])
res_sbm.to_frame().round(4)


# %% [8] Dashboard — vse skupaj na enem grafu
fig = dashboard(res_sbm, focus_dmu=worst,
                title="SBM — povzetek (bolnišnice)")
plt.show()


# %% [9] Super-efficiency in cross-efficiency rangiranje
res_se = super_efficiency(X, Y, orientation="input", dmu_names=names)
res_ce = cross_efficiency(X, Y, secondary="benevolent", dmu_names=names)

ranking = pd.DataFrame({
    "CCR":       res_crs.efficiency,
    "BCC":       res_vrs.efficiency,
    "Super-eff": res_se.efficiency,
    "Cross-eff": res_ce.efficiency,
}, index=names).round(4)
ranking.sort_values("Super-eff", ascending=False)


# %% [10] Two-stage DEA na bančnih podatkih (deposits, labour → loans → revenue)
df_b = load_banks()
Xb = df_b[["x_deposits", "x_labour"]].to_numpy(float)
Zb = df_b[["z_loans"]].to_numpy(float)
Yb = df_b[["y_revenue"]].to_numpy(float)

res_ts = two_stage_relational(Xb, Zb, Yb,
                              dmu_names=df_b.index.tolist(),
                              input_names=["deposits", "labour"],
                              intermediate_names=["loans"],
                              output_names=["revenue"])
print("Skupna učinkovitost:", res_ts.efficiency.round(4))
print("Stage 1 (deposits+labour → loans):", res_ts.extra["stage1_efficiency"].round(4))
print("Stage 2 (loans → revenue):       ", res_ts.extra["stage2_efficiency"].round(4))


# %% [11] Malmquist productivity index — sintetični panel 4 obdobij
rng = np.random.default_rng(42)
n_dmu = 8
T = 4
panel_x, panel_y = [], []
base_x = rng.uniform(2, 6, size=(n_dmu, 2))
base_y = rng.uniform(2, 6, size=(n_dmu, 1))
for t in range(T):
    panel_x.append(base_x * rng.uniform(0.92, 1.05, size=(n_dmu, 2)))
    panel_y.append(base_y * (1.04 ** t) * rng.uniform(0.95, 1.10, size=(n_dmu, 1)))

mres = malmquist(panel_x, panel_y,
                 dmu_names=[f"DMU{i+1}" for i in range(n_dmu)],
                 period_names=[f"{2020+t}-{2021+t}" for t in range(T - 1)])

print(mres.to_frame().round(3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
plot_malmquist(mres, kind="mi", ax=axes[0])
plot_malmquist(mres, kind="ec", ax=axes[1])
plot_malmquist(mres, kind="tc", ax=axes[2])
plt.tight_layout(); plt.show()


# %% [12] Fuzzy DEA — ±5% trikotna mehkost
Xf = np.stack([0.95 * X, X, 1.05 * X], axis=-1)
Yf = np.stack([0.95 * Y, Y, 1.05 * Y], axis=-1)
res_fz = fuzzy_alpha_cut(Xf, Yf, alpha=0.5, dmu_names=names)

fuzzy_df = pd.DataFrame({
    "lower": res_fz.extra["eff_lower"],
    "mid":   res_fz.efficiency,
    "upper": res_fz.extra["eff_upper"],
}, index=names).round(4)
fuzzy_df


# %% [13] Simar–Wilson bootstrap (pristranskost + interval zaupanja)
res_bs = simar_wilson_bootstrap(X, Y, B=300, ci=0.95,
                                random_state=0, dmu_names=names)
boot_df = pd.DataFrame({
    "theta":     res_bs.efficiency,
    "bias":      res_bs.extra["bias"],
    "bias_corr": res_bs.extra["bias_corrected"],
    "CI_low":    res_bs.extra["ci_lower"],
    "CI_high":   res_bs.extra["ci_upper"],
}, index=names).round(4)
boot_df


# %% [14] Lastni podatki — preprost primer
my_df = pd.DataFrame({
    "DMU":   ["A", "B", "C", "D", "E"],
    "x_zap": [10, 12, 8,  15, 9 ],   # input: število zaposlenih
    "x_str": [50, 55, 40, 70, 45],   # input: stroški
    "y_pri": [80, 85, 70, 95, 60],   # output: prihodki
    "y_zad": [4.2, 3.9, 4.5, 4.0, 3.5],  # output: zadovoljstvo
}).set_index("DMU")

X_my = my_df[["x_zap", "x_str"]].to_numpy(float)
Y_my = my_df[["y_pri", "y_zad"]].to_numpy(float)
res_my = bcc(X_my, Y_my, orientation="input",
             dmu_names=my_df.index.tolist(),
             input_names=["zaposleni", "stroški"],
             output_names=["prihodki", "zadovoljstvo"])

print(res_my.to_frame().round(4))
fig, ax = plt.subplots()
plot_efficiency_bar(res_my, ax=ax, title="Lastni podatki — BCC")
plt.show()


# %% [15] Izvoz rezultatov v Excel
out_path = "rezultati_dea.xlsx"
with pd.ExcelWriter(out_path) as wr:
    res_crs.to_frame().to_excel(wr, sheet_name="CCR")
    res_vrs.to_frame().to_excel(wr, sheet_name="BCC")
    rts_table.to_excel(wr, sheet_name="RTS", index=False)
    boot_df.to_excel(wr, sheet_name="Bootstrap")
print(f"Shranjeno v: {out_path}")
