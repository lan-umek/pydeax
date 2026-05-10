"""
06 — Pull data from Eurostat / World Bank, build a DEA pipeline.

This script needs network access at runtime.  It is a TEMPLATE; on first
run check the indicator codes against the live API.
"""

import pandas as pd
from pydeax import bcc
from pydeax.sources import fetch_worldbank, build_dea_input
from pydeax.viz import plot_efficiency_bar
import matplotlib.pyplot as plt


def main():
    countries = ["AUT", "BEL", "CZE", "DEU", "DNK", "ESP", "FIN", "FRA",
                 "HRV", "HUN", "IRL", "ITA", "NLD", "POL", "PRT", "ROU",
                 "SVK", "SVN", "SWE"]
    indicators = {
        "NY.GDP.MKTP.CD":      "output",   # GDP (current US$)
        "SE.XPD.TOTL.GD.ZS":   "input",    # Government education spending (% of GDP)
        "SH.XPD.CHEX.GD.ZS":   "input",    # Current health expenditure (% of GDP)
        "SL.TLF.TOTL.IN":      "input",    # Total labour force
    }

    pieces = []
    for code in indicators:
        df = fetch_worldbank(code, countries, year_from=2021, year_to=2021)
        pieces.append(df)
    long_df = pd.concat(pieces, ignore_index=True)
    print(long_df.head())

    pivot = build_dea_input(long_df,
                            dmu_col="country_code",
                            indicator_col="indicator",
                            value_col="value",
                            year=2021,
                            role=indicators)
    X = pivot["inputs"].dropna()
    Y = pivot["outputs"].loc[X.index].dropna()
    common = X.index.intersection(Y.index)
    X = X.loc[common]; Y = Y.loc[common]
    print(f"\nUsing {len(common)} countries:", common.tolist())

    res = bcc(X.to_numpy(float), Y.to_numpy(float),
              orientation="input",
              dmu_names=list(common),
              input_names=X.columns.tolist(),
              output_names=Y.columns.tolist())
    print(res.to_frame().sort_values("efficiency").round(4))
    ax = plot_efficiency_bar(res, title="Country efficiency (BCC, input-oriented)")
    plt.show()


if __name__ == "__main__":
    main()
