"""Curated metadata for the built-in datasets."""

DATASET_META = {
    "charnes1978": {
        "full_name": "Charnes, Cooper & Rhodes (1978) original example",
        "n_dmus": 6, "n_inputs": 2, "n_outputs": 1,
        "year": 1978,
        "reference": "Charnes, A., Cooper, W. W., & Rhodes, E. (1978). "
                      "Measuring the efficiency of decision making units. "
                      "European Journal of Operational Research, 2(6), 429-444.",
        "description": "The original 6-DMU illustrative example from the seminal CCR paper. "
                        "Two inputs (capital, labour), one output. Useful for replicating "
                        "the founding paper's CCR results.",
        "suggested": "Inputs: x1_capital, x2_labour | Output: y1_output",
        "domain": "didactic",
    },
    "charnes1981": {
        "full_name": "Charnes, Cooper & Rhodes (1981) school programs",
        "n_dmus": 12, "n_inputs": 5, "n_outputs": 3,
        "year": 1981,
        "reference": "Charnes, A., Cooper, W. W., & Rhodes, E. (1981). "
                      "Evaluating program and managerial efficiency: An application of DEA "
                      "to program follow through. Management Science, 27(6), 668-697.",
        "description": "12 US school programs (6 PFT, 6 NFT). Five inputs, three outputs. "
                        "Classic dataset for testing radial / non-radial DEA models with a "
                        "categorical variable (group).",
        "suggested": "Inputs: x1..x5 | Outputs: y1..y3 | Non-discretionary: group",
        "domain": "education",
    },
    "banker1984": {
        "full_name": "Banker, Charnes & Cooper (1984) textbook example",
        "n_dmus": 10, "n_inputs": 1, "n_outputs": 1,
        "year": 1984,
        "reference": "Banker, R. D., Charnes, A., & Cooper, W. W. (1984). "
                      "Some models for estimating technical and scale inefficiencies in "
                      "data envelopment analysis. Management Science, 30(9), 1078-1092.",
        "description": "10 DMUs in a 1-input/1-output plane - the canonical illustration "
                        "for VRS vs CRS frontier comparison and RTS classification.",
        "suggested": "Input: x | Output: y",
        "domain": "didactic",
    },
    "sherman_gold_1985": {
        "full_name": "Sherman & Gold (1985) US bank branches",
        "n_dmus": 14, "n_inputs": 4, "n_outputs": 4,
        "year": 1985,
        "reference": "Sherman, H. D., & Gold, F. (1985). Bank branch operating efficiency: "
                      "Evaluation with data envelopment analysis. "
                      "Journal of Banking & Finance, 9(2), 297-315.",
        "description": "14 US savings & loan branches. The first DEA application to bank "
                        "branch efficiency; widely cited and used to validate new DEA models.",
        "suggested": "Inputs: x_FTE_tellers, x_FTE_other, x_floor_area, x_total_expense | "
                      "Outputs: y_loan_apps, y_account_changes, y_deposits, y_loans",
        "domain": "banking",
    },
    "hospitals": {
        "full_name": "Synthetic hospital efficiency dataset",
        "n_dmus": 16, "n_inputs": 2, "n_outputs": 2,
        "year": None,
        "reference": "(synthetic, generated for demonstration)",
        "description": "16 hospitals with 2 inputs (doctors, beds) and 2 outputs "
                        "(outpatients, inpatients). Suitable for healthcare DEA tutorials "
                        "and quick demonstration of all models.",
        "suggested": "Inputs: x_doctors, x_beds | Outputs: y_outpatients, y_inpatients",
        "domain": "healthcare",
    },
    "banks": {
        "full_name": "Synthetic 12-bank two-stage dataset",
        "n_dmus": 12, "n_inputs": 2, "n_outputs": 1,
        "year": None,
        "reference": "(synthetic, generated for demonstration)",
        "description": "12 banks structured for two-stage DEA analysis: deposits + labour "
                        "produce loans (intermediate), which produce revenue (output).",
        "suggested": "Inputs: x_deposits, x_labour | Intermediate: z_loans | Output: y_revenue",
        "domain": "banking (two-stage)",
    },
    "universities": {
        "full_name": "Synthetic university efficiency dataset",
        "n_dmus": 16, "n_inputs": 3, "n_outputs": 3,
        "year": None,
        "reference": "(synthetic, inspired by U-Multirank methodology)",
        "description": "16 universities with academic & admin staff and budget as inputs, "
                        "graduates, publications and grants as outputs.",
        "suggested": "Inputs: x_academic_staff, x_admin_staff, x_budget_meur | "
                      "Outputs: y_graduates, y_publications, y_grants_meur",
        "domain": "higher education",
    },
    "airlines": {
        "full_name": "Synthetic airline efficiency dataset",
        "n_dmus": 15, "n_inputs": 3, "n_outputs": 3,
        "year": None,
        "reference": "(synthetic, inspired by Sengupta 1995 setup)",
        "description": "15 airlines with pilots, aircraft and fuel as inputs, passengers, "
                        "revenue and freight as outputs.",
        "suggested": "Inputs: x_pilots, x_aircraft, x_fuel_kt | "
                      "Outputs: y_pax_millions, y_revenue_busd, y_freight_kt",
        "domain": "transportation",
    },
    "insurance": {
        "full_name": "Synthetic insurance company efficiency dataset",
        "n_dmus": 16, "n_inputs": 3, "n_outputs": 3,
        "year": None,
        "reference": "(synthetic, inspired by Mahajan 1991)",
        "description": "16 insurance companies; employees, branches and capital produce "
                        "premiums, investment income and policies.",
        "suggested": "Inputs: x_employees, x_branches, x_capital_meur | "
                      "Outputs: y_premiums_meur, y_invest_income_meur, y_policies_k",
        "domain": "insurance",
    },
    "electricity": {
        "full_name": "Synthetic electricity utility dataset (with undesirable CO2)",
        "n_dmus": 15, "n_inputs": 3, "n_outputs": 3,
        "year": None,
        "reference": "(synthetic, inspired by environmental DEA literature, "
                      "e.g. Seiford & Zhu 2002)",
        "description": "15 utilities. CO2 emissions are recorded as a separate output and "
                        "should be marked as Undesirable to use the Seiford-Zhu transformation.",
        "suggested": "Inputs: x_capital_meur, x_labour, x_fuel_kt | "
                      "Outputs: y_electricity_gwh, y_heat_tj | "
                      "Undesirable: y_co2_kt",
        "domain": "energy / environment",
    },
    "farms": {
        "full_name": "Synthetic farm efficiency dataset",
        "n_dmus": 16, "n_inputs": 4, "n_outputs": 3,
        "year": None,
        "reference": "(synthetic, inspired by FADN agricultural data)",
        "description": "16 farms. Land, labour, machinery and fertilizer produce crop, "
                        "livestock and revenue.",
        "suggested": "Inputs: x_land_ha, x_labour_hours, x_machinery_keur, x_fertilizer_t | "
                      "Outputs: y_crop_t, y_livestock_t, y_revenue_keur",
        "domain": "agriculture",
    },
    "panel_hospitals": {
        "full_name": "Panel hospitals (12 DMUs * 4 years)",
        "n_dmus": 12, "n_inputs": 2, "n_outputs": 2,
        "year": "2020-2023",
        "reference": "(synthetic, generated for panel-DEA demo)",
        "description": "Long-format dataset with a Time column. Use it to "
                        "test Malmquist productivity index, Window analysis "
                        "and Dynamic DEA. The same 12 hospitals are observed "
                        "over four consecutive years.",
        "suggested": "DMU: DMU | Time: Time | Inputs: x_doctors, x_beds | "
                      "Outputs: y_outpatients, y_inpatients",
        "domain": "healthcare (panel)",
    },
    "countries_eu": {
        "full_name": "EU 27 macro-efficiency dataset (2022 snapshot)",
        "n_dmus": 27, "n_inputs": 3, "n_outputs": 3,
        "year": 2022,
        "reference": "Curated from Eurostat & European Innovation Scoreboard 2022.",
        "description": "27 EU member states. Macroeconomic inputs (capital % GDP, labour "
                        "participation, R&D % GDP) and outputs (GDP per capita, exports % "
                        "GDP, innovation index). Includes a 'country' descriptor column.",
        "suggested": "Inputs: x_capital_pct_gdp, x_labour_pct_pop, x_rd_pct_gdp | "
                      "Outputs: y_gdp_per_capita_kusd, y_export_pct_gdp, y_innovation_index | "
                      "Non-discretionary: country",
        "domain": "macroeconomics",
    },
}


def get_dataset_info(name: str) -> dict:
    return DATASET_META.get(name, {
        "full_name": name, "description": "(no description available)",
        "reference": "", "suggested": "", "domain": "",
    })


__all__ = ["DATASET_META", "get_dataset_info"]
