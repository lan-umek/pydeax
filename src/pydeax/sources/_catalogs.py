"""Curated, hierarchical catalogs of indicators / tables for each data source.

Every catalog returns a pandas DataFrame with columns:
    theme, code, description, sign

The ``sign`` annotation tells DEA users whether the indicator is safe for
classical models (``"positive"`` = strictly > 0 in practice;
``"nonneg"`` = >= 0; ``"signed"`` = can be negative). Use models such as
:func:`pydeax.rdm` or :func:`pydeax.modified_sbm` for ``"signed"`` columns.
"""
from __future__ import annotations
import pandas as pd


# ---------------------------------------------------------------------------
# EUROSTAT
# ---------------------------------------------------------------------------
_EUROSTAT_ROWS = [
    # (theme, code, description, sign)
    ("Economy / National accounts", "nama_10_gdp",      "GDP and main components (output, expenditure, income)", "positive"),
    ("Economy / National accounts", "namq_10_gdp",    "GDP and main components - quarterly", "positive"),
    ("Economy / National accounts", "nama_10_a10",      "Gross value added by 10 NACE branches", "positive"),
    ("Economy / National accounts", "nama_10_a64",      "Gross value added by 64 NACE divisions", "positive"),
    ("Economy / National accounts", "nama_10_pe",       "Population & employment in national accounts", "positive"),
    ("Economy / National accounts", "nama_10_lp_ulc",   "Labour productivity and unit labour costs", "signed"),
    ("Economy / National accounts", "nama_10_an6",      "Cross-classification of fixed assets by industry", "positive"),
    ("Economy / National accounts", "nama_10r_2gdp",    "Regional GDP at NUTS 2", "positive"),
    ("Economy / National accounts", "nama_10r_3gdp",    "Regional GDP at NUTS 3", "positive"),
    ("Economy / National accounts", "nasa_10_f_bs",     "Financial balance sheets - annual", "signed"),
    ("Economy / National accounts", "nasq_10_nf_tr",    "Non-financial transactions - quarterly", "signed"),
    ("Economy / Government",        "gov_10dd_edpt1",   "Government deficit/surplus and debt - EDP notification", "signed"),
    ("Economy / Government",        "gov_10a_main",     "Government revenue, expenditure & main aggregates", "signed"),
    ("Economy / Government",        "gov_10a_taxag",    "Main national accounts tax aggregates", "positive"),
    ("Economy / Government",        "gov_10a_exp",      "General government expenditure by function (COFOG)", "positive"),
    ("Economy / Prices",            "prc_hicp_manr",    "HICP - monthly indices, annual rate of change", "signed"),
    ("Economy / Prices",            "prc_hicp_aind",    "HICP - annual data", "positive"),
    ("Economy / Prices",            "prc_hpi_q",        "House price index - quarterly", "positive"),
    ("Economy / Prices",            "prc_hicp_midx",    "HICP - monthly indices", "positive"),
    ("Economy / External",          "bop_c6_q",         "Balance of payments - quarterly", "signed"),
    ("Economy / External",          "bop_c6_a",         "Balance of payments - annual", "signed"),
    ("Economy / External",          "bop_fdi6_pos",     "Foreign direct investment positions", "signed"),
    ("Economy / External",          "ert_bil_eur_a",    "Bilateral exchange rates - annual averages", "positive"),
    ("Economy / Money & finance",   "irt_lt_mcby_d",    "Long-term interest rates - daily", "signed"),
    ("Economy / Money & finance",   "irt_h_mr3_m",      "Money market interest rates - 3-month", "signed"),
    ("Population / Demography",     "demo_pjan",        "Population on 1 January by age and sex", "positive"),
    ("Population / Demography",     "demo_gind",        "Demographic balance and crude rates", "signed"),
    ("Population / Demography",     "demo_mlexpec",     "Life expectancy by age and sex", "positive"),
    ("Population / Demography",     "demo_fasec",       "Fertility indicators", "nonneg"),
    ("Population / Demography",     "demo_minfind",     "Infant mortality", "nonneg"),
    ("Population / Demography",     "migr_pop1ctz",     "Population by citizenship", "nonneg"),
    ("Population / Demography",     "demo_r_d2jan",     "Population at NUTS 3", "positive"),
    ("Population / Income & poverty","ilc_li02",        "At-risk-of-poverty rate by poverty threshold", "nonneg"),
    ("Population / Income & poverty","ilc_di04",        "Mean and median income", "nonneg"),
    ("Population / Income & poverty","ilc_mddd11",      "Severe material deprivation rate", "nonneg"),
    ("Population / Income & poverty","ilc_peps01n",     "People at risk of poverty or social exclusion", "nonneg"),
    ("Population / Income & poverty","ilc_di12",        "Gini coefficient of equivalised disposable income", "nonneg"),
    ("Population / Labour",         "lfsi_emp_a",       "Employment - annual main indicators", "nonneg"),
    ("Population / Labour",         "lfsi_emp_q",       "Employment - quarterly main indicators", "nonneg"),
    ("Population / Labour",         "lfsa_ergan",       "Employment by educational attainment", "nonneg"),
    ("Population / Labour",         "lfsa_egan",        "Employment by sex and age", "nonneg"),
    ("Population / Labour",         "une_rt_a",         "Unemployment rate - annual", "nonneg"),
    ("Population / Labour",         "une_rt_m",         "Unemployment rate - monthly", "nonneg"),
    ("Population / Labour",         "lfst_r_lfu3rt",    "Regional unemployment rates", "nonneg"),
    ("Population / Labour",         "lc_an_costh",      "Annual labour cost levels by NACE", "positive"),
    ("Population / Education",      "educ_uoe_enrt01",  "Pupils & students by education level", "nonneg"),
    ("Population / Education",      "educ_uoe_enrt02",  "Tertiary education students by field", "nonneg"),
    ("Population / Education",      "educ_uoe_fini01",  "Public expenditure on education", "positive"),
    ("Population / Education",      "educ_uoe_fine06",  "Education financial aid to students", "nonneg"),
    ("Population / Education",      "edat_lfse_03",     "Population by educational attainment level", "nonneg"),
    ("Population / Education",      "trng_lfse_01",     "Adult learning participation", "nonneg"),
    ("Population / Health",         "hlth_co_disch2",   "Hospital discharges by diagnosis", "nonneg"),
    ("Population / Health",         "hlth_rs_bds",      "Hospital beds by hospital category", "nonneg"),
    ("Population / Health",         "hlth_rs_prsns",    "Health personnel - physicians, nurses", "nonneg"),
    ("Population / Health",         "hlth_silc_01",     "Self-perceived health", "nonneg"),
    ("Population / Health",         "hlth_dh030",       "Healthcare expenditure by financing scheme", "nonneg"),
    ("Population / Health",         "hlth_sha11_hf",    "Healthcare expenditure (SHA 2011)", "nonneg"),
    ("Industry & services / SBS",   "sbs_na_sca_r2",    "Structural business statistics - SBS by NACE", "nonneg"),
    ("Industry & services / SBS",   "sbs_sc_sca_r2",    "SBS - sectoral aggregates", "nonneg"),
    ("Industry & services / SBS",   "sbs_na_ind_r2",    "SBS - industry / construction", "nonneg"),
    ("Industry & services / Trade", "ext_lt_intratrd",  "Intra-EU trade - long-term", "nonneg"),
    ("Industry & services / Trade", "ext_st_eu27_2020sitc","Trade EU27 by SITC", "nonneg"),
    ("Industry & services / Trade", "ext_lt_maineu",    "Trade - main partners", "nonneg"),
    ("Industry & services / STS",   "sts_inpr_a",       "Industrial production index - annual", "positive"),
    ("Industry & services / STS",   "sts_inpr_m",       "Industrial production index - monthly", "positive"),
    ("Industry & services / STS",   "sts_intvgr_m",     "Industrial turnover - monthly", "positive"),
    ("Industry & services / STS",   "sts_copr_a",       "Construction production - annual", "positive"),
    ("Agriculture",                 "apro_cpsh1",       "Crop production by area, yield, harvest", "nonneg"),
    ("Agriculture",                 "apro_mt_lspig",    "Livestock - pigs", "nonneg"),
    ("Agriculture",                 "apro_mt_lscatl",   "Livestock - cattle", "nonneg"),
    ("Agriculture",                 "apro_mt_lssheep",  "Livestock - sheep", "nonneg"),
    ("Agriculture",                 "ef_lus_main",      "Farm structure - land use", "nonneg"),
    ("Agriculture",                 "ef_lsk_main",      "Farm structure - livestock", "nonneg"),
    ("Agriculture",                 "aact_eaa01",       "Economic accounts for agriculture - values", "signed"),
    ("Environment & energy",        "env_air_emis",     "Air emissions accounts (NAMEA)", "signed"),
    ("Environment & energy",        "env_air_gge",      "Greenhouse gas emissions by source sector", "signed"),
    ("Environment & energy",        "env_wat_abs",      "Water abstraction by source", "nonneg"),
    ("Environment & energy",        "env_waselv",       "Generation of waste by economic activity", "nonneg"),
    ("Environment & energy",        "env_wastrt",       "Treatment of waste", "nonneg"),
    ("Environment & energy",        "nrg_bal_c",        "Complete energy balances", "signed"),
    ("Environment & energy",        "nrg_pc_204",       "Electricity prices for household consumers", "positive"),
    ("Environment & energy",        "nrg_pc_205",       "Gas prices for household consumers", "positive"),
    ("Environment & energy",        "nrg_ind_pehcf",    "Primary energy consumption", "positive"),
    ("Environment & energy",        "nrg_ind_share",    "Share of energy from renewable sources", "nonneg"),
    ("Transport",                   "road_eqr_carmot",  "Passenger cars by motor energy", "nonneg"),
    ("Transport",                   "road_pa_buscoa",   "Road passenger transport by buses & coaches", "nonneg"),
    ("Transport",                   "avia_paoa",        "Air passenger transport", "nonneg"),
    ("Transport",                   "rail_pa_total",    "Rail passenger transport", "nonneg"),
    ("Transport",                   "mar_pa_aa",        "Maritime passenger transport", "nonneg"),
    ("Transport",                   "tran_hv_psmod",    "Modal split of passenger transport", "nonneg"),
    ("Science & technology",        "rd_e_gerdtot",     "Total intramural R&D expenditure (GERD)", "nonneg"),
    ("Science & technology",        "rd_p_persqual",    "R&D personnel by qualification", "nonneg"),
    ("Science & technology",        "pat_ep_total",     "European patent applications", "nonneg"),
    ("Science & technology / ICT",  "isoc_e_dii",       "Digital intensity index of enterprises", "nonneg"),
    ("Science & technology / ICT",  "isoc_ci_in_h",     "Internet use by individuals", "nonneg"),
    ("Science & technology / ICT",  "isoc_bde15dec",    "Enterprises with broadband", "nonneg"),
    ("Tourism",                     "tour_occ_arnat",   "Arrivals at tourist accommodation by country", "nonneg"),
    ("Tourism",                     "tour_occ_ninraw",  "Nights spent at tourist accommodation", "nonneg"),
    ("Regional & urban",            "urb_lpop1",        "Urban audit - population", "positive"),
    ("Regional & urban",            "edat_lfse_04",     "Population by educational attainment - regional", "nonneg"),
]


def eurostat_table_index() -> pd.DataFrame:
    """Curated, hierarchically organised index of common Eurostat tables."""
    return pd.DataFrame(_EUROSTAT_ROWS,
                          columns=["theme", "code", "description", "sign"])


# ---------------------------------------------------------------------------
# IMF (WEO + IFS)
# ---------------------------------------------------------------------------
_IMF_ROWS = [
    ("Real sector", "NGDP",        "GDP, current prices (national currency, billions)", "positive"),
    ("Real sector", "NGDPD",       "GDP, current prices (US$ billions)", "positive"),
    ("Real sector", "NGDP_R",      "GDP, constant prices (national currency)", "positive"),
    ("Real sector", "NGDP_RPCH",   "GDP, real growth rate (% change)", "signed"),
    ("Real sector", "NGDPDPC",     "GDP per capita (current US$)", "positive"),
    ("Real sector", "NGDPRPC",     "GDP per capita, constant prices (national)", "positive"),
    ("Real sector", "NGDPRPPPPC",  "GDP per capita, constant prices PPP (intl. $)", "positive"),
    ("Real sector", "PPPGDP",      "GDP based on PPP (current intl. $)", "positive"),
    ("Real sector", "PPPSH",       "GDP share of world (% PPP)", "nonneg"),
    ("Real sector", "PPPPC",       "GDP per capita PPP (current intl. $)", "positive"),
    ("Real sector", "NGSD_NGDP",   "Gross national savings (% of GDP)", "nonneg"),
    ("Real sector", "NID_NGDP",    "Total investment (% of GDP)", "nonneg"),
    ("Inflation",   "PCPI",        "Consumer prices, index (avg., 2010=100)", "positive"),
    ("Inflation",   "PCPIPCH",     "Inflation, average consumer prices (% change)", "signed"),
    ("Inflation",   "PCPIE",       "CPI, end of period", "positive"),
    ("Inflation",   "PCPIEPCH",    "Inflation, end of period (% change)", "signed"),
    ("Government",  "GGR_NGDP",    "General govt revenue (% of GDP)", "nonneg"),
    ("Government",  "GGX_NGDP",    "General govt total expenditure (% of GDP)", "nonneg"),
    ("Government",  "GGXCNL_NGDP", "General govt net lending/borrowing (% of GDP)", "signed"),
    ("Government",  "GGXONLB_NGDP","General govt primary net lending/borrowing (% GDP)", "signed"),
    ("Government",  "GGXWDG_NGDP", "General govt gross debt (% of GDP)", "nonneg"),
    ("Government",  "GGXWDN_NGDP", "General govt net debt (% of GDP)", "signed"),
    ("External",    "BCA",         "Current account balance (US$ billions)", "signed"),
    ("External",    "BCA_NGDPD",   "Current account balance (% of GDP)", "signed"),
    ("External",    "TX_RPCH",     "Volume of exports of goods & services (% change)", "signed"),
    ("External",    "TM_RPCH",     "Volume of imports of goods & services (% change)", "signed"),
    ("Labour",      "LE",          "Employment (millions)", "positive"),
    ("Labour",      "LP",          "Population (millions)", "positive"),
    ("Labour",      "LUR",         "Unemployment rate (% of labour force)", "nonneg"),
]


def imf_indicator_index() -> pd.DataFrame:
    """Curated index of common IMF WEO indicators."""
    return pd.DataFrame(_IMF_ROWS, columns=["theme", "code", "description", "sign"])


# ---------------------------------------------------------------------------
# WHO (Global Health Observatory)
# ---------------------------------------------------------------------------
_WHO_ROWS = [
    ("Mortality & life expectancy", "WHOSIS_000001",            "Life expectancy at birth (years)", "positive"),
    ("Mortality & life expectancy", "WHOSIS_000002",            "Healthy life expectancy at birth (years)", "positive"),
    ("Mortality & life expectancy", "WHOSIS_000004",            "Life expectancy at age 60 (years)", "positive"),
    ("Mortality & life expectancy", "WHOSIS_000003",            "Healthy life expectancy at age 60", "positive"),
    ("Mortality & life expectancy", "MDG_0000000007",           "Adult mortality rate (per 1000, 15-60 yr)", "nonneg"),
    ("Mortality & life expectancy", "MDG_0000000001",           "Infant mortality rate (per 1000 live births)", "nonneg"),
    ("Mortality & life expectancy", "MDG_0000000026",           "Under-5 mortality rate (per 1000 live births)", "nonneg"),
    ("Health workforce",            "HWF_0001",                 "Medical doctors (per 10 000 population)", "nonneg"),
    ("Health workforce",            "HWF_0006",                 "Nursing and midwifery personnel (per 10 000)", "nonneg"),
    ("Health workforce",            "HWF_0007",                 "Pharmacists (per 10 000 population)", "nonneg"),
    ("Health workforce",            "HWF_0010",                 "Dentists (per 10 000 population)", "nonneg"),
    ("Health infrastructure",       "WHS6_102",                 "Hospital beds (per 10 000 population)", "nonneg"),
    ("Health infrastructure",       "WHS6_140",                 "Density of hospitals per 100 000", "nonneg"),
    ("Health expenditure",          "GHED_CHEGDP_SHA2011",      "Current health expenditure (% GDP)", "nonneg"),
    ("Health expenditure",          "GHED_CHEPC_USD_SHA2011",   "Current health expenditure per capita (US$)", "nonneg"),
    ("Health expenditure",          "GHED_GGHE-DCHE_SHA2011",   "Domestic general govt health expenditure (% CHE)", "nonneg"),
    ("Health expenditure",          "GHED_OOPSCHE_SHA2011",     "Out-of-pocket as % current health expenditure", "nonneg"),
    ("Health expenditure",          "GHED_GGHE-DGGE_SHA2011",   "Domestic general govt health exp. (% govt exp.)", "nonneg"),
    ("Communicable diseases",       "TB_e_inc_100k",            "Tuberculosis incidence (per 100 000 / year)", "nonneg"),
    ("Communicable diseases",       "MALARIA_EST_INCIDENCE",    "Malaria estimated incidence (per 1000 at risk)", "nonneg"),
    ("Communicable diseases",       "WHS4_544",                 "Measles immunization coverage (1-yr olds)", "nonneg"),
    ("Communicable diseases",       "HIV_0000000001",           "Estimated HIV incidence rate", "nonneg"),
    ("Risk factors / NCDs",         "NCD_BMI_30A",              "Obesity prevalence (BMI >= 30, age-stand. %)", "nonneg"),
    ("Risk factors / NCDs",         "M_Est_smk_curr_std",       "Tobacco smoking prevalence (age-stand. %)", "nonneg"),
    ("Risk factors / NCDs",         "SA_0000001688",            "Alcohol consumption per capita (litres pure alcohol)", "nonneg"),
    ("Risk factors / NCDs",         "NCD_HYP_TREATMENT_A",      "Hypertension - treated (% age-standardised)", "nonneg"),
]


def who_indicator_index() -> pd.DataFrame:
    """Curated index of WHO Global Health Observatory indicators."""
    return pd.DataFrame(_WHO_ROWS, columns=["theme", "code", "description", "sign"])


# ---------------------------------------------------------------------------
# ILO (ILOSTAT) - dataflow IDs
# ---------------------------------------------------------------------------
_ILO_ROWS = [
    ("Labour force",        "EAP_DWAP_SEX_AGE_RT_A",  "Labour force participation rate (% of working-age pop.)", "nonneg"),
    ("Labour force",        "EAP_TEAP_SEX_AGE_NB_A",  "Labour force, total (000s)", "nonneg"),
    ("Employment",          "EMP_TEMP_SEX_AGE_NB_A",  "Total employment (000s)", "nonneg"),
    ("Employment",          "EMP_DWAP_SEX_AGE_RT_A",  "Employment-to-population ratio (% working-age)", "nonneg"),
    ("Employment",          "EMP_TEMP_SEX_ECO_NB_A",  "Employment by economic activity (000s)", "nonneg"),
    ("Employment",          "EMP_TEMP_SEX_OCU_NB_A",  "Employment by occupation (000s)", "nonneg"),
    ("Employment",          "EMP_TEMP_SEX_STE_NB_A",  "Employment by status (employees / self-emp.)", "nonneg"),
    ("Unemployment",        "UNE_DEAP_SEX_AGE_RT_A",  "Unemployment rate (% of labour force)", "nonneg"),
    ("Unemployment",        "UNE_TUNE_SEX_AGE_NB_A",  "Total unemployment (000s)", "nonneg"),
    ("Unemployment",        "UNE_2EAP_SEX_AGE_RT_A",  "Youth (15-24) unemployment rate", "nonneg"),
    ("Hours & wages",       "HOW_TEMP_SEX_ECO_NB_A",  "Mean weekly hours actually worked", "nonneg"),
    ("Hours & wages",       "EAR_4MMN_CUR_NB_A",      "Mean nominal monthly earnings (current LCU)", "positive"),
    ("Hours & wages",       "EAR_HEMP_SEX_OCU_NB_A",  "Mean hourly earnings by occupation", "positive"),
    ("Vulnerable groups",   "EIP_DWAP_SEX_AGE_RT_A",  "Informal employment rate", "nonneg"),
    ("Vulnerable groups",   "EIP_TIEM_SEX_AGE_NB_A",  "Informal employment (000s)", "nonneg"),
    ("Vulnerable groups",   "EIP_2WAP_SEX_AGE_RT_A",  "NEET rate (youth not in employment, education or training)", "nonneg"),
    ("Productivity",        "GDP_211P_NOC_NB_A",      "Output per worker (GDP per person employed, US$ const)", "positive"),
    ("Productivity",        "GDP_205P_NOC_NB_A",      "Output per hour worked (US$ const)", "positive"),
]


def ilo_indicator_index() -> pd.DataFrame:
    """Curated ILOSTAT dataflows. First column is `code` to keep parity."""
    return pd.DataFrame(_ILO_ROWS, columns=["theme", "code", "description", "sign"])


# ---------------------------------------------------------------------------
# FAO (FAOSTAT) - domain codes
# ---------------------------------------------------------------------------
_FAO_ROWS = [
    ("Production",                "QCL", "Crops and livestock products", "nonneg"),
    ("Production",                "QV",  "Value of agricultural production", "nonneg"),
    ("Production",                "QI",  "Production indices", "positive"),
    ("Trade",                     "TCL", "Crops and livestock products - trade", "nonneg"),
    ("Trade",                     "TI",  "Trade indices", "positive"),
    ("Food security",             "FBS", "Food balance sheets", "signed"),
    ("Food security",             "FS",  "Suite of food security indicators", "nonneg"),
    ("Food security",             "FA",  "Food aid shipments (WFP)", "nonneg"),
    ("Inputs",                    "EF",  "Land use and inputs", "nonneg"),
    ("Inputs",                    "RL",  "Land use", "nonneg"),
    ("Inputs",                    "RT",  "Land cover", "nonneg"),
    ("Inputs",                    "RF",  "Fertilizers by nutrient", "nonneg"),
    ("Inputs",                    "RP",  "Pesticides use", "nonneg"),
    ("Inputs",                    "RA",  "Pesticides trade", "nonneg"),
    ("Inputs",                    "RFB", "Fertilizers by product", "nonneg"),
    ("Investment",                "IC",  "Capital stock - agriculture, forestry, fishing", "nonneg"),
    ("Investment",                "ID",  "Government expenditure - agriculture", "nonneg"),
    ("Population & employment",   "OA",  "Annual population", "positive"),
    ("Population & employment",   "OE",  "Employment - indicators", "nonneg"),
    ("Prices",                    "PP",  "Producer prices - annual", "positive"),
    ("Prices",                    "PI",  "Producer price indices", "positive"),
    ("Prices",                    "CP",  "Consumer price indices", "positive"),
    ("Climate / emissions",       "GT",  "Emissions totals from agriculture", "nonneg"),
    ("Climate / emissions",       "GA",  "Emissions - agriculture (CH4, N2O)", "nonneg"),
    ("Climate / emissions",       "GL",  "Emissions - land use", "signed"),
    ("Climate / emissions",       "GE",  "Emissions - energy", "nonneg"),
    ("Forestry & fisheries",      "FO",  "Forestry production and trade", "nonneg"),
    ("Forestry & fisheries",      "FI",  "Fisheries and aquaculture - production", "nonneg"),
]


def fao_domain_index() -> pd.DataFrame:
    """Curated FAOSTAT domain codes."""
    return pd.DataFrame(_FAO_ROWS, columns=["theme", "code", "description", "sign"])


# ---------------------------------------------------------------------------
# SURS (SiStat) - PxWeb table paths
# ---------------------------------------------------------------------------
_SURS_ROWS = [
    ("National accounts",   "03_national_accounts/04_03019_GDP_quart/0301921S.PX",  "GDP, quarterly", "positive"),
    ("National accounts",   "03_national_accounts/04_03019_GDP_quart/0301930S.PX",  "GDP - expenditure approach (q)", "positive"),
    ("National accounts",   "03_national_accounts/05_03019_BDP_letni/0301911S.PX",  "GDP, annual", "positive"),
    ("National accounts",   "03_national_accounts/06_03029_input_output/0302901S.PX","Input-output tables", "nonneg"),
    ("National accounts",   "11_zivljenjska_raven/06_BDP_per_capita/1101602S.PX",   "GDP per capita by region (NUTS3)", "positive"),
    ("Labour",              "07_labour_market/01_07009_active_pop_LFS_AGE/0700943S.PX","Labour force participation rate", "nonneg"),
    ("Labour",              "07_labour_market/01_07009_active_pop_LFS_AGE/0700930S.PX","Unemployment rate (LFS)", "nonneg"),
    ("Labour",              "07_labour_market/02_07024_employed_register/0702406S.PX","Employed persons (register)", "nonneg"),
    ("Labour",              "07_labour_market/03_07026_unemploy_register/0702601S.PX","Registered unemployment", "nonneg"),
    ("Labour",              "07_labour_market/04_07025_earnings/0702517S.PX",       "Average monthly earnings", "positive"),
    ("Demography",          "05_population/10_population/05Z1004S.PX",               "Population by age and sex", "positive"),
    ("Demography",          "05_population/15_births_deaths/05D2002S.PX",            "Births and deaths", "nonneg"),
    ("Demography",          "05_population/30_migration/05N1001S.PX",                "Migration", "signed"),
    ("Education",           "09_education/02_09010_pre_primary/0901010S.PX",        "Pre-primary education enrolment", "nonneg"),
    ("Education",           "09_education/04_09020_basic/0902012S.PX",              "Primary/lower-secondary enrolment", "nonneg"),
    ("Education",           "09_education/08_09040_tertiary/0904010S.PX",           "Tertiary education enrolment", "nonneg"),
    ("Health",              "06_demography/02_05_health/05Z1024S.PX",               "Hospital beds per 1000 inhabitants", "nonneg"),
    ("Health",              "06_demography/02_05_health/05Z1027S.PX",               "Doctors per 1000 inhabitants", "nonneg"),
    ("Industry & business", "14_business_sector/02_14188_construction/1418801S.PX","Construction value of work done", "positive"),
    ("Industry & business", "14_business_sector/01_14091_industry/1409101S.PX",     "Industrial production index", "positive"),
    ("Industry & business", "14_business_sector/04_14195_trade/1419501S.PX",        "Retail trade turnover", "positive"),
    ("Prices",              "04_economy/01_04001_prices_indices/0400101S.PX",       "Consumer price index", "positive"),
    ("Prices",              "04_economy/01_04001_prices_indices/0400110S.PX",       "Industrial producer price index", "positive"),
    ("Environment",         "27_environment/01_27001_air/2700101S.PX",              "Air emissions", "nonneg"),
    ("Environment",         "27_environment/05_27071_waste/2707106S.PX",            "Municipal waste", "nonneg"),
]


def surs_table_index() -> pd.DataFrame:
    """Curated index of SURS PxWeb tables; first column is `code`."""
    return pd.DataFrame(_SURS_ROWS, columns=["theme", "code", "description", "sign"])


# ---------------------------------------------------------------------------
# ECB (Statistical Data Warehouse) series keys
# ---------------------------------------------------------------------------
_ECB_ROWS = [
    ("Exchange rates",      "EXR/M.USD.EUR.SP00.A",            "EUR/USD exchange rate, monthly avg.", "positive"),
    ("Exchange rates",      "EXR/M.GBP.EUR.SP00.A",            "EUR/GBP exchange rate, monthly avg.", "positive"),
    ("Exchange rates",      "EXR/M.JPY.EUR.SP00.A",            "EUR/JPY exchange rate, monthly avg.", "positive"),
    ("Exchange rates",      "EXR/M.CHF.EUR.SP00.A",            "EUR/CHF exchange rate, monthly avg.", "positive"),
    ("Interest rates",      "FM/M.U2.EUR.4F.KR.MRR_FR.LEV",    "ECB main refinancing rate", "signed"),
    ("Interest rates",      "FM/M.U2.EUR.4F.KR.DFR.LEV",       "ECB deposit facility rate", "signed"),
    ("Interest rates",      "FM/M.U2.EUR.4F.KR.MLFR.LEV",      "ECB marginal lending facility rate", "signed"),
    ("Interest rates",      "FM/D.U2.EUR.4F.MM.EONIA.HSTA",    "EONIA daily rate", "signed"),
    ("Inflation",           "ICP/M.U2.N.000000.4.ANR",         "HICP - all items, annual rate", "signed"),
    ("Inflation",           "ICP/M.U2.N.XEF000.4.ANR",         "HICP - core (excl. energy & food), annual rate", "signed"),
    ("Monetary aggregates", "BSI/M.U2.N.V.M30.X.1.U2.2300.Z01.E", "Monetary aggregate M3 (EA)", "positive"),
    ("Monetary aggregates", "BSI/M.U2.N.V.M10.X.1.U2.2300.Z01.E", "Monetary aggregate M1 (EA)", "positive"),
    ("Bank lending",        "MIR/M.U2.B.A2A.A.R.A.2240.EUR.N", "Bank lending rate, NFC, EA", "signed"),
    ("Bank lending",        "MIR/M.U2.B.A2C.A.R.A.2250.EUR.N", "Bank lending rate, households (consumer credit)", "signed"),
    ("Bank lending",        "BSI/M.U2.N.A.A20.A.1.U2.2300.Z01.E","Loans to households (EA, monthly)", "positive"),
    ("Bank lending",        "BSI/M.U2.N.A.A20.A.1.U2.2240.Z01.E","Loans to non-financial corporations (EA, monthly)", "positive"),
    ("Government bonds",    "FM/M.U2.EUR.4F.BB.U2_10Y.YLD",    "10-year EA government bond yield (composite)", "signed"),
    ("External / BoP",      "BPM6/M.N.I8.W1.S1.S1.T.B.CA._Z._Z._Z.EUR._T._X.N",
                                                                "EA current account balance, monthly", "signed"),
    ("External / BoP",      "BPM6/M.N.I8.W1.S1.S1.T.C.G._Z._Z._Z.EUR._T._X.N",
                                                                "EA goods account balance, monthly", "signed"),
]


def ecb_series_index() -> pd.DataFrame:
    """Curated ECB SDW series keys; first column is `code`."""
    return pd.DataFrame(_ECB_ROWS, columns=["theme", "code", "description", "sign"])


# ---------------------------------------------------------------------------
# WORLD BANK (WDI) indicator catalog
# ---------------------------------------------------------------------------
_WORLDBANK_ROWS = [
    ("Economy / GDP",        "NY.GDP.MKTP.CD",        "GDP (current US$)", "positive"),
    ("Economy / GDP",        "NY.GDP.MKTP.KD",        "GDP (constant 2015 US$)", "positive"),
    ("Economy / GDP",        "NY.GDP.MKTP.KD.ZG",     "GDP growth (annual %)", "signed"),
    ("Economy / GDP",        "NY.GDP.PCAP.CD",        "GDP per capita (current US$)", "positive"),
    ("Economy / GDP",        "NY.GDP.PCAP.KD",        "GDP per capita (constant 2015 US$)", "positive"),
    ("Economy / GDP",        "NY.GDP.PCAP.PP.CD",     "GDP per capita PPP (current intl. $)", "positive"),
    ("Economy / GDP",        "NV.AGR.TOTL.ZS",        "Agriculture, value added (% GDP)", "nonneg"),
    ("Economy / GDP",        "NV.IND.TOTL.ZS",        "Industry, value added (% GDP)", "nonneg"),
    ("Economy / GDP",        "NV.SRV.TOTL.ZS",        "Services, value added (% GDP)", "nonneg"),
    ("Economy / GDP",        "NE.GDI.TOTL.ZS",        "Gross capital formation (% GDP)", "signed"),
    ("Trade & external",     "NE.EXP.GNFS.ZS",        "Exports of goods & services (% GDP)", "nonneg"),
    ("Trade & external",     "NE.IMP.GNFS.ZS",        "Imports of goods & services (% GDP)", "nonneg"),
    ("Trade & external",     "BX.KLT.DINV.WD.GD.ZS",  "FDI net inflows (% GDP)", "signed"),
    ("Trade & external",     "BN.CAB.XOKA.GD.ZS",     "Current account balance (% GDP)", "signed"),
    ("Government",           "GC.REV.XGRT.GD.ZS",     "Revenue, excl. grants (% GDP)", "nonneg"),
    ("Government",           "GC.XPN.TOTL.GD.ZS",     "Govt expense (% GDP)", "nonneg"),
    ("Government",           "GC.DOD.TOTL.GD.ZS",     "Central govt debt, total (% GDP)", "nonneg"),
    ("Inflation & money",    "FP.CPI.TOTL.ZG",        "Inflation, CPI (annual %)", "signed"),
    ("Inflation & money",    "FR.INR.RINR",           "Real interest rate (%)", "signed"),
    ("Inflation & money",    "FM.LBL.BMNY.GD.ZS",     "Broad money (% GDP)", "nonneg"),
    ("Population",           "SP.POP.TOTL",           "Population, total", "positive"),
    ("Population",           "SP.POP.GROW",           "Population growth (annual %)", "signed"),
    ("Population",           "SP.URB.TOTL.IN.ZS",     "Urban population (% total)", "nonneg"),
    ("Population",           "SP.DYN.LE00.IN",        "Life expectancy at birth (years)", "positive"),
    ("Population",           "SP.DYN.IMRT.IN",        "Mortality rate, infant (per 1 000 live births)", "nonneg"),
    ("Population",           "SP.DYN.TFRT.IN",        "Fertility rate, total (births per woman)", "nonneg"),
    ("Labour",               "SL.UEM.TOTL.ZS",        "Unemployment, total (% labour force)", "nonneg"),
    ("Labour",               "SL.TLF.CACT.ZS",        "Labour force participation rate (% pop. 15+)", "nonneg"),
    ("Labour",               "SL.EMP.TOTL.SP.ZS",     "Employment to population ratio (% 15+)", "nonneg"),
    ("Education",            "SE.XPD.TOTL.GD.ZS",     "Govt expenditure on education (% GDP)", "nonneg"),
    ("Education",            "SE.PRM.NENR",           "Primary school enrolment, net (%)", "nonneg"),
    ("Education",            "SE.SEC.NENR",           "Secondary school enrolment, net (%)", "nonneg"),
    ("Education",            "SE.TER.ENRR",           "Tertiary school enrolment, gross (%)", "nonneg"),
    ("Education",            "SE.ADT.LITR.ZS",        "Adult literacy rate (% 15+)", "nonneg"),
    ("Health",               "SH.XPD.CHEX.GD.ZS",     "Current health expenditure (% GDP)", "nonneg"),
    ("Health",               "SH.XPD.CHEX.PC.CD",     "Current health expenditure per capita (US$)", "nonneg"),
    ("Health",               "SH.MED.PHYS.ZS",        "Physicians (per 1 000 people)", "nonneg"),
    ("Health",               "SH.MED.NUMW.P3",        "Nurses & midwives (per 1 000 people)", "nonneg"),
    ("Health",               "SH.MED.BEDS.ZS",        "Hospital beds (per 1 000 people)", "nonneg"),
    ("Poverty & inequality", "SI.POV.GINI",           "Gini index", "nonneg"),
    ("Poverty & inequality", "SI.POV.DDAY",           "Poverty headcount ratio at $2.15 a day (PPP, %)", "nonneg"),
    ("Environment & energy", "EN.ATM.CO2E.PC",        "CO2 emissions (metric tons per capita)", "nonneg"),
    ("Environment & energy", "EN.ATM.CO2E.KT",        "CO2 emissions (kt)", "nonneg"),
    ("Environment & energy", "EG.USE.PCAP.KG.OE",     "Energy use (kg of oil eq. per capita)", "nonneg"),
    ("Environment & energy", "EG.ELC.RNEW.ZS",        "Renewable electricity output (% total)", "nonneg"),
    ("Environment & energy", "EG.FEC.RNEW.ZS",        "Renewable energy consumption (% total final)", "nonneg"),
    ("Infrastructure & ICT", "IT.NET.USER.ZS",        "Individuals using the Internet (% pop.)", "nonneg"),
    ("Infrastructure & ICT", "IT.CEL.SETS.P2",        "Mobile cellular subscriptions (per 100 people)", "nonneg"),
    ("Infrastructure & ICT", "IT.NET.BBND.P2",        "Fixed broadband subscriptions (per 100 people)", "nonneg"),
    ("Infrastructure & ICT", "IS.RRS.TOTL.KM",        "Rail lines (total km)", "nonneg"),
    ("Innovation",           "GB.XPD.RSDV.GD.ZS",     "R&D expenditure (% GDP)", "nonneg"),
    ("Innovation",           "IP.PAT.RESD",           "Patent applications, residents", "nonneg"),
    ("Innovation",           "IP.PAT.NRES",           "Patent applications, non-residents", "nonneg"),
    ("Governance",           "IC.BUS.EASE.XQ",        "Ease of doing business score", "nonneg"),
]


def worldbank_indicator_index() -> pd.DataFrame:
    """Curated index of common World Bank WDI indicators."""
    return pd.DataFrame(_WORLDBANK_ROWS, columns=["theme", "code", "description", "sign"])


# ---------------------------------------------------------------------------
# OECD - common dataset codes (SDMX-JSON)
# ---------------------------------------------------------------------------
_OECD_ROWS = [
    ("Economy / National accounts", "SNA_TABLE1",         "Gross domestic product, expenditure approach", "positive"),
    ("Economy / National accounts", "QNA",                "Quarterly national accounts", "positive"),
    ("Economy / National accounts", "PDB_LV",             "Productivity (level)", "positive"),
    ("Economy / National accounts", "PDB_GR",             "Productivity (growth)", "signed"),
    ("Economy / Short-term",        "MEI",                "Main economic indicators", "signed"),
    ("Economy / Short-term",        "KEI",                "Key short-term economic indicators", "signed"),
    ("Economy / Short-term",        "MEI_CLI",            "Composite leading indicators", "signed"),
    ("Economy / Short-term",        "MEI_BTS_COS",        "Business tendency / consumer opinion surveys", "signed"),
    ("Government",                  "REVENUE_STATISTICS", "Revenue statistics - aggregate", "nonneg"),
    ("Government",                  "GOV_GBA",            "General government accounts", "signed"),
    ("Health",                      "HEALTH_STAT",        "Health status indicators", "nonneg"),
    ("Health",                      "HEALTH_PROC",        "Health procedures", "nonneg"),
    ("Health",                      "HEALTH_REAC",        "Health resources", "nonneg"),
    ("Health",                      "SHA",                "Health expenditure & financing (SHA)", "nonneg"),
    ("Education",                   "EAG_NEAC",           "Education at a Glance - graduation", "nonneg"),
    ("Education",                   "EAG_FIN",            "Education at a Glance - finance", "nonneg"),
    ("Education",                   "EDU_ENRL_FIELD",     "Enrolment by field of education", "nonneg"),
    ("Labour",                      "ALFS_SUMTAB",        "Labour force statistics - summary", "nonneg"),
    ("Labour",                      "STLABOUR",           "Short-term labour market statistics", "nonneg"),
    ("Labour",                      "MIG",                "International migration database", "signed"),
    ("Social",                      "SOCX_AGG",           "Social expenditure - aggregated", "nonneg"),
    ("Social",                      "IDD",                "Income distribution database", "nonneg"),
    ("Environment & energy",        "AIR_GHG",            "Greenhouse gas emissions (Air pollution)", "signed"),
    ("Environment & energy",        "ENV_GHG_OUT",        "GHG emissions - territorial", "signed"),
    ("Innovation",                  "MSTI_PUB",           "Main science & technology indicators", "nonneg"),
    ("Innovation",                  "PATS_REGION",        "Patent statistics by region", "nonneg"),
    ("Tax",                         "TABLE_I1",           "Personal income tax rates", "nonneg"),
    ("Tax",                         "TABLE_II1",          "Corporate income tax rates", "nonneg"),
]


def oecd_dataset_index() -> pd.DataFrame:
    """Curated index of common OECD dataset codes (SDMX)."""
    return pd.DataFrame(_OECD_ROWS, columns=["theme", "code", "description", "sign"])
