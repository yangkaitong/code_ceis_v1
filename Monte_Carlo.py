"""
Monte‑Carlo Uncertainty Analysis for CEIS Inventory
Paper: Monthly source‑level air pollutant and CO2 emissions from China’s industrial sectors in 2023

Description
-----------
Source‑level Monte‑Carlo uncertainty simulation.
Emission calculation: E = A * EF
Both A and EF follow normal distribution; negative samples are clipped to zero.
Output uncertainty statistics for both emission factors (EF) and total emissions (E).

Input
-----
1. Source_inventory.xlsx: source‑level data, columns: Sector, Subsector, Province, monthly {Y}_{M}_A, {Y}_{M}_EI
2. CV_uncertainty.xlsx: Sector‑level CV table, columns: Sector, CV_A, CV_EF

Output
------
1. MC_raw_simulations.xlsx: sector‑aggregated raw Monte‑Carlo results by simulation number
2. MC_uncertainty_summary.xlsx: two sheets
   - EF_uncertainty: uncertainty of air pollutant emission factors (weighted by baseline activity)
   - Emission_uncertainty: uncertainty of total emissions
"""

import numpy as np
import pandas as pd

# ===================== USER CONFIGURATION PARAMETERS =====================
N_SIMULATIONS = 10000
START_YEAR = 2023
END_YEAR = 2023
CV_FILE = "CV_uncertainty.xlsx"
SOURCE_FILE = "Source_inventory.xlsx"
RAW_OUTPUT_FILE = "MC_raw_simulations.xlsx"
STATS_OUTPUT_FILE = "MC_uncertainty_summary.xlsx"


def main():
    # Load and merge data
    data_cv = pd.read_excel(CV_FILE)
    data_source = pd.read_excel(SOURCE_FILE)
    data = pd.merge(data_source, data_cv, how="left", on=["Sector"])

    # Monthly column list
    year_month_tuples = []
    for year in range(START_YEAR, END_YEAR + 1):
        for month in range(1, 13):
            activity_col = f"{year}_{month}_A"
            ef_col = f"{year}_{month}_EI"
            emission_col = f"{year}_{month}_E"
            year_month_tuples.append((year, month, activity_col, ef_col, emission_col))

    emission_col_list = [item[4] for item in year_month_tuples]

    # Monte Carlo simulation loop (source‑level sampling)
    emission_sim_list = []
    ef_sim_list = []

    for sim_idx in range(1, N_SIMULATIONS + 1):
        sim_df = data[["Sector", "Subsector", "Province"]].copy()
        sim_df.insert(0, "Number", sim_idx)

        # Temporary container for monthly EF aggregation
        monthly_ef_agg = None

        for (y, m, act_col, ef_col, emi_col) in year_month_tuples:
            mean_A = data[act_col].to_numpy()
            mean_EF = data[ef_col].to_numpy()
            cv_A = data["CV_A"].to_numpy()
            cv_EF = data["CV_EF"].to_numpy()

            sd_A = mean_A * cv_A
            sd_EF = mean_EF * cv_EF

            sample_A = np.random.normal(mean_A, sd_A)
            sample_EF = np.random.normal(mean_EF, sd_EF)

            # Clip negative values to zero
            sample_A = np.where(sample_A < 0, 0.0, sample_A)
            sample_EF = np.where(sample_EF < 0, 0.0, sample_EF)

            sim_df[emi_col] = sample_A * sample_EF

            # Calculate activity-weighted average EF per sector (for EF uncertainty)
            ef_month = pd.DataFrame({
                "Sector": data["Sector"],
                "EF": sample_EF,
                "weight": mean_A
            })
            ef_agg_month = ef_month.groupby("Sector").apply(
                lambda x: np.average(x["EF"], weights=x["weight"])
            ).reset_index(name=f"{y}_{m}_EF")

            if monthly_ef_agg is None:
                monthly_ef_agg = ef_agg_month
            else:
                monthly_ef_agg = monthly_ef_agg.merge(ef_agg_month, on="Sector")

        # Aggregate emission by sector per simulation
        sim_agg_emission = sim_df.groupby(["Number", "Sector"], as_index=False)[emission_col_list].sum()
        emission_sim_list.append(sim_agg_emission)

        # Save EF result of this simulation
        monthly_ef_agg.insert(0, "Number", sim_idx)
        ef_sim_list.append(monthly_ef_agg)

    # Concatenate all simulation results
    sim_emission_all = pd.concat(emission_sim_list, ignore_index=True)
    sim_ef_all = pd.concat(ef_sim_list, ignore_index=True)

    # Export raw simulation results
    sim_emission_all.to_excel(RAW_OUTPUT_FILE, index=False)

    # Function to compute uncertainty statistics
    def compute_stats(x):
        return pd.Series({
            "mean": x.mean(),
            "std": x.std(),
            "lower_95CI": np.quantile(x, 0.025),
            "upper_95CI": np.quantile(x, 0.975)
        })

    # Calculate emission uncertainty
    emission_stats_list = []
    for e_col in emission_col_list:
        col_stats = sim_emission_all.groupby("Sector")[e_col].apply(compute_stats).reset_index()
        col_stats = col_stats.rename(columns={"level_1": "statistic"})
        col_stats["month"] = e_col.replace("_E", "")
        emission_stats_list.append(col_stats)
    emission_stats = pd.concat(emission_stats_list, ignore_index=True)

    # Calculate EF uncertainty
    ef_col_list = [col for col in sim_ef_all.columns if col.endswith("_EF")]
    ef_stats_list = []
    for ef_col in ef_col_list:
        col_stats = sim_ef_all.groupby("Sector")[ef_col].apply(compute_stats).reset_index()
        col_stats = col_stats.rename(columns={"level_1": "statistic"})
        col_stats["month"] = ef_col.replace("_EF", "")
        ef_stats_list.append(col_stats)
    ef_stats = pd.concat(ef_stats_list, ignore_index=True)

    # Export all uncertainty statistics to one Excel with two sheets
    with pd.ExcelWriter(STATS_OUTPUT_FILE) as writer:
        ef_stats.to_excel(writer, sheet_name="EF_uncertainty", index=False)
        emission_stats.to_excel(writer, sheet_name="Emission_uncertainty", index=False)

    print("Monte Carlo simulation completed.")
    print(f"Number of simulations: {N_SIMULATIONS}")
    print(f"Raw results saved to: {RAW_OUTPUT_FILE}")
    print(f"Uncertainty stats saved to: {STATS_OUTPUT_FILE}")


if __name__ == "__main__":
    main()