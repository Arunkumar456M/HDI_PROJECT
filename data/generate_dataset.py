"""
Epic 3: Dataset Generation
---------------------------
Generates a synthetic dataset modeled on the four HDI indicators:
- Life Expectancy at Birth (years)
- Mean Years of Schooling (years)
- Expected Years of Schooling (years)
- GNI per Capita (PPP $)

The HDI category (Very High / High / Medium / Low) is derived using the
official UNDP HDI methodology (geometric mean of normalized dimension indices),
then thresholded using UNDP's published cutoffs:
    Very High : HDI >= 0.800
    High      : 0.700 <= HDI < 0.800
    Medium    : 0.550 <= HDI < 0.700
    Low       : HDI < 0.550
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_SAMPLES = 1500

# ---- UNDP min/max goalposts used to normalize each dimension ----
LIFE_EXP_MIN, LIFE_EXP_MAX = 20, 85
MYS_MIN, MYS_MAX = 0, 18
EYS_MIN, EYS_MAX = 0, 18
GNI_MIN, GNI_MAX = 100, 75000  # log-scaled in real HDI formula


def generate_country_row():
    """Sample plausible indicator values for a single 'country'."""
    life_expectancy = np.clip(np.random.normal(65, 12), 40, 85)
    mean_years_schooling = np.clip(np.random.normal(8, 3.5), 0, 15)
    expected_years_schooling = np.clip(
        mean_years_schooling + np.random.normal(4, 2), 0, 18
    )
    # GNI per capita is right-skewed -> sample in log-space
    gni_per_capita = np.clip(
        np.exp(np.random.normal(8.5, 1.2)), 300, 70000
    )
    return life_expectancy, mean_years_schooling, expected_years_schooling, gni_per_capita


def compute_hdi(life_exp, mys, eys, gni):
    """Official-style HDI: geometric mean of 3 normalized sub-indices."""
    life_index = (life_exp - LIFE_EXP_MIN) / (LIFE_EXP_MAX - LIFE_EXP_MIN)

    mys_index = mys / MYS_MAX
    eys_index = eys / EYS_MAX
    education_index = (mys_index + eys_index) / 2

    income_index = (np.log(gni) - np.log(GNI_MIN)) / (np.log(GNI_MAX) - np.log(GNI_MIN))

    life_index = np.clip(life_index, 0.001, 1)
    education_index = np.clip(education_index, 0.001, 1)
    income_index = np.clip(income_index, 0.001, 1)

    hdi = (life_index * education_index * income_index) ** (1 / 3)
    return round(hdi, 3)


def classify_hdi(hdi):
    if hdi >= 0.800:
        return "Very High"
    elif hdi >= 0.700:
        return "High"
    elif hdi >= 0.550:
        return "Medium"
    else:
        return "Low"


def build_dataset(n=N_SAMPLES):
    rows = []
    for i in range(n):
        life_exp, mys, eys, gni = generate_country_row()
        hdi = compute_hdi(life_exp, mys, eys, gni)
        category = classify_hdi(hdi)
        rows.append({
            "Country_ID": f"C{i+1:04d}",
            "Life_Expectancy": round(life_exp, 2),
            "Mean_Years_Schooling": round(mys, 2),
            "Expected_Years_Schooling": round(eys, 2),
            "GNI_per_Capita": round(gni, 2),
            "HDI_Score": hdi,
            "HDI_Category": category,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_dataset()
    out_path = "hdi_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(df["HDI_Category"].value_counts())
