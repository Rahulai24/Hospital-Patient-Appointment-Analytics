# Hospital Patient Appointment Analysis - DAV AAT
# RAHUL MAHASETH (1BF24AI140), SHEKHAR MANDAL (1BF24AI152)
# Section 5C | Faculty: Prof. Nida Mohammadi | Course: 24AM5CDAV
# Presentation walkthrough adapted from the original ANURODHOP project.
# Original repository and all original files are preserved in the GitHub fork.
# %% 1. Prepare the project and libraries
# EXPLANATION: This section finds our full GitHub project or downloads it.
# In Colab the runtime starts empty, so the CSV must be downloaded as well.
# We never read sys.argv: Colab's internal '-f' is not a dataset filename.
from pathlib import Path
import importlib.util
import subprocess
import sys
import os

REPO_URL = "https://github.com/Rahulai24/Hospital-Patient-Appointment-Analytics.git"
candidates = [Path.cwd(), *Path.cwd().parents]
if "__file__" in globals():
    candidates.insert(0, Path(__file__).resolve().parent)
PROJECT = next((p for p in candidates if (p / "src/config.py").exists()), None)
if PROJECT is None:
    PROJECT = Path.cwd() / "Hospital-Patient-Appointment-Analytics"
    if not (PROJECT / "src/config.py").exists():
        subprocess.run(["git", "clone", REPO_URL, str(PROJECT)], check=True)
PROJECT = PROJECT.resolve()
sys.path.insert(0, str(PROJECT))

# Install only missing analysis libraries in the active Python runtime.
packages = ["pandas", "numpy", "scipy", "matplotlib", "seaborn"]
missing = [p for p in packages if importlib.util.find_spec(p) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)

import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Save charts without needing a desktop window.
from src.config import RAW_DATA_FILE
from src.data_loader import load_raw_data, validate_raw_data
from src.data_cleaner import clean_appointment_data
from src.feature_engineering import engineer_features
from src.statistical_analysis import run_full_statistical_analysis
from src.visualizer import generate_all_visualizations
from src.pipeline import export_tableau_datasets

print("Project folder:", PROJECT)
print("Dataset:", RAW_DATA_FILE)


# %% 2. Load the CSV and inspect data quality
# EXPLANATION: One row represents one appointment, not one unique patient.
# The audit checks missing cells and repeated appointment IDs before cleaning.
raw = load_raw_data(RAW_DATA_FILE)
audit = validate_raw_data(raw)
print(pd.Series(audit).drop("missing_by_column").to_string())
print("\nOriginal columns:", list(raw.columns))


# %% 3. Clean and standardise the data
# EXPLANATION: The original project's cleaner renames columns, parses dates,
# and keeps ages from 0 to 110 with non-negative calendar waiting days.
# It normalises both dates before subtraction, preserving same-day bookings.
# No-show = Yes becomes 1 (missed); No becomes 0 (attended).
# We retain repeat patients because they can have different valid appointments.
clean, cleaning_metrics = clean_appointment_data(raw)
print(pd.Series(cleaning_metrics).to_string())
# Expected snapshot: 110,527 raw - 6 age exclusions - 5 date exclusions.
assert len(clean) == 110516, "Dataset changed: review the cleaning summary."


# %% 4. Create useful analysis groups
# EXPLANATION: Feature engineering turns raw values into comparison groups.
# Age groups: 0-12, 13-24, 25-44, 45-64 and 65+.
# Waiting groups: same day, 1-3, 4-7, 8-14, 15-30 and over 30 days.
# The original module also adds weekday, booking time and clinical indicators.
data, feature_metadata = engineer_features(clean)
print("Rows:", len(data), "| Derived dataset columns:", len(data.columns))
print("Age groups:", list(data["age_group"].cat.categories))
print("Waiting groups:", list(data["lead_time_bracket"].cat.categories))


# %% 5. Calculate attendance KPIs
# EXPLANATION: SUM of the 0/1 missed flag counts missed appointments.
# Its MEAN is the no-show fraction; multiplying by 100 gives a percentage.
# Always use the same filtered population in numerator and denominator.
total = len(data)
missed = int(data["no_show_binary"].sum())
attended = total - missed
rate = 100 * missed / total
print(f"Total appointments: {total:,}")
print(f"Attended: {attended:,} | Missed: {missed:,}")
print(f"No-show rate: {rate:.2f}%")
print(f"Average waiting days: {data['lead_time_days'].mean():.2f}")
assert missed == 22311 and attended == 88205


# %% 6. Compare patient and scheduling groups
# EXPLANATION: Group-by calculates a separate denominator for each category.
# Rate comparisons avoid confusing a large group's count with a high risk.
def group_summary(column):
    summary = data.groupby(column, observed=True).agg(
        appointments=("appointment_id", "count"),
        missed=("no_show_binary", "sum"),
    )
    summary["no_show_rate_pct"] = 100 * summary["missed"] / summary["appointments"]
    return summary.round(2)

for column in ["lead_time_bracket", "age_group", "sms_desc", "gender_full"]:
    print("\n", column.upper())
    print(group_summary(column).to_string())
# Presentation takeaway: same-day = 4.65%; over 30 days = 33.00%.
# Youth (13-24) = 25.61%; seniors (65+) = 15.48% in this snapshot.


# %% 7. Perform statistical comparisons
# EXPLANATION: The project's statistical module runs chi-square comparisons
# for categorical variables and continuous-variable tests for age/waiting days.
# Read effect size alongside the p-value: a large sample can make small
# differences statistically significant. Repeat visits can also be dependent.
# These tests describe associations; they do not establish causation.
statistics = run_full_statistical_analysis(data)
print(pd.DataFrame(statistics["chi_square_tests"]).to_string(index=False))


# %% 8. Generate the full set of nine charts
# EXPLANATION: We call the original project's complete visualisation module.
# It covers attendance, gender/welfare, age, conditions, waiting time,
# weekday/SMS, neighbourhoods, correlations and age-versus-waiting groups.
# The separate folder keeps our presentation run alongside the original files.
RESULT_DIR = PROJECT / "aat_results"
FIGURE_DIR = RESULT_DIR / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
figure_paths = generate_all_visualizations(data, output_dir=FIGURE_DIR)
print(f"Saved {len(figure_paths)} charts to {FIGURE_DIR}")
assert len(figure_paths) == 9 and all(p.exists() for p in figure_paths)

# In a notebook, show the charts below this cell for the presentation.
try:
    from IPython.display import display, Image
    if "get_ipython" in globals():
        for path in figure_paths:
            display(Image(filename=str(path), width=850))
except ImportError:
    pass


# %% 9. Export the five Tableau datasets
# EXPLANATION: This original function writes the master cleaned dataset and
# four specialised tables for executive, demographics, scheduling and area views.
# The Streamlit app also reads these project files.
tableau_files = export_tableau_datasets(data)
for label, path in tableau_files.items():
    print(label, "->", path.name)
# Tableau formula: AVG([no_show_binary]), displayed as a percentage.
# Alternative: 100 * SUM([no_show_binary]) / COUNT([no_show_binary]).
# Use ordinary numeric formatting for the alternative, to avoid multiplying twice.


# %% 10. Save the verified presentation results
# EXPLANATION: Save exact calculations so the PPT and report can be checked.
# Round only display values; preserve the full precision of the calculation.
import json
findings = {
    "raw_appointments": len(raw), "clean_appointments": total,
    "attended": attended, "missed": missed, "no_show_rate_pct": rate,
    "excluded_ages": cleaning_metrics["invalid_age_count"],
    "excluded_dates": cleaning_metrics["invalid_lead_time_count"],
    "students": ["RAHUL MAHASETH - 1BF24AI140", "SHEKHAR MANDAL - 1BF24AI152"],
    "section": "5C", "faculty": "Prof. Nida Mohammadi",
    "source": "https://github.com/ANURODHOP/Hospital-Patient-Appointment-Analytics",
}
(RESULT_DIR / "verified_findings.json").write_text(json.dumps(findings, indent=2))
for column in ["lead_time_bracket", "age_group", "sms_desc"]:
    group_summary(column).to_csv(RESULT_DIR / f"{column}_summary.csv")
print("Verified results saved to", RESULT_DIR)


# %% 11. Explain the findings and open the dashboard
# EXPLANATION: Our result is descriptive hospital appointment analysis.
# Long-lead bookings and younger adults have higher observed no-show rates.
# SMS recipients have different booking patterns: SMS appears only from day 3.
# Therefore, the raw SMS comparison does not show that reminders cause no-shows.
# A reminder trial or an adjusted comparison is needed to assess its effect.
sms_min_wait = data.loc[data["sms_received"].eq(1), "lead_time_days"].min()
print("Minimum waiting days among SMS recipients:", sms_min_wait)
print("\nTo start the original interactive dashboard in a local terminal:")
print(f'cd "{PROJECT}"')
print("python -m pip install streamlit plotly")
print("python -m streamlit run app.py")
print("\nFor Colab: use the nine displayed charts and exported CSV files.")
print("A Colab localhost address is not directly accessible from your laptop.")
