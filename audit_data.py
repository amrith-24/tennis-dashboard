import pandas as pd

# Load the original CSV without cleaning it
df = pd.read_csv("matches.csv")

print("DATASET OVERVIEW")
print("----------------")
print("Total rows:", len(df))
print("Columns:", list(df.columns))

# 1. Missing values
print("\nMISSING VALUES")
print("--------------")
print(df.isnull().sum())

# 2. Invalid matches
print("\nINVALID MATCHES")
print("----------------")

if "winner_name" in df.columns and "loser_name" in df.columns:
    same_player = df["winner_name"] == df["loser_name"]
    print("Winner and loser are the same:", same_player.sum())

# 3. Duplicate matches
print("\nDUPLICATE MATCHES")
print("-----------------")

duplicate_columns = [
    col for col in [
        "tourney_date",
        "tourney_name",
        "round",
        "winner_name",
        "loser_name"
    ]
    if col in df.columns
]

if duplicate_columns:
    duplicates = df.duplicated(
        subset=duplicate_columns,
        keep=False
    )
    print("Potential duplicate rows:", duplicates.sum())

# 4. Surface values
print("\nSURFACE VALUES")
print("--------------")

if "surface" in df.columns:
    print(df["surface"].value_counts(dropna=False))

# 5. Date validation
print("\nDATE VALIDATION")
print("----------------")

if "tourney_date" in df.columns:
    dates = pd.to_datetime(
        df["tourney_date"].astype(str),
        format="%Y%m%d",
        errors="coerce"
    )

    print("Invalid dates:", dates.isna().sum())

    if dates.notna().any():
        print("Earliest date:", dates.min())
        print("Latest date:", dates.max())

from src.data import load_matches

# Load the cleaned dataset
clean_df = load_matches("matches.csv")

# Convert dates for comparison
dates = clean_df["tourney_date"]

# Check whether dates are chronological
print("\nCHRONOLOGICAL ORDER")
print("-------------------")

print("Chronologically sorted:", dates.is_monotonic_increasing)
print("First match date:", dates.iloc[0])
print("Last match date:", dates.iloc[-1])