
import pandas as pd
from src.features import build_state

matches = pd.DataFrame({
    "tourney_date": pd.to_datetime([
        "2024-01-01",
        "2025-01-01",
        "2026-01-01"
    ]),
    "winner_name": ["A", "A", "B"],
    "loser_name": ["B", "B", "A"],
    "surface": ["Hard", "Hard", "Clay"]
})

prediction_date = pd.Timestamp("2025-06-01")

historical_matches = matches[
    matches["tourney_date"] < prediction_date
].copy()

state = build_state(historical_matches)

print("Matches included:", len(historical_matches))
print("A wins:", state.wins["A"])
print("B wins:", state.wins["B"])