
import pandas as pd
from src.model import load_model, predict_match
from src.data import load_matches

# Load the trained model and match history
model = load_model()
raw_df = load_matches()

prediction_date = "2026-12-01"

# Test 1: Normal prediction
result = predict_match(
    model, raw_df, "Sinner J.", "Alcaraz C.", "Hard", prediction_date
)

print("TEST 1: Normal prediction")
print(result)

# Test 2: Swap the players
reversed_result = predict_match(
    model, raw_df, "Alcaraz C.", "Sinner J.", "Hard", prediction_date
)

print("\nTEST 2: Swapped players")
print(reversed_result)

assert abs(
    result["player_a_prob"] - reversed_result["player_b_prob"]
) < 0.002

assert abs(
    result["player_b_prob"] - reversed_result["player_a_prob"]
) < 0.002

# Test 3: Probability validity
assert 0 <= result["player_a_prob"] <= 1
assert 0 <= result["player_b_prob"] <= 1
assert abs(result["player_a_prob"] + result["player_b_prob"] - 1) < 0.002

print("\nAll prediction tests passed!")

# Test 4: Unknown players
unknown_result = predict_match(
    model,
    raw_df,
    "Unknown Player A",
    "Unknown Player B",
    "Hard",
    prediction_date
)

print("\nTEST 4: Unknown players")
print(unknown_result)

assert abs(
    unknown_result["player_a_prob"] - 0.5
) < 0.002

assert abs(
    unknown_result["player_b_prob"] - 0.5
) < 0.002

print("\nAll four prediction tests passed!")