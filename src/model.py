"""
model.py — Tennis Match Outcome Prediction
-------------------------------------------
Trains and compares models on leakage-free features, picks the one with
the lowest cross-validated log loss, and predicts new matchups.

Cross-validation is grouped by match, so the two mirrored rows of one
match never end up on opposite sides of a train/test split.

Usage:
    python src/model.py        # evaluate models, save best to models/
"""

import os
import pickle
import warnings

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss

try:
    from features import build_features, build_state, FEATURE_COLUMNS
    from data import load_matches
except ImportError:  # imported as a package (e.g. in tests)
    from src.features import build_features, build_state, FEATURE_COLUMNS
    from src.data import load_matches

warnings.filterwarnings("ignore")

DATA_PATH = "matches.csv"
MODEL_PATH = os.path.join("models", "best_model.pkl")
LABEL_COL = "label"
RANDOM_SEED = 42


def load_data(path: str = DATA_PATH):
    """Return X, y, groups (match ids), and dates for training."""
    feats = build_features(load_matches(path))
    return (
        feats[FEATURE_COLUMNS], 
        feats[LABEL_COL], 
        feats["match_id"], 
        feats["tourney_date"]
    )


def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=3, random_state=RANDOM_SEED
        ),
    }


def evaluate_model(name, model, X, y, groups, dates) -> dict:
    dates = pd.Series(dates).reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)
    y = y.reset_index(drop=True)
    unique_dates = pd.Series(dates.unique()).sort_values().to_numpy()
    n_splits = min(5, len(unique_dates) - 1)
    cv = TimeSeriesSplit(n_splits=n_splits)
    accuracies = []
    losses = []

    # Split the data by unique dates to avoid leakage between mirrored rows of the same match
    for train_date_idx, test__date_idx in cv.split(unique_dates):
        train_dates = unique_dates[train_date_idx]
        test_dates = unique_dates[test__date_idx]

        train_mask = dates.isin(train_dates).to_numpy()
        test_mask = dates.isin(test_dates).to_numpy()

        X_train, y_train = X.iloc[train_mask], y.iloc[train_mask]
        X_test, y_test = X.iloc[test_mask], y.iloc[test_mask]

        test_groups = groups.iloc[test_mask].reset_index(drop=True)

        #Create a fresh clone of the model for each fold to avoid data leakage
        fold_model = clone(model)
        fold_model.fit(X_train, y_train)

        probability =  fold_model.predict_proba(X_test)[:, 1]

        symmetrized_probability = []
        symmetrized_labels = []

        for match_id in test_groups.unique():

            match_mask = (test_groups == match_id).to_numpy()

            match_probabilities = probability[match_mask]
            match_labels = y_test.iloc[match_mask].to_numpy()

            if len(match_probabilities) != 2:
                raise ValueError(
                    f"Match {match_id} does not have exactly two rows."
                )

            p_label_1 = match_probabilities[match_labels == 1][0]
            p_label_0 = match_probabilities[match_labels == 0][0]

            p_sym = (p_label_1 + (1 - p_label_0)) / 2

            symmetrized_probability.extend([p_sym, 1 - p_sym])
            symmetrized_labels.extend([1, 0])

        predictions = [
            1 if p >= 0.5 else 0
            for p in symmetrized_probability
        ]

        accuracies.append(
            accuracy_score(symmetrized_labels, predictions)
        )

        losses.append(
            log_loss(
                symmetrized_labels,
                symmetrized_probability,
                labels=[0, 1]
            )
        )

    return {
        "Model": name,
        "Accuracy": float(pd.Series(accuracies).mean()),
        "Accuracy ±": float(pd.Series(accuracies).std()),
        "Log loss": float(pd.Series(losses).mean()),
        "Log loss ±": float(pd.Series(losses).std()),
    }

def evaluate_holdout(model, X_test, y_test, groups_test) -> dict:
    """Evaluate a fitted model on an untouched chronological test set."""

    groups_test = pd.Series(groups_test).reset_index(drop=True)
    y_test = pd.Series(y_test).reset_index(drop=True)

    probabilities = model.predict_proba(X_test)[:, 1]

    symmetrized_probabilities = []
    symmetrized_labels = []

    for match_id in groups_test.unique():

        match_mask = (groups_test == match_id).to_numpy()

        match_probabilities = probabilities[match_mask]
        match_labels = y_test.iloc[match_mask].to_numpy()

        if len(match_probabilities) != 2:
            raise ValueError(
                f"Match {match_id} does not have exactly two rows."
            )

        if sorted(match_labels.tolist()) != [0, 1]:
            raise ValueError(
                f"Match {match_id} does not have one row for each label."
            )

        p_label_1 = match_probabilities[match_labels == 1][0]
        p_label_0 = match_probabilities[match_labels == 0][0]

        p_sym = (p_label_1 + (1 - p_label_0)) / 2

        symmetrized_probabilities.extend([p_sym, 1 - p_sym])
        symmetrized_labels.extend([1, 0])

    predictions = [
        1 if p >= 0.5 else 0
        for p in symmetrized_probabilities
    ]

    return {
        "Accuracy": accuracy_score(symmetrized_labels, predictions),
        "Log loss": log_loss(
            symmetrized_labels,
            symmetrized_probabilities,
            labels=[0, 1]
        ),
        "Matches": len(symmetrized_labels) // 2,
    }


def train_and_select(X, y, groups, dates):
    """Returns (best_fitted_model, best_name, results_df)."""
    models = build_models()
    results = pd.DataFrame(
        [evaluate_model(n, m, X, y, groups, dates) for n, m in models.items()]
    )
    best_name = results.loc[results["Log loss"].idxmin(), "Model"]
    best = models[best_name].fit(X, y)
    return best, best_name, results


def save_model(model, path: str = MODEL_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: str = MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_match(model, raw_df: pd.DataFrame, player_a: str, player_b: str, surface: str, prediction_date) -> dict:
    """
    Predict win probabilities using only matches before prediction_date.
    Unknown players fall back to neutral priors.Predictions are symmetrised 
    so swapping A and B mirrors probabilities. Unknown players fall back to 
    a neutral 0.5 prior. The prediction is symmetrised (averaged over both orderings) 
    so that swapping A and B always gives mirrored probabilities.
    """
    if not isinstance(player_a, str) or not player_a.strip():
        raise ValueError("Player A must be a non-empty name.")

    if not isinstance(player_b, str) or not player_b.strip():
        raise ValueError("Player B must be a non-empty name.")

    if player_a == player_b:
        raise ValueError("Player A and Player B must be different.")

    # Validate surface.
    valid_surfaces = {"Hard", "Clay", "Grass"}

    if surface not in valid_surfaces:
        raise ValueError("Surface must be Hard, Clay, or Grass.")

    # Validate prediction date.
    try:
        prediction_date = pd.Timestamp(prediction_date)
    except (ValueError, TypeError):
        raise ValueError("Invalid prediction date.")

    if pd.isna(prediction_date):
        raise ValueError("Invalid prediction date.")

    # Validate historical dataset.
    required_columns = {"tourney_date", "winner_name", "loser_name", "surface"}

    if not required_columns.issubset(raw_df.columns):
        raise ValueError("Historical dataset is missing required columns.")

    # Only use matches before prediction date.
    historical_matches = raw_df[
        raw_df["tourney_date"] < prediction_date
    ].copy()

    state = build_state(historical_matches)

    def p_a_wins(a, b):
        X = pd.DataFrame([state.features(a, b, surface)])[FEATURE_COLUMNS]
        return float(model.predict_proba(X)[0][1])

    # Average both player orderings to enforce symmetry.
    a_prob = (
        p_a_wins(player_a, player_b)
        + (1 - p_a_wins(player_b, player_a))
    ) / 2

    return {
        "player_a_prob": round(a_prob, 3),
        "player_b_prob": round(1 - a_prob, 3),
        "predicted_winner": player_a if a_prob >= 0.5 else player_b,
    }

def explain_prediction(model, raw_df, player_a, player_b, surface, prediction_date):
    """
    Test how sensitive the prediction is to each feature.

    Each feature is neutralized in both player perspectives,
    and the resulting probability is compared with the original.
    """

    prediction_date = pd.Timestamp(prediction_date)

    historical_matches = raw_df[
        raw_df["tourney_date"] < prediction_date
    ].copy()

    state = build_state(historical_matches)

    features_a = pd.DataFrame([
        state.features(player_a, player_b, surface)
    ])[FEATURE_COLUMNS]

    features_b = pd.DataFrame([
        state.features(player_b, player_a, surface)
    ])[FEATURE_COLUMNS]

    # Calculate the symmetrized probability.
    def calculate_probability(a_features, b_features):

        probability_a = model.predict_proba(a_features)[0][1]
        probability_b = model.predict_proba(b_features)[0][1]

        return (probability_a + (1 - probability_b)) / 2

    original_probability = calculate_probability(
        features_a,
        features_b
    )

    sensitivity_results = []

    # Test each feature individually.
    for feature in FEATURE_COLUMNS:

        neutral_a = features_a.copy()
        neutral_b = features_b.copy()

        # Rate features use 50% as their neutral value.
        # Difference and advantage features use zero.
        if "diff" in feature or "advantage" in feature:
            neutral_value = 0.0
        else:
            neutral_value = 0.5

        neutral_a[feature] = neutral_value
        neutral_b[feature] = neutral_value

        neutral_probability = calculate_probability(
            neutral_a,
            neutral_b
        )

        change = original_probability - neutral_probability

        sensitivity_results.append({
            "Feature": feature,
            "Change (percentage points)": change * 100
        })

    explanation = pd.DataFrame(sensitivity_results)

    explanation = explanation.sort_values(
        "Change (percentage points)",
        key=abs,
        ascending=False
    )

    return explanation, original_probability, model.__class__.__name__

if __name__ == "__main__":

    X, y, groups, dates = load_data()

    dates = pd.Series(dates).reset_index(drop=True)
    groups = pd.Series(groups).reset_index(drop=True)
    y = y.reset_index(drop=True)

    print(
        f"Dataset: {len(X)} rows from "
        f"{groups.nunique()} matches | {X.shape[1]} features\n"
    )

    # Split chronologically by date
    unique_dates = pd.Series(dates.unique()).sort_values().to_numpy()

    split_idx = int(len(unique_dates) * 0.80)

    if split_idx < 3 or split_idx >= len(unique_dates):
        raise ValueError("Not enough unique dates for the chronological split.")

    development_dates = unique_dates[:split_idx]
    test_dates = unique_dates[split_idx:]

    development_mask = dates.isin(development_dates).to_numpy()
    test_mask = dates.isin(test_dates).to_numpy()

    X_dev = X.iloc[development_mask]
    y_dev = y.iloc[development_mask]
    groups_dev = groups.iloc[development_mask]
    dates_dev = dates.iloc[development_mask]

    X_test = X.iloc[test_mask]
    y_test = y.iloc[test_mask]
    groups_test = groups.iloc[test_mask]

    print(f"Development matches: {groups_dev.nunique()}")
    print(f"Final test matches: {groups_test.nunique()}\n")

    # Select the best model using development data
    best, best_name, results = train_and_select(
        X_dev, y_dev, groups_dev, dates_dev
    )

    print("Cross-validation results:")
    print(results.round(3).to_string(index=False))

    print(f"\nSelected model: {best_name}")

    # Evaluate on the untouched final test period
    final_results = evaluate_holdout(
        best, X_test, y_test, groups_test
    )

    print("\nFinal chronological test results:")
    print(f"Accuracy: {final_results['Accuracy']:.3f}")
    print(f"Log loss: {final_results['Log loss']:.3f}")
    print(f"Matches: {final_results['Matches']}")
    save_model(best)

    print(f"\nSaved -> {MODEL_PATH}")
