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

        #Create a fresh clone of the model for each fold to avoid data leakage
        fold_model = clone(model)
        fold_model.fit(X_train, y_train)

        predictions = fold_model.predict(X_test)
        probability =  fold_model.predict_proba(X_test)

        accuracies.append(accuracy_score(y_test, predictions))
        losses.append(log_loss(y_test, probability))

    return {
        "Model": name,
        "Accuracy": float(pd.Series(accuracies).mean()),
        "Accuracy ±": float(pd.Series(accuracies).std()),
        "Log loss": float(pd.Series(losses).mean()),
        "Log loss ±": float(pd.Series(losses).std()),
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
    prediction_date = pd.Timestamp(prediction_date)
    historical_matches = raw_df[raw_df["tourney_date"] < prediction_date].copy()
    state = build_state(historical_matches)

    def p_a_wins(a, b):
        X = pd.DataFrame([state.features(a, b, surface)])[FEATURE_COLUMNS]
        return float(model.predict_proba(X)[0][1])

    a_prob = (p_a_wins(player_a, player_b) + (1 - p_a_wins(player_b, player_a))) / 2
    return {
        "player_a_prob": round(a_prob, 3),
        "player_b_prob": round(1 - a_prob, 3),
        "predicted_winner": player_a if a_prob >= 0.5 else player_b,
    }


if __name__ == "__main__":
    X, y, groups, dates = load_data()
    print(f"Dataset: {len(X)} rows from {groups.nunique()} matches | {X.shape[1]} features\n")
    best, best_name, results = train_and_select(X, y, groups, dates)
    print(results.round(3).to_string(index=False))
    print(f"\nBest model: {best_name}")
    save_model(best)
    print(f"Saved -> {MODEL_PATH}")
