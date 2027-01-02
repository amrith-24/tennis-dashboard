import pandas as pd

from src.model import predict_match, evaluate_holdout, save_model, load_model


def test_prediction_probabilities_sum_to_one():

    # Create a simple historical dataset.
    data = pd.DataFrame({
        "tourney_date": [
            pd.Timestamp("2025-01-01"),
            pd.Timestamp("2025-02-01"),
            pd.Timestamp("2025-03-01"),
            pd.Timestamp("2025-04-01")
        ],
        "winner_name": [
            "Player A",
            "Player B",
            "Player A",
            "Player B"
        ],
        "loser_name": [
            "Player B",
            "Player C",
            "Player C",
            "Player A"
        ],
        "surface": [
            "Hard",
            "Hard",
            "Clay",
            "Hard"
        ]
    })

    # Create a simple model for testing.
    from sklearn.linear_model import LogisticRegression
    from src.features import build_features, FEATURE_COLUMNS

    training_data = build_features(data)

    X = training_data[FEATURE_COLUMNS]
    y = training_data["label"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    # Generate a prediction.
    result = predict_match(
        model,
        data,
        "Player A",
        "Player B",
        "Hard",
        pd.Timestamp("2026-01-01")
    )

    # Check that probabilities add up to 100%.
    assert abs(
        result["player_a_prob"] + result["player_b_prob"] - 1
    ) < 0.001

def test_evaluate_holdout_returns_valid_metrics():
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame({
        "feature": [0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.4, 0.6]
    })

    y = pd.Series([0, 1, 0, 1, 0, 1, 0, 1])
    groups = pd.Series([1, 1, 2, 2, 3, 3, 4, 4])

    model = LogisticRegression()
    model.fit(X, y)

    results = evaluate_holdout(model, X, y, groups)

    assert 0 <= results["Accuracy"] <= 1
    assert results["Log loss"] >= 0
    assert results["Matches"] == 4

def test_save_and_load_model(tmp_path):
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame({"feature": [0, 1, 2, 3]})
    y = pd.Series([0, 0, 1, 1])

    model = LogisticRegression()
    model.fit(X, y)

    model_path = tmp_path / "test_model.pkl"

    save_model(model, str(model_path))
    loaded_model = load_model(str(model_path))

    original_predictions = model.predict(X)
    loaded_predictions = loaded_model.predict(X)

    assert (original_predictions == loaded_predictions).all()