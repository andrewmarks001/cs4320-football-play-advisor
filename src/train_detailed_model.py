
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


FEATURES = [
    "qb_location",
    "n_offense_backfield",
    "n_defense_box",
    "down",
    "ydstogo",
    "yardline_100",
    "play"
]

CATEGORICAL = [
    "qb_location",
    "play"
]

NUMERICAL = [
    "n_offense_backfield",
    "n_defense_box",
    "down",
    "ydstogo",
    "yardline_100"
]


def create_model(classifier):

    preprocessing = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            CATEGORICAL
        ),
        (
            "numerical",
            "passthrough",
            NUMERICAL
        )
    ])

    if classifier:

        forest = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=30,
            random_state=42,
            n_jobs=-1
        )

    else:

        forest = RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=30,
            random_state=42,
            n_jobs=-1
        )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", forest)
    ])


def main():

    df = pd.read_csv(
        "data/nfl/detailed_plays.csv"
    )

    train = df[df["season"] < 2024]
    test = df[df["season"] == 2024]

    X_train = train[FEATURES]
    X_test = test[FEATURES]

    print("Training plays:", len(train))
    print("Testing plays:", len(test))

    # Success probability model

    print("\nTraining success model...")

    success_model = create_model(
        classifier=True
    )

    success_model.fit(
        X_train,
        train["success"]
    )

    success_predictions = success_model.predict(
        X_test
    )

    success_probabilities = (
        success_model.predict_proba(X_test)[:, 1]
    )

    print("\nSuccess Model Results")

    print(
        "Baseline accuracy:",
        max(
            test["success"].mean(),
            1 - test["success"].mean()
        )
    )

    print(
        "Accuracy:",
        accuracy_score(
            test["success"],
            success_predictions
        )
    )

    print(
        "ROC-AUC:",
        roc_auc_score(
            test["success"],
            success_probabilities
        )
    )

    print(
        "Brier score:",
        brier_score_loss(
            test["success"],
            success_probabilities
        )
    )

    # Expected yards model

    print("\nTraining expected yards model...")

    yards_model = create_model(
        classifier=False
    )

    yards_model.fit(
        X_train,
        train["yards_gained"]
    )

    yards_predictions = yards_model.predict(
        X_test
    )

    print("\nExpected Yards Model Results")

    print(
        "MAE:",
        mean_absolute_error(
            test["yards_gained"],
            yards_predictions
        )
    )

    print(
        "RMSE:",
        mean_squared_error(
            test["yards_gained"],
            yards_predictions
        ) ** 0.5
    )

    print(
        "R-squared:",
        r2_score(
            test["yards_gained"],
            yards_predictions
        )
    )

    # Expected EPA model

    print("\nTraining expected EPA model...")

    epa_model = create_model(
        classifier=False
    )

    epa_model.fit(
        X_train,
        train["epa"]
    )

    epa_predictions = epa_model.predict(
        X_test
    )

    print("\nExpected EPA Model Results")

    print(
        "MAE:",
        mean_absolute_error(
            test["epa"],
            epa_predictions
        )
    )

    print(
        "RMSE:",
        mean_squared_error(
            test["epa"],
            epa_predictions
        ) ** 0.5
    )

    print(
        "R-squared:",
        r2_score(
            test["epa"],
            epa_predictions
        )
    )

    # Evaluate results by play category

    results = test.copy()

    results["predicted_success"] = (
        success_probabilities
    )

    results["predicted_yards"] = (
        yards_predictions
    )

    results["predicted_epa"] = (
        epa_predictions
    )

    summary = results.groupby("play").agg(
        total_plays=("success", "size"),
        actual_success=("success", "mean"),
        predicted_success=("predicted_success", "mean"),
        actual_yards=("yards_gained", "mean"),
        predicted_yards=("predicted_yards", "mean"),
        actual_epa=("epa", "mean"),
        predicted_epa=("predicted_epa", "mean")
    )

    print("\nResults by Play Type:")

    print(summary.round(3).to_string())

    # Save models

    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    joblib.dump(
        success_model,
        "models/detailed_success_model.pkl"
    )

    joblib.dump(
        yards_model,
        "models/detailed_yards_model.pkl"
    )

    joblib.dump(
        epa_model,
        "models/detailed_epa_model.pkl"
    )

    summary.to_csv(
        "results/detailed_play_results.csv"
    )

    print("\nAll detailed models saved successfully.")


if __name__ == "__main__":
    main()
