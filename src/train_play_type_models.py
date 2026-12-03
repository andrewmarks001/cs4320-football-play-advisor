
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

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
    "defensive_linemen",
    "linebackers",
    "defensive_backs",
    "down",
    "ydstogo",
    "yardline_100",
    "play"
]


CATEGORICAL_FEATURES = [
    "qb_location",
    "play"
]


NUMERIC_FEATURES = [
    feature for feature in FEATURES
    if feature not in CATEGORICAL_FEATURES
]


def build_model(target):

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numeric",
                "passthrough",
                NUMERIC_FEATURES
            )
        ]
    )

    parameters = {
        "n_estimators": 150,
        "max_depth": 12,
        "min_samples_leaf": 30,
        "random_state": 42,
        "n_jobs": -1
    }

    if target == "success":

        estimator = RandomForestClassifier(
            **parameters
        )

    else:

        estimator = RandomForestRegressor(
            **parameters
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator)
    ])


def main():

    df = pd.read_csv(
        "data/nfl/play_type_data.csv"
    )

    train = df[
        df["season"].isin([2022, 2023])
    ].copy()

    test = df[
        df["season"] == 2024
    ].copy()

    X_train = train[FEATURES]

    X_test = test[FEATURES]

    print(f"Training plays: {len(train):,}")

    print(f"Testing plays: {len(test):,}")

    baseline_class = train[
        "success"
    ].mode().iloc[0]

    baseline = (
        test["success"] == baseline_class
    ).mean()

    print(
        f"\nBaseline accuracy: {baseline:.4f}"
    )

    Path("models").mkdir(
        exist_ok=True
    )

    Path("results").mkdir(
        exist_ok=True
    )

    metrics = []

    targets = {
        "success": "success",
        "yards": "yards_gained",
        "epa": "epa"
    }

    for name, target in targets.items():

        print("\n" + "=" * 45)

        print(f"Training {name} model")

        model = build_model(name)

        model.fit(
            X_train,
            train[target]
        )

        predictions = model.predict(
            X_test
        )

        if name == "success":

            probabilities = model.predict_proba(
                X_test
            )[:, 1]

            accuracy = accuracy_score(
                test[target],
                predictions
            )

            auc = roc_auc_score(
                test[target],
                probabilities
            )

            brier = brier_score_loss(
                test[target],
                probabilities
            )

            print(f"Accuracy: {accuracy:.4f}")

            print(f"ROC-AUC: {auc:.4f}")

            print(f"Brier Score: {brier:.4f}")

            metrics.extend([
                {
                    "model": name,
                    "metric": "baseline_accuracy",
                    "value": baseline
                },
                {
                    "model": name,
                    "metric": "accuracy",
                    "value": accuracy
                },
                {
                    "model": name,
                    "metric": "roc_auc",
                    "value": auc
                },
                {
                    "model": name,
                    "metric": "brier_score",
                    "value": brier
                }
            ])

            # Evaluate each play type separately.

            for play in ["run", "pass"]:

                mask = (
                    test["play"] == play
                ).to_numpy()

                actual = test.loc[
                    mask,
                    target
                ]

                predicted = probabilities[mask]

                print(f"\n{play.title()} Evaluation:")

                print(f"Plays: {len(actual):,}")

                print(
                    f"Actual success rate: "
                    f"{actual.mean():.4f}"
                )

                print(
                    f"Average predicted success: "
                    f"{predicted.mean():.4f}"
                )

                print(
                    f"ROC-AUC: "
                    f"{roc_auc_score(actual, predicted):.4f}"
                )

        else:

            mae = mean_absolute_error(
                test[target],
                predictions
            )

            rmse = mean_squared_error(
                test[target],
                predictions
            ) ** 0.5

            r2 = r2_score(
                test[target],
                predictions
            )

            baseline_predictions = [
                train[target].mean()
            ] * len(test)

            baseline_mae = mean_absolute_error(
                test[target],
                baseline_predictions
            )

            print(f"MAE: {mae:.4f}")

            print(f"RMSE: {rmse:.4f}")

            print(f"R-Squared: {r2:.4f}")

            print(
                f"Baseline MAE: {baseline_mae:.4f}"
            )

            metrics.extend([
                {
                    "model": name,
                    "metric": "mae",
                    "value": mae
                },
                {
                    "model": name,
                    "metric": "rmse",
                    "value": rmse
                },
                {
                    "model": name,
                    "metric": "r_squared",
                    "value": r2
                },
                {
                    "model": name,
                    "metric": "baseline_mae",
                    "value": baseline_mae
                }
            ])

        path = f"models/play_type_{name}.pkl"

        joblib.dump(model, path)

        print(f"\nSaved {path}")

    pd.DataFrame(metrics).to_csv(
        "results/play_type_metrics.csv",
        index=False
    )

    print("\nAll play type models trained.")


if __name__ == "__main__":

    main()
