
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

from sklearn.inspection import permutation_importance


COMMON_FEATURES = [
    "qb_location",
    "n_offense_backfield",
    "n_defense_box",
    "defensive_linemen",
    "linebackers",
    "defensive_backs",
    "down",
    "ydstogo",
    "yardline_100"
]


RUN_FEATURES = COMMON_FEATURES + [
    "play"
]


PASS_FEATURES = COMMON_FEATURES + [
    "receiver_route",
    "blitz_group",
    "coverage",
    "is_play_action"
]


RUN_CATEGORICAL = [
    "qb_location",
    "play"
]


PASS_CATEGORICAL = [
    "qb_location",
    "receiver_route",
    "coverage"
]


def create_model(
    features,
    categorical,
    classifier=False
):

    numerical = [
        feature for feature in features
        if feature not in categorical
    ]

    preprocessing = ColumnTransformer([
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        ),
        (
            "numerical",
            "passthrough",
            numerical
        )
    ])

    parameters = {
        "n_estimators": 150,
        "max_depth": 12,
        "min_samples_leaf": 30,
        "random_state": 42,
        "n_jobs": -1
    }

    if classifier:

        forest = RandomForestClassifier(
            **parameters
        )

    else:

        forest = RandomForestRegressor(
            **parameters
        )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", forest)
    ])


def train_models(
    df,
    features,
    categorical,
    name,
    group_column
):

    df = df.dropna(
        subset=features + [
            "success",
            "yards_gained",
            "epa"
        ]
    ).copy()

    train = df[df["season"] < 2024]

    test = df[df["season"] == 2024]

    X_train = train[features]

    X_test = test[features]

    print("\n" + "=" * 50)
    print(f"{name.upper()} MODELS")
    print("=" * 50)

    print("Training plays:", len(train))
    print("Testing plays:", len(test))

    # Success probability model

    print("\nTraining success model...")

    success_model = create_model(
        features,
        categorical,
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

    baseline = max(
        test["success"].mean(),
        1 - test["success"].mean()
    )

    accuracy = accuracy_score(
        test["success"],
        success_predictions
    )

    auc = roc_auc_score(
        test["success"],
        success_probabilities
    )

    brier = brier_score_loss(
        test["success"],
        success_probabilities
    )

    print("\nSuccess Model Results")
    print("Baseline accuracy:", baseline)
    print("Accuracy:", accuracy)
    print("ROC-AUC:", auc)
    print("Brier score:", brier)

    # Expected yards model

    print("\nTraining expected yards model...")

    yards_model = create_model(
        features,
        categorical
    )

    yards_model.fit(
        X_train,
        train["yards_gained"]
    )

    yards_predictions = yards_model.predict(
        X_test
    )

    yards_mae = mean_absolute_error(
        test["yards_gained"],
        yards_predictions
    )

    yards_rmse = mean_squared_error(
        test["yards_gained"],
        yards_predictions
    ) ** 0.5

    yards_r2 = r2_score(
        test["yards_gained"],
        yards_predictions
    )

    print("\nExpected Yards Model Results")
    print("MAE:", yards_mae)
    print("RMSE:", yards_rmse)
    print("R-squared:", yards_r2)

    # Expected EPA model

    print("\nTraining expected EPA model...")

    epa_model = create_model(
        features,
        categorical
    )

    epa_model.fit(
        X_train,
        train["epa"]
    )

    epa_predictions = epa_model.predict(
        X_test
    )

    epa_mae = mean_absolute_error(
        test["epa"],
        epa_predictions
    )

    epa_rmse = mean_squared_error(
        test["epa"],
        epa_predictions
    ) ** 0.5

    epa_r2 = r2_score(
        test["epa"],
        epa_predictions
    )

    print("\nExpected EPA Model Results")
    print("MAE:", epa_mae)
    print("RMSE:", epa_rmse)
    print("R-squared:", epa_r2)

    # Feature importance

    print("\nCalculating feature importance...")

    importance = permutation_importance(
        success_model,
        X_test,
        test["success"],
        scoring="roc_auc",
        n_repeats=3,
        random_state=42,
        max_samples=0.5,
        n_jobs=1
    )

    importance_df = pd.DataFrame({
        "feature": features,
        "importance": importance.importances_mean,
        "std": importance.importances_std
    })

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False
    )

    print("\nFeature Importance:")
    print(
        importance_df.round(5).to_string(
            index=False
        )
    )

    # Compare predicted and actual results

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

    summary = results.groupby(
        group_column
    ).agg(
        total_plays=("success", "size"),
        actual_success=("success", "mean"),
        predicted_success=(
            "predicted_success", "mean"
        ),
        actual_yards=("yards_gained", "mean"),
        predicted_yards=(
            "predicted_yards", "mean"
        ),
        actual_epa=("epa", "mean"),
        predicted_epa=(
            "predicted_epa", "mean"
        )
    )

    print("\nResults by Play Category:")
    print(summary.round(3).to_string())

    if name == "pass":

        blitz_summary = results.groupby(
            "blitz_group"
        ).agg(
            total_plays=("success", "size"),
            actual_success=("success", "mean"),
            predicted_success=(
                "predicted_success", "mean"
            ),
            actual_yards=("yards_gained", "mean"),
            predicted_yards=(
                "predicted_yards", "mean"
            ),
            actual_epa=("epa", "mean"),
            predicted_epa=(
                "predicted_epa", "mean"
            )
        )

        print("\nResults by Blitz Group:")
        print(
            blitz_summary.round(3).to_string()
        )

        blitz_summary.to_csv(
            "results/advanced_blitz_results.csv"
        )

    # Save models and results

    joblib.dump(
        success_model,
        f"models/advanced_{name}_success.pkl"
    )

    joblib.dump(
        yards_model,
        f"models/advanced_{name}_yards.pkl"
    )

    joblib.dump(
        epa_model,
        f"models/advanced_{name}_epa.pkl"
    )

    summary.to_csv(
        f"results/advanced_{name}_results.csv"
    )

    importance_df.to_csv(
        f"results/advanced_{name}_importance.csv",
        index=False
    )

    metrics = {
        "model_group": name,
        "training_plays": len(train),
        "testing_plays": len(test),
        "baseline_accuracy": baseline,
        "accuracy": accuracy,
        "roc_auc": auc,
        "brier_score": brier,
        "yards_mae": yards_mae,
        "yards_rmse": yards_rmse,
        "yards_r2": yards_r2,
        "epa_mae": epa_mae,
        "epa_rmse": epa_rmse,
        "epa_r2": epa_r2
    }

    return metrics


def main():

    Path("models").mkdir(exist_ok=True)

    Path("results").mkdir(exist_ok=True)

    runs = pd.read_csv(
        "data/nfl/advanced_runs.csv"
    )

    passes = pd.read_csv(
        "data/nfl/advanced_passes.csv"
    )

    # Exclude coverage breakdowns that cannot
    # reasonably be anticipated before the snap.

    passes = passes[
        passes["coverage"] != "BLOWN"
    ].copy()

    run_metrics = train_models(
        df=runs,
        features=RUN_FEATURES,
        categorical=RUN_CATEGORICAL,
        name="run",
        group_column="play"
    )

    pass_metrics = train_models(
        df=passes,
        features=PASS_FEATURES,
        categorical=PASS_CATEGORICAL,
        name="pass",
        group_column="receiver_route"
    )

    metrics = pd.DataFrame([
        run_metrics,
        pass_metrics
    ])

    metrics.to_csv(
        "results/advanced_model_metrics.csv",
        index=False
    )

    print("\nAll six advanced models saved.")


if __name__ == "__main__":
    main()
