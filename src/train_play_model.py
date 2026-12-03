
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    brier_score_loss,
    classification_report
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


def main():
    df = pd.read_csv(
        "data/nfl/historical_plays.csv"
    )

    train = df[df["season"] < 2024]
    test = df[df["season"] == 2024]

    X_train = train[FEATURES]
    y_train = train["success"]

    X_test = test[FEATURES]
    y_test = test["success"]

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

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=30,
            random_state=42,
            n_jobs=-1
        ))
    ])

    print("Training play recommendation model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nTest Results")
    print("Training plays:", len(train))
    print("Testing plays:", len(test))

    print(
        "Baseline accuracy:",
        max(y_test.mean(), 1 - y_test.mean())
    )

    print(
        "Accuracy:",
        accuracy_score(y_test, predictions)
    )

    print(
        "ROC-AUC:",
        roc_auc_score(y_test, probabilities)
    )

    print(
        "Brier score:",
        brier_score_loss(y_test, probabilities)
    )

    print(
        classification_report(y_test, predictions)
    )

    Path("models").mkdir(exist_ok=True)

    joblib.dump(
        model,
        "models/play_model.pkl"
    )

    print("Play model saved successfully.")


if __name__ == "__main__":
    main()
