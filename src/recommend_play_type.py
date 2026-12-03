
import joblib
import pandas as pd

from src.recommend_play import (
    OFFENSE_MAPPING,
    DEFENSE_MAPPING
)

from src.recommend_advanced_play import (
    DEFENSIVE_PERSONNEL
)


def load_play_type_models():

    models = {}

    for target in [
        "success",
        "yards",
        "epa"
    ]:

        models[target] = joblib.load(
            f"models/play_type_{target}.pkl"
        )

    return models


def recommend_play_type(
    offense,
    defense,
    down,
    yards_to_go,
    yardline_100,
    models,
    box_count=None,
    rank_by="success_probability"
):

    qb_location, backfield = (
        OFFENSE_MAPPING[offense]
    )

    dl, lb, db = (
        DEFENSIVE_PERSONNEL[defense]
    )

    if box_count is None:

        box_count = DEFENSE_MAPPING.get(
            defense,
            dl + lb
        )

    common = {
        "qb_location": qb_location,
        "n_offense_backfield": backfield,
        "n_defense_box": box_count,
        "defensive_linemen": dl,
        "linebackers": lb,
        "defensive_backs": db,
        "down": down,
        "ydstogo": yards_to_go,
        "yardline_100": yardline_100
    }

    # Follow the existing formation rules.

    if offense == "empty":

        plays = ["pass"]

    else:

        plays = ["run", "pass"]

    candidates = []

    for play in plays:

        candidates.append({
            **common,
            "play": play
        })

    X = pd.DataFrame(candidates)

    success = models[
        "success"
    ].predict_proba(X)[:, 1]

    yards = models[
        "yards"
    ].predict(X)

    epa = models[
        "epa"
    ].predict(X)

    results = []

    for i, play in enumerate(plays):

        results.append({
            "play": play,
            "name": play.title(),
            "success_probability": float(
                success[i]
            ),
            "expected_yards": float(
                yards[i]
            ),
            "expected_epa": float(
                epa[i]
            )
        })

    results.sort(
        key=lambda result: result[rank_by],
        reverse=True
    )

    return results


if __name__ == "__main__":

    models = load_play_type_models()

    scenarios = [
        {
            "offense": "shotgun",
            "defense": "4-2-5",
            "down": 1,
            "yards_to_go": 10,
            "yardline_100": 60
        },
        {
            "offense": "shotgun",
            "defense": "4-2-5",
            "down": 3,
            "yards_to_go": 7,
            "yardline_100": 60
        },
        {
            "offense": "i_formation",
            "defense": "4-3",
            "down": 3,
            "yards_to_go": 1,
            "yardline_100": 40
        },
        {
            "offense": "shotgun",
            "defense": "3-3-5",
            "down": 3,
            "yards_to_go": 20,
            "yardline_100": 70
        },
        {
            "offense": "singleback",
            "defense": "5-2",
            "down": 2,
            "yards_to_go": 5,
            "yardline_100": 20
        }
    ]

    for scenario in scenarios:

        print("\n" + "=" * 45)

        print(
            f"{scenario['offense']} vs "
            f"{scenario['defense']}"
        )

        print(
            f"Down {scenario['down']} and "
            f"{scenario['yards_to_go']}"
        )

        results = recommend_play_type(
            **scenario,
            models=models
        )

        for result in results:

            print(f"\n{result['name']}")

            print(
                f"Success Probability: "
                f"{result['success_probability']:.2%}"
            )

            print(
                f"Expected Yards: "
                f"{result['expected_yards']:.2f}"
            )

            print(
                f"Expected EPA: "
                f"{result['expected_epa']:+.3f}"
            )

        print(
            f"\nRecommended Play Type: "
            f"{results[0]['name']}"
        )
