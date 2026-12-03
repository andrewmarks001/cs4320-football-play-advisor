
import joblib
import pandas as pd

from src.recommend_play import (
    OFFENSE_MAPPING,
    DEFENSE_MAPPING
)


PLAY_TYPES = [
    "inside_run",
    "outside_run",
    "short_pass",
    "intermediate_pass",
    "deep_pass",
    "screen_pass",
    "play_action_pass",
    "qb_sneak"
]


PLAY_NAMES = {
    "inside_run": "Inside Run",
    "outside_run": "Outside Run",
    "short_pass": "Short Pass",
    "intermediate_pass": "Intermediate Pass",
    "deep_pass": "Deep Pass",
    "screen_pass": "Screen Pass",
    "play_action_pass": "Play-Action Pass",
    "qb_sneak": "QB Sneak"
}


def load_detailed_models():

    return {
        "success": joblib.load(
            "models/detailed_success_model.pkl"
        ),

        "yards": joblib.load(
            "models/detailed_yards_model.pkl"
        ),

        "epa": joblib.load(
            "models/detailed_epa_model.pkl"
        )
    }


def load_historical_data():

    df = pd.read_csv(
        "data/nfl/detailed_plays.csv"
    )

    return df[df["season"] < 2024]


def get_available_plays(offense, yards_to_go):

    plays = PLAY_TYPES.copy()

    # Traditional QB sneaks require the
    # quarterback to be under center.

    if offense not in ["i_formation", "singleback"]:
        plays.remove("qb_sneak")

    # Only recommend QB sneaks in
    # short-yardage situations.

    elif yards_to_go > 2:
        plays.remove("qb_sneak")

    # Empty formations have no running back
    # available for a conventional handoff.

    if offense == "empty":

        plays.remove("inside_run")
        plays.remove("outside_run")
        plays.remove("play_action_pass")

    return plays


def recommend_detailed_plays(
    offense,
    defense,
    down,
    yards_to_go,
    yardline_100,
    models,
    historical_data,
    box_count=None,
    rank_by="success_probability"
):

    qb_location, backfield = (
        OFFENSE_MAPPING[offense]
    )

    if box_count is None:
        box_count = DEFENSE_MAPPING[defense]

    plays = get_available_plays(
        offense,
        yards_to_go
    )

    candidates = []

    for play in plays:

        candidates.append({
            "qb_location": qb_location,
            "n_offense_backfield": backfield,
            "n_defense_box": box_count,
            "down": down,
            "ydstogo": yards_to_go,
            "yardline_100": yardline_100,
            "play": play
        })

    X = pd.DataFrame(candidates)

    success_probabilities = (
        models["success"].predict_proba(X)[:, 1]
    )

    expected_yards = (
        models["yards"].predict(X)
    )

    expected_epa = (
        models["epa"].predict(X)
    )

    results = []

    for i, play in enumerate(plays):

        similar_plays = historical_data[
            (historical_data["play"] == play)
            & (
                historical_data["qb_location"]
                == qb_location
            )
            & (
                historical_data["n_offense_backfield"]
                == backfield
            )
            & (
                historical_data["n_defense_box"]
                == box_count
            )
            & (
                historical_data["down"] == down
            )
            & (
                (
                    historical_data["ydstogo"]
                    - yards_to_go
                ).abs() <= 2
            )
            & (
                (
                    historical_data["yardline_100"]
                    - yardline_100
                ).abs() <= 15
            )
        ]

        sample_size = len(similar_plays)

        results.append({
            "play": play,

            "name": PLAY_NAMES[play],

            "success_probability":
                float(success_probabilities[i]),

            "expected_yards":
                float(expected_yards[i]),

            "expected_epa":
                float(expected_epa[i]),

            "sample_size": sample_size
        })

    results.sort(
        key=lambda result: result[rank_by],
        reverse=True
    )

    return results


if __name__ == "__main__":

    models = load_detailed_models()

    historical_data = load_historical_data()

    results = recommend_detailed_plays(
        offense="shotgun",
        defense="4-3",
        down=2,
        yards_to_go=5,
        yardline_100=60,
        models=models,
        historical_data=historical_data
    )

    print("\nOffense: Shotgun")
    print("Defense: 4-3")
    print("Situation: 2nd and 5")
    print("Field Position: Own 40")

    print("\nRecommended Plays:\n")

    for i, result in enumerate(results, 1):

        print(f"{i}. {result['name']}")

        print(
            f"   Success: "
            f"{result['success_probability']:.2%}"
        )

        print(
            f"   Expected Yards: "
            f"{result['expected_yards']:.2f}"
        )

        print(
            f"   Expected EPA: "
            f"{result['expected_epa']:+.3f}"
        )

        print(
            f"   Similar Historical Plays: "
            f"{result['sample_size']}"
        )

        print()
