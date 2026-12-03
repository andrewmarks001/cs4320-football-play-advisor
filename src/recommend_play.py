
import joblib
import pandas as pd


OFFENSE_MAPPING = {
    "shotgun": ("S", 2),
    "pistol": ("P", 2),
    "i_formation": ("U", 3),
    "singleback": ("U", 2),
    "empty": ("S", 1)
}

DEFENSE_MAPPING = {
    "4-3": 7,
    "3-4": 7,
    "4-2-5": 6,
    "3-3-5": 6,
    "5-2": 7
}


def load_play_model():
    return joblib.load("models/play_model.pkl")


def recommend_plays(
    offense,
    defense,
    down,
    yards_to_go,
    yardline_100,
    model,
    box_count=None
):
    qb_location, backfield = OFFENSE_MAPPING[offense]

    if box_count is None:
        box_count = DEFENSE_MAPPING[defense]

    plays = ["run", "pass"]

    if offense == "empty":
        plays = ["pass"]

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

    df = pd.DataFrame(candidates)

    probabilities = model.predict_proba(df)[:, 1]

    results = []

    for play, probability in zip(plays, probabilities):
        results.append({
            "play": play,
            "success_probability": float(probability)
        })

    results.sort(
        key=lambda x: x["success_probability"],
        reverse=True
    )

    return results


if __name__ == "__main__":
    model = load_play_model()

    results = recommend_plays(
        offense="shotgun",
        defense="4-3",
        down=2,
        yards_to_go=5,
        yardline_100=60,
        model=model
    )

    print("Offense: Shotgun")
    print("Defense: 4-3")
    print("Situation: 2nd and 5")

    print("\nRecommended plays:")

    for result in results:
        print(
            f"{result['play'].title()}: "
            f"{result['success_probability']:.2%}"
        )
