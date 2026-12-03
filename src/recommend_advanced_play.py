
import joblib
import pandas as pd

from src.recommend_play import (
    OFFENSE_MAPPING,
    DEFENSE_MAPPING
)


DEFENSIVE_PERSONNEL = {
    "4-3": (4, 3, 4),
    "3-4": (3, 4, 4),
    "4-2-5": (4, 2, 5),
    "3-3-5": (3, 3, 5),
    "5-2": (5, 2, 4),
    "2-4-5": (2, 4, 5)
}


RUN_NAMES = {
    "inside_run": "Inside Run",
    "outside_run": "Outside Run",
    "qb_sneak": "QB Sneak"
}


PASS_NAMES = {
    "slant": "Slant",
    "hitch_curl": "Hitch / Curl",
    "out": "Out",
    "cross": "Cross / Drag",
    "dig": "Dig",
    "go": "Go",
    "post": "Post",
    "corner": "Corner",
    "screen": "Screen",
    "flat": "Flat",
    "wheel": "Wheel",
    "angle": "Angle"
}


COVERAGES = [
    "COVER_0",
    "COVER_1",
    "COVER_2",
    "COVER_3",
    "COVER_4",
    "COVER_6",
    "COVER_9",
    "2_MAN",
    "COMBO",
    "PREVENT"
]


def load_advanced_models():

    models = {}

    for group in ["run", "pass"]:

        models[group] = {}

        for target in ["success", "yards", "epa"]:

            models[group][target] = joblib.load(
                f"models/advanced_{group}_{target}.pkl"
            )

    return models


def load_advanced_history():

    runs = pd.read_csv(
        "data/nfl/advanced_runs.csv"
    )

    passes = pd.read_csv(
        "data/nfl/advanced_passes.csv"
    )

    return {
        "run": runs[
            runs["season"] < 2024
        ].copy(),

        "pass": passes[
            (passes["season"] < 2024)
            & (passes["coverage"] != "BLOWN")
        ].copy()
    }


def get_run_options(offense, yards_to_go):

    if offense == "empty":
        return []

    plays = [
        "inside_run",
        "outside_run"
    ]

    if (
        offense in ["i_formation", "singleback"]
        and yards_to_go <= 2
    ):
        plays.append("qb_sneak")

    return plays


def count_similar_plays(
    history,
    candidate,
    group
):

    similar = history.copy()

    exact_features = [
        "qb_location",
        "n_offense_backfield",
        "defensive_linemen",
        "linebackers",
        "defensive_backs",
        "down"
    ]

    if group == "run":

        exact_features.append("play")

    else:

        exact_features += [
            "receiver_route",
            "is_play_action"
        ]

    for feature in exact_features:

        similar = similar[
            similar[feature] == candidate[feature]
        ]

    # Allow a difference of one defender in the box

    similar = similar[
        (
            similar["n_defense_box"]
            - candidate["n_defense_box"]
        ).abs() <= 1
    ]

    # Allow a difference of three yards to go

    similar = similar[
        (
            similar["ydstogo"]
            - candidate["ydstogo"]
        ).abs() <= 3
    ]

    comparable_count = len(similar)

    # Apply stricter filters for exact scenario matches

    exact = similar[
        similar["n_defense_box"]
        == candidate["n_defense_box"]
    ]

    exact = exact[
        (
            exact["ydstogo"]
            - candidate["ydstogo"]
        ).abs() <= 2
    ]

    exact = exact[
        (
            exact["yardline_100"]
            - candidate["yardline_100"]
        ).abs() <= 15
    ]

    if group == "pass":

        exact = exact[
            exact["blitz_group"]
            == candidate["blitz_group"]
        ]

        exact = exact[
            exact["coverage"]
            == candidate["coverage"]
        ]

    return len(exact), comparable_count


def predict_candidates(
    candidates,
    models,
    history,
    group
):

    if not candidates:
        return []

    X = pd.DataFrame(candidates)

    success = models["success"].predict_proba(X)[:, 1]

    yards = models["yards"].predict(X)

    epa = models["epa"].predict(X)

    results = []

    for i, candidate in enumerate(candidates):

        if group == "run":

            play = candidate["play"]

            name = RUN_NAMES[play]

        else:

            play = candidate["receiver_route"]

            name = PASS_NAMES[play]

            if candidate["is_play_action"]:

                name = "Play Action - " + name

        sample_size, comparable_count = count_similar_plays(
            history,
            candidate,
            group
        )

        results.append({
            "play": play,
            "name": name,
            "type": group,
            "success_probability": float(success[i]),
            "expected_yards": float(yards[i]),
            "expected_epa": float(epa[i]),
            "sample_size": sample_size,
            "comparable_count": comparable_count
        })

    return results


def recommend_advanced_plays(
    offense,
    defense,
    down,
    yards_to_go,
    yardline_100,
    blitzers,
    coverage,
    models,
    history,
    box_count=None,
    include_play_action=False,
    rank_by="success_probability"
):

    if offense not in OFFENSE_MAPPING:
        raise ValueError("Unsupported offensive formation")

    if defense not in DEFENSIVE_PERSONNEL:
        raise ValueError("Unsupported defensive formation")

    qb_location, backfield = OFFENSE_MAPPING[offense]

    dl, lb, db = DEFENSIVE_PERSONNEL[defense]

    if box_count is None:

        box_count = DEFENSE_MAPPING.get(
            defense,
            dl + lb
        )

    if coverage not in COVERAGES:
        raise ValueError("Unsupported coverage")

    if not 0 <= blitzers <= 11:
        raise ValueError("Invalid blitz count")

    if not 1 <= box_count <= 11:
        raise ValueError("Invalid box count")

    if down not in [1, 2, 3, 4]:
        raise ValueError("Invalid down")

    if not 1 <= yardline_100 <= 99:
        raise ValueError("Invalid field position")

    if not 1 <= yards_to_go <= yardline_100:
        raise ValueError("Invalid yards to go")

    if rank_by not in [
        "success_probability",
        "expected_yards",
        "expected_epa"
    ]:
        raise ValueError("Invalid ranking method")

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

    # Generate running play candidates

    run_candidates = []

    for play in get_run_options(
        offense,
        yards_to_go
    ):

        run_candidates.append({
            **common,
            "play": play
        })

    # Generate passing play candidates

    pass_candidates = []

    for route in PASS_NAMES:

        pass_candidates.append({
            **common,
            "receiver_route": route,
            "blitz_group": min(blitzers, 3),
            "coverage": coverage,
            "is_play_action": False
        })

        if (
            include_play_action
            and offense != "empty"
        ):

            pass_candidates.append({
                **common,
                "receiver_route": route,
                "blitz_group": min(blitzers, 3),
                "coverage": coverage,
                "is_play_action": True
            })

    # Predict running play outcomes

    run_results = predict_candidates(
        run_candidates,
        models["run"],
        history["run"],
        "run"
    )

    # Predict passing play outcomes

    pass_results = predict_candidates(
        pass_candidates,
        models["pass"],
        history["pass"],
        "pass"
    )

    # Rank running and passing plays separately

    run_results.sort(
        key=lambda result: result[rank_by],
        reverse=True
    )

    pass_results.sort(
        key=lambda result: result[rank_by],
        reverse=True
    )

    return {
        "run": run_results,
        "pass": pass_results
    }


def print_results(results):

    for group in ["run", "pass"]:

        print(f"\n{group.upper()} RECOMMENDATIONS\n")

        if not results[group]:

            print("No available plays.")
            continue

        for i, result in enumerate(
            results[group], 1
        ):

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
                f"   Exact Scenario Matches: "
                f"{result['sample_size']}"
            )

            print(
                f"   Comparable Historical Plays: "
                f"{result['comparable_count']}"
            )

            if result["sample_size"] < 10:

                print(
                    "   Limited exact scenario support"
                )

            if result["comparable_count"] < 20:

                print(
                    "   Limited comparable historical support"
                )

            print()


if __name__ == "__main__":

    models = load_advanced_models()

    history = load_advanced_history()

    offense = "shotgun"
    defense = "4-2-5"
    down = 3
    yards_to_go = 7
    yardline_100 = 60
    blitzers = 2
    coverage = "COVER_3"

    results = recommend_advanced_plays(
        offense=offense,
        defense=defense,
        down=down,
        yards_to_go=yards_to_go,
        yardline_100=yardline_100,
        blitzers=blitzers,
        coverage=coverage,
        models=models,
        history=history,
        include_play_action=False,
        rank_by="success_probability"
    )

    print(f"Offense: {offense}")
    print(f"Defense: {defense}")
    print(f"Down: {down}")
    print(f"Yards to Go: {yards_to_go}")
    print(f"Yards to End Zone: {yardline_100}")
    print(f"Blitzers: {blitzers}")
    print(f"Coverage: {coverage}")

    print_results(results)
