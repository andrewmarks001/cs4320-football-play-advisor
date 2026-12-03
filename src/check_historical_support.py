
import pandas as pd

from src.recommend_advanced_play import (
    load_advanced_history
)


history = load_advanced_history()

for group in ["run", "pass"]:

    df = history[group].copy()

    print(f"\n{group.upper()} DATA")
    print("Total plays:", len(df))

    print("\nBackfield counts by QB location:")

    print(pd.crosstab(
        df["qb_location"],
        df["n_offense_backfield"]
    ))

    filters = [
        ("qb_location", "S"),
        ("n_offense_backfield", 2),
        ("defensive_linemen", 4),
        ("linebackers", 3),
        ("defensive_backs", 4),
        ("n_defense_box", 7),
        ("down", 3)
    ]

    if group == "pass":

        filters += [
            ("blitz_group", 2),
            ("coverage", "COVER_1"),
            ("is_play_action", False)
        ]

    print("\nRemaining plays after each filter:")

    for column, value in filters:

        df = df[df[column] == value]

        print(f"{column} = {value}: {len(df)}")

    df = df[
        (df["ydstogo"] - 7).abs() <= 2
    ]

    print("Similar yards to go:", len(df))

    df = df[
        (df["yardline_100"] - 60).abs() <= 15
    ]

    print("Similar field position:", len(df))

    if group == "pass":

        print("\nRemaining receiver routes:")
        print(df["receiver_route"].value_counts())

    else:

        print("\nRemaining running plays:")
        print(df["play"].value_counts())
