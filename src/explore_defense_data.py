
import pandas as pd

from src.load_nfl_data import BASE_URL, SEASONS


for season in SEASONS:

    print(f"\nChecking {season} data...")

    urls = {
        "Play-by-play":
            f"{BASE_URL}/pbp/"
            f"play_by_play_{season}.parquet",

        "FTN Charting":
            f"{BASE_URL}/ftn_charting/"
            f"ftn_charting_{season}.parquet",

        "Participation":
            f"{BASE_URL}/pbp_participation/"
            f"pbp_participation_{season}.parquet"
    }

    keywords = [
        "blitz",
        "rush",
        "defense",
        "coverage",
        "personnel",
        "pressure",
        "formation"
    ]

    for name, url in urls.items():

        print(f"\n{name}")

        try:

            df = pd.read_parquet(url)

            columns = [
                column for column in df.columns
                if any(
                    keyword in column.lower()
                    for keyword in keywords
                )
            ]

            for column in columns:

                print(f"\n{column}")

                print(
                    df[column]
                    .value_counts(dropna=False)
                    .head(10)
                )

        except Exception as error:

            print(error)
