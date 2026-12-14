"""Clock and score strategy for choosing among modeled offensive plays."""


def choose_play_strategy(quarter, seconds_left, score_margin, down, yards_to_go):
    """Return a preferred play type, ranking metric, and explanation."""
    if quarter == 4 and score_margin > 0 and seconds_left <= 180:
        if down <= 2:
            return (
                "run", "success_probability",
                "Protect the late lead and keep the clock moving."
            )
        if yards_to_go <= 2:
            return (
                None, "success_probability",
                "Prioritize a short conversion to keep possession and run down the clock."
            )

    if quarter == 4 and score_margin < 0:
        # A deficit larger than eight points requires multiple possessions.
        urgency_window = 300 if score_margin < -8 else 120
        if seconds_left <= urgency_window:
            if down >= 3 and yards_to_go <= 2 and seconds_left > 30:
                return (
                    None, "success_probability",
                    "Prioritize the short conversion to keep the scoring drive alive."
                )
            return (
                "pass", "expected_yards",
                "Trail late in the game. Favor a pass that can gain yards quickly."
            )

    if quarter == 2 and score_margin <= 0 and seconds_left <= 60:
        if down <= 2 or yards_to_go > 2:
            return (
                "pass", "expected_yards",
                "Favor a pass to gain ground before halftime."
            )

    return None, None, None
