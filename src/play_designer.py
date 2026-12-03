
from src.formations import (
    OFFENSIVE_FORMATIONS,
    DEFENSIVE_FORMATIONS
)

from src.recommend_advanced_play import (
    DEFENSIVE_PERSONNEL
)


EXTRA_DEFENSES = {
    "2-4-5": [
        (100, 103),
        (124, 103),
        (65, 80),
        (95, 80),
        (129, 80),
        (159, 80),
        (25, 95),
        (199, 95),
        (170, 65),
        (75, 40),
        (149, 40)
    ]
}


ROUTE_NAMES = {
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


BACKFIELD_COUNTS = {
    "shotgun": 1,
    "pistol": 1,
    "i_formation": 2,
    "singleback": 1,
    "empty": 0
}


BACKFIELD_ROUTES = [
    "flat",
    "wheel",
    "angle"
]


SUPPORTING_ROUTES = [
    "go",
    "cross",
    "out",
    "hitch_curl",
    "slant",
    "post",
    "corner",
    "dig"
]


CONCEPT_TYPES = {
    "success": {
        "name": "High Success Probability",
        "rank_by": "success_probability"
    },
    "yards": {
        "name": "Maximum Expected Yards",
        "rank_by": "expected_yards"
    },
    "epa": {
        "name": "Maximum Expected EPA",
        "rank_by": "expected_epa"
    }
}


def get_offensive_players(offense):

    positions = OFFENSIVE_FORMATIONS[offense]

    players = []

    line_names = [
        "LT",
        "LG",
        "C",
        "RG",
        "RT"
    ]

    for i in range(5):

        players.append({
            "name": line_names[i],
            "position": positions[i],
            "role": "offensive_line"
        })

    players.append({
        "name": "QB",
        "position": positions[5],
        "role": "quarterback"
    })

    backfield_count = BACKFIELD_COUNTS[offense]

    for i in range(backfield_count):

        if offense == "i_formation":

            name = "FB" if i == 0 else "RB"

        else:

            name = "RB"

        players.append({
            "name": name,
            "position": positions[6 + i],
            "role": "running_back"
        })

    receiver_positions = positions[
        6 + backfield_count:
    ]

    for i, position in enumerate(
        receiver_positions, 1
    ):

        players.append({
            "name": f"WR{i}",
            "position": position,
            "role": "receiver"
        })

    return players


def get_defensive_players(defense):

    if defense in EXTRA_DEFENSES:

        positions = EXTRA_DEFENSES[defense]

    else:

        positions = DEFENSIVE_FORMATIONS[defense]

    dl, lb, db = DEFENSIVE_PERSONNEL[defense]

    players = []

    for i in range(dl):

        players.append({
            "name": f"DL{i + 1}",
            "position": positions[i],
            "role": "defensive_line"
        })

    for i in range(lb):

        players.append({
            "name": f"LB{i + 1}",
            "position": positions[dl + i],
            "role": "linebacker"
        })

    for i in range(db):

        players.append({
            "name": f"DB{i + 1}",
            "position": positions[dl + lb + i],
            "role": "defensive_back"
        })

    return players


def generate_defensive_assignments(
    defense,
    blitzers,
    coverage
):

    players = get_defensive_players(defense)

    assignments = {}

    defensive_line = [
        player for player in players
        if player["role"] == "defensive_line"
    ]

    linebackers = [
        player for player in players
        if player["role"] == "linebacker"
    ]

    defensive_backs = [
        player for player in players
        if player["role"] == "defensive_back"
    ]

    for player in defensive_line:

        assignments[player["name"]] = {
            "type": "pass_rush"
        }

    # Prefer defenders close to the quarterback.

    blitz_candidates = sorted(
        linebackers,
        key=lambda player: abs(
            player["position"][0] - 112
        )
    )

    blitz_candidates += sorted(
        defensive_backs,
        key=lambda player: (
            112 - player["position"][1]
            + abs(player["position"][0] - 112)
        )
    )

    selected_blitzers = blitz_candidates[
        :min(blitzers, 3)
    ]

    blitzer_names = {
        player["name"]
        for player in selected_blitzers
    }

    for player in linebackers + defensive_backs:

        name = player["name"]

        if name in blitzer_names:

            assignments[name] = {
                "type": "blitz"
            }

        else:

            assignments[name] = {
                "type": "coverage",
                "coverage": coverage
            }

    return assignments


def get_eligible_receivers(players):

    return [
        player for player in players
        if player["role"] in [
            "receiver",
            "running_back"
        ]
    ]


def get_receiver_for_route(
    route,
    available_players
):

    if not available_players:
        return None

    if route in BACKFIELD_ROUTES:

        backs = [
            player for player in available_players
            if player["role"] == "running_back"
        ]

        if backs:
            return backs[0]

    receivers = [
        player for player in available_players
        if player["role"] == "receiver"
    ]

    if receivers:

        return max(
            receivers,
            key=lambda player: abs(
                player["position"][0] - 112
            )
        )

    return available_players[0]


def get_supporting_route(
    player,
    used_routes
):

    if player["role"] == "running_back":

        return "flat"

    for route in SUPPORTING_ROUTES:

        if route not in used_routes:

            return route

    return "go"


def generate_pass_concept(
    offense,
    defense,
    pass_results,
    blitzers,
    coverage,
    concept_type="success"
):

    if not pass_results:

        raise ValueError(
            "No passing predictions available."
        )

    concept = CONCEPT_TYPES[concept_type]

    rank_by = concept["rank_by"]

    ranked = sorted(
        pass_results,
        key=lambda result: result[rank_by],
        reverse=True
    )

    players = get_offensive_players(offense)

    available_players = get_eligible_receivers(
        players
    )

    assignments = {}

    used_routes = []

    featured_routes = []

    # Use the same play-action setting for the
    # entire concept.

    primary_play_action = ranked[0]["name"].startswith(
        "Play Action - "
    )

    ranked = [
        result for result in ranked
        if result["name"].startswith(
            "Play Action - "
        ) == primary_play_action
    ]

    # Assign the two highest-ranked distinct routes.

    for result in ranked:

        route = result["play"]

        if route in used_routes:
            continue

        player = get_receiver_for_route(
            route,
            available_players
        )

        if player is None:
            break

        priority = (
            "primary"
            if not featured_routes
            else "secondary"
        )

        assignments[player["name"]] = {
            "type": "route",
            "route": route,
            "priority": priority,
            "prediction": result
        }

        featured_routes.append({
            "player": player["name"],
            "route": route,
            "priority": priority,
            "prediction": result
        })

        used_routes.append(route)

        available_players.remove(player)

        if len(featured_routes) == 2:
            break

    # Keep a remaining running back in protection
    # when additional blitzers are anticipated.

    if blitzers >= 2:

        remaining_backs = [
            player for player in available_players
            if player["role"] == "running_back"
        ]

        if remaining_backs:

            blocker = remaining_backs[0]

            assignments[blocker["name"]] = {
                "type": "pass_block"
            }

            available_players.remove(blocker)

    # Assign complementary supporting routes.

    for player in available_players:

        route = get_supporting_route(
            player,
            used_routes
        )

        assignments[player["name"]] = {
            "type": "route",
            "route": route,
            "priority": "support"
        }

        used_routes.append(route)

    # Assign the offensive line and quarterback.

    for player in players:

        if player["role"] == "offensive_line":

            assignments[player["name"]] = {
                "type": "pass_block"
            }

        elif player["role"] == "quarterback":

            assignments[player["name"]] = {
                "type": "quarterback",
                "play_action": primary_play_action
            }

    defensive_assignments = (
        generate_defensive_assignments(
            defense,
            blitzers,
            coverage
        )
    )

    return {
        "name": concept["name"],
        "type": "pass",
        "offense": offense,
        "defense": defense,
        "coverage": coverage,
        "blitzers": blitzers,
        "play_action": primary_play_action,
        "offensive_players": players,
        "defensive_players": get_defensive_players(
            defense
        ),
        "offensive_assignments": assignments,
        "defensive_assignments": defensive_assignments,
        "featured_routes": featured_routes
    }


def generate_run_concept(
    offense,
    defense,
    run_result,
    blitzers,
    coverage
):

    players = get_offensive_players(offense)

    assignments = {}

    play = run_result["play"]

    running_backs = [
        player for player in players
        if player["role"] == "running_back"
    ]

    if play == "qb_sneak":

        ball_carrier = "QB"

    elif running_backs:

        ball_carrier = running_backs[-1]["name"]

    else:

        ball_carrier = "QB"

    for player in players:

        name = player["name"]

        if name == ball_carrier:

            assignments[name] = {
                "type": "run",
                "play": play
            }

        elif player["role"] == "quarterback":

            assignments[name] = {
                "type": "handoff"
            }

        elif player["role"] == "receiver":

            assignments[name] = {
                "type": "receiver_block"
            }

        else:

            assignments[name] = {
                "type": "run_block"
            }

    return {
        "name": run_result["name"],
        "type": "run",
        "offense": offense,
        "defense": defense,
        "coverage": coverage,
        "blitzers": blitzers,
        "offensive_players": players,
        "defensive_players": get_defensive_players(
            defense
        ),
        "offensive_assignments": assignments,
        "defensive_assignments":
            generate_defensive_assignments(
                defense,
                blitzers,
                coverage
            ),
        "ball_carrier": ball_carrier,
        "prediction": run_result
    }


def generate_play_concepts(
    offense,
    defense,
    results,
    blitzers,
    coverage
):

    concepts = []

    if results["pass"]:

        for concept_type in CONCEPT_TYPES:

            concepts.append(
                generate_pass_concept(
                    offense=offense,
                    defense=defense,
                    pass_results=results["pass"],
                    blitzers=blitzers,
                    coverage=coverage,
                    concept_type=concept_type
                )
            )

    for run_result in results["run"]:

        concepts.append(
            generate_run_concept(
                offense=offense,
                defense=defense,
                run_result=run_result,
                blitzers=blitzers,
                coverage=coverage
            )
        )

    return concepts


def print_concept(concept):

    print("\n" + "=" * 50)

    print(concept["name"])

    print("=" * 50)

    print("\nOFFENSIVE ASSIGNMENTS")

    for player, assignment in (
        concept["offensive_assignments"].items()
    ):

        assignment_type = assignment["type"]

        if assignment_type == "route":

            route = ROUTE_NAMES[
                assignment["route"]
            ]

            priority = assignment["priority"]

            print(
                f"{player}: {route} "
                f"({priority})"
            )

        elif assignment_type == "run":

            print(
                f"{player}: {assignment['play']}"
            )

        else:

            print(
                f"{player}: {assignment_type}"
            )

    print("\nDEFENSIVE ASSIGNMENTS")

    for player, assignment in (
        concept["defensive_assignments"].items()
    ):

        print(
            f"{player}: {assignment['type']}"
        )

    if concept["type"] == "pass":

        print("\nFEATURED ROUTE PREDICTIONS")

        for route in concept["featured_routes"]:

            prediction = route["prediction"]

            print(
                f"{route['player']} - "
                f"{ROUTE_NAMES[route['route']]}"
            )

            print(
                f"Success: "
                f"{prediction['success_probability']:.2%}"
            )

            print(
                f"Expected Yards: "
                f"{prediction['expected_yards']:.2f}"
            )

            print(
                f"Expected EPA: "
                f"{prediction['expected_epa']:+.3f}"
            )


if __name__ == "__main__":

    from src.recommend_advanced_play import (
        load_advanced_models,
        load_advanced_history,
        recommend_advanced_plays
    )

    models = load_advanced_models()

    history = load_advanced_history()

    offense = "shotgun"
    defense = "4-2-5"
    blitzers = 2
    coverage = "COVER_3"

    results = recommend_advanced_plays(
        offense=offense,
        defense=defense,
        down=3,
        yards_to_go=7,
        yardline_100=60,
        blitzers=blitzers,
        coverage=coverage,
        models=models,
        history=history,
        include_play_action=False
    )

    concepts = generate_play_concepts(
        offense=offense,
        defense=defense,
        results=results,
        blitzers=blitzers,
        coverage=coverage
    )

    for concept in concepts:

        print_concept(concept)
