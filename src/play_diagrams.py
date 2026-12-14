
import matplotlib.pyplot as plt

from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D

from src.play_designer import ROUTE_NAMES


FIELD_COLOR = "#20583b"
PRIMARY_COLOR = "#fde047"
SECONDARY_COLOR = "#7dd3fc"
SUPPORT_COLOR = "#ffffff"
DEFENSE_COLOR = "#fb7185"
BLOCK_COLOR = "#cbd5e1"
LOS = 112
CENTER = 112


ROUTE_PATHS = {
    "slant": [
        (0, 0),
        (0, -12),
        (40, -48)
    ],

    "hitch_curl": [
        (0, 0),
        (0, -48),
        (8, -36)
    ],

    "out": [
        (0, 0),
        (0, -45),
        (-30, -45)
    ],

    "cross": [
        (0, 0),
        (0, -25),
        (110, -25)
    ],

    "dig": [
        (0, 0),
        (0, -65),
        (75, -65)
    ],

    "go": [
        (0, 0),
        (0, -105)
    ],

    "post": [
        (0, 0),
        (0, -55),
        (55, -105)
    ],

    "corner": [
        (0, 0),
        (0, -45),
        (-35, -90)
    ],

    "screen": [
        (0, 0),
        (8, 10),
        (-15, 10)
    ],

    "flat": [
        (0, 0),
        (-25, -15),
        (-65, -35)
    ],

    "wheel": [
        (0, 0),
        (-30, -15),
        (-50, -40),
        (-50, -115)
    ],

    "angle": [
        (0, 0),
        (-25, -20),
        (25, -60)
    ]
}


def draw_field(ax, yards_to_go, yardline_100=60):
    top, bottom = -20, 205
    units_per_yard = 4
    opponent_goal = LOS - yardline_100 * units_per_yard
    own_goal = opponent_goal + 100 * units_per_yard

    ax.set_facecolor(FIELD_COLOR)
    ax.set_xlim(-25, 249)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    for yards in range(101):
        y = opponent_goal + yards * units_per_yard
        if not top < y < bottom:
            continue

        if yards % 5 == 0:
            ax.hlines(y, -20, 244, color="white", alpha=0.24, linewidth=0.8)

        if 0 < yards < 100:
            for x in (92, 132):
                ax.hlines(y, x - 2, x + 2, color="white", alpha=0.30, linewidth=0.7)

        if yards % 10 == 0 and 0 < yards < 100:
            label = str(min(yards, 100 - yards))
            for x in (-14, 238):
                ax.text(x, y + 1, label, ha="center", va="top",
                        color="white", alpha=0.85, fontsize=6)

    end_zone_depth = 10 * units_per_yard
    end_zones = (
        (opponent_goal - end_zone_depth, opponent_goal, opponent_goal, "OPPONENT END ZONE"),
        (own_goal, own_goal + end_zone_depth, own_goal, "OWN END ZONE")
    )
    for start, end, goal, label in end_zones:
        visible_start, visible_end = max(start, top), min(end, bottom)
        if visible_start < visible_end:
            ax.fill_betweenx([visible_start, visible_end], -20, 244,
                             color="#153e30", zorder=0)
            ax.text(CENTER, (visible_start + visible_end) / 2, label,
                    color="white", alpha=0.85, fontsize=8, ha="center", va="center")
        if top <= goal <= bottom:
            ax.hlines(goal, -20, 244, color="white", linewidth=1.8)

    ax.vlines([-20, 244], top, bottom, color="white", linewidth=2)

    ax.axhline(LOS, color="#60a5fa", linestyle="--", linewidth=1.5)
    ax.text(-17, LOS + 7, "LOS", color="#93c5fd", fontsize=7)

    target = LOS - yards_to_go * units_per_yard
    goal_to_go = yards_to_go == yardline_100
    target_label = f"{'GOAL TO GO' if goal_to_go else 'LINE TO GAIN'} · {yards_to_go} YD"
    if target >= top:
        ax.hlines(target, -20, 244, color=PRIMARY_COLOR, linestyle="--", linewidth=1.3)
        ax.text(-17, target + 4, target_label, color=PRIMARY_COLOR, fontsize=7, va="top")
    else:
        ax.text(-17, top + 3, f"↑ {target_label}", color=PRIMARY_COLOR, fontsize=7, va="top")

    if opponent_goal <= top:
        ax.text(238, top + 3, f"↑ END ZONE · {yardline_100} YD",
                color="white", fontsize=7, ha="right", va="top")


def draw_arrow_path(
    ax,
    points,
    color,
    linewidth=2,
    linestyle="-",
    alpha=1
):

    if len(points) < 2:
        return

    if len(points) > 2:

        xs = [point[0] for point in points[:-1]]
        ys = [point[1] for point in points[:-1]]

        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=alpha,
            solid_capstyle="round",
            zorder=3
        )

    arrow = FancyArrowPatch(
        points[-2],
        points[-1],
        arrowstyle="-|>",
        mutation_scale=12,
        color=color,
        linewidth=linewidth,
        linestyle=linestyle,
        alpha=alpha,
        shrinkA=0,
        shrinkB=0,
        zorder=3
    )

    ax.add_patch(arrow)


def get_route_points(position, route):

    x, y = position

    # Mirror routes so inside-breaking routes
    # move toward the middle of the field.

    direction = 1 if x < CENTER else -1

    points = []

    for dx, dy in ROUTE_PATHS[route]:

        new_x = x + dx * direction
        new_y = y + dy

        # Keep routes inside the visible field.

        new_x = max(-15, min(239, new_x))
        new_y = max(-15, min(200, new_y))

        points.append((new_x, new_y))

    return points


def draw_receiver_route(
    ax,
    player,
    assignment
):

    route = assignment["route"]

    priority = assignment["priority"]

    colors = {
        "primary": PRIMARY_COLOR,
        "secondary": SECONDARY_COLOR,
        "support": SUPPORT_COLOR
    }

    color = colors[priority]

    linewidth = (
        2.5 if priority != "support" else 1.4
    )

    alpha = (
        1 if priority != "support" else 0.75
    )

    points = get_route_points(
        player["position"],
        route
    )

    draw_arrow_path(
        ax,
        points,
        color,
        linewidth=linewidth,
        alpha=alpha
    )

    if priority != "support":

        x, y = points[-1]

        ax.text(
            x,
            y - 5,
            ROUTE_NAMES[route],
            color=color,
            fontsize=8,
            fontweight="bold",
            ha="center",
            bbox={
                "facecolor": FIELD_COLOR,
                "edgecolor": "none",
                "alpha": 0.85,
                "pad": 1.5
            },
            zorder=6
        )


def draw_block(
    ax,
    position,
    block_type
):

    x, y = position

    if block_type == "pass_block":

        end_x = x
        end_y = y - 8

    elif block_type == "receiver_block":

        end_x = x
        end_y = y - 14

    else:

        end_x = x + 4
        end_y = y - 12

    ax.plot(
        [x, end_x],
        [y, end_y],
        color=BLOCK_COLOR,
        linewidth=1.7,
        zorder=3
    )

    # T-shaped blocking symbol

    ax.plot(
        [end_x - 4, end_x + 4],
        [end_y, end_y],
        color=BLOCK_COLOR,
        linewidth=2,
        zorder=3
    )


def draw_run_path(
    ax,
    position,
    play
):

    x, y = position

    direction = 1 if x >= CENTER else -1

    if play == "inside_run":

        points = [
            (x, y),
            (CENTER + 6, LOS + 15),
            (CENTER + 6, LOS - 10),
            (CENTER + 12, LOS - 55)
        ]

    elif play == "outside_run":

        points = [
            (x, y),
            (x + 25 * direction, y - 12),
            (CENTER + 50 * direction, LOS + 8),
            (CENTER + 65 * direction, LOS - 15),
            (CENTER + 65 * direction, LOS - 65)
        ]

    else:

        points = [
            (x, y),
            (CENTER + 4, LOS),
            (CENTER + 4, LOS - 18)
        ]

    draw_arrow_path(
        ax,
        points,
        PRIMARY_COLOR,
        linewidth=3
    )


def draw_defensive_rush(
    ax,
    player,
    quarterback_position,
    assignment_type
):

    x, y = player["position"]

    qb_x, qb_y = quarterback_position

    is_blitz = assignment_type == "blitz"

    # Bend rush paths toward the quarterback.

    middle_x = (
        x + (qb_x - x) * 0.35
    )

    middle_y = LOS + 12

    points = [
        (x, y),
        (middle_x, middle_y),
        (qb_x, qb_y)
    ]

    draw_arrow_path(
        ax,
        points,
        DEFENSE_COLOR,
        linewidth=2.3 if is_blitz else 1.3,
        linestyle="--" if is_blitz else "-",
        alpha=0.95 if is_blitz else 0.55
    )


def draw_coverage(
    ax,
    player,
    coverage
):

    x, y = player["position"]

    if coverage in ["COVER_0", "COVER_1", "2_MAN"]:

        # A short illustrative movement arrow.
        # Exact man assignments are not available.

        target_x = x
        target_y = min(y + 10, LOS - 5)

    else:

        target_x = x + (CENTER - x) * 0.10
        target_y = max(y - 15, -10)

    draw_arrow_path(
        ax,
        [
            (x, y),
            (target_x, target_y)
        ],
        DEFENSE_COLOR,
        linewidth=1,
        linestyle=":",
        alpha=0.55
    )


def draw_offensive_player(
    ax,
    player,
    assignment
):

    x, y = player["position"]

    color = "white"

    if assignment["type"] == "route":

        if assignment["priority"] == "primary":

            color = PRIMARY_COLOR

        elif assignment["priority"] == "secondary":

            color = SECONDARY_COLOR

    if assignment["type"] == "run":

        color = PRIMARY_COLOR

    circle = Circle(
        (x, y),
        radius=3.8,
        facecolor=FIELD_COLOR,
        edgecolor=color,
        linewidth=1.7,
        zorder=5
    )

    ax.add_patch(circle)

    ax.text(
        x,
        y + 8,
        player["name"],
        color=color,
        fontsize=6.5,
        ha="center",
        va="center",
        zorder=6
    )


def draw_defensive_player(
    ax,
    player,
    assignment
):

    x, y = player["position"]

    is_blitz = assignment["type"] == "blitz"

    color = (
        "#ff375f" if is_blitz else DEFENSE_COLOR
    )

    ax.plot(
        [x - 3.5, x + 3.5],
        [y - 3.5, y + 3.5],
        color=color,
        linewidth=2.3 if is_blitz else 1.7,
        zorder=5
    )

    ax.plot(
        [x - 3.5, x + 3.5],
        [y + 3.5, y - 3.5],
        color=color,
        linewidth=2.3 if is_blitz else 1.7,
        zorder=5
    )

    ax.text(
        x,
        y - 7,
        player["name"],
        color=color,
        fontsize=6.5,
        ha="center",
        zorder=6
    )


def draw_handoff(
    ax,
    quarterback_position,
    running_back_position
):

    draw_arrow_path(
        ax,
        [
            quarterback_position,
            running_back_position
        ],
        "#fbbf24",
        linewidth=1.5,
        linestyle=":"
    )


def draw_play_action(
    ax,
    quarterback_position,
    running_back_position
):

    draw_arrow_path(
        ax,
        [
            quarterback_position,
            running_back_position
        ],
        "#fbbf24",
        linewidth=1.5,
        linestyle=":"
    )

    x, y = running_back_position

    ax.text(
        x + 8,
        y + 10,
        "Run fake",
        color="#fbbf24",
        fontsize=7
    )


def draw_play(
    concept,
    yards_to_go=10,
    show_rush=True,
    show_coverage=False,
    show_blocking=True,
    *,
    yardline_100=60
):

    fig, ax = plt.subplots(
        figsize=(11, 9)
    )

    fig.patch.set_facecolor(FIELD_COLOR)

    draw_field(ax, yards_to_go, yardline_100)

    offensive_players = concept[
        "offensive_players"
    ]

    defensive_players = concept[
        "defensive_players"
    ]

    offensive_assignments = concept[
        "offensive_assignments"
    ]

    defensive_assignments = concept[
        "defensive_assignments"
    ]

    quarterback = next(
        player
        for player in offensive_players
        if player["name"] == "QB"
    )

    quarterback_position = quarterback[
        "position"
    ]

    # Draw defensive movements first.

    for player in defensive_players:

        assignment = defensive_assignments[
            player["name"]
        ]

        assignment_type = assignment["type"]

        if assignment_type in [
            "pass_rush",
            "blitz"
        ]:

            if show_rush:

                draw_defensive_rush(
                    ax,
                    player,
                    quarterback_position,
                    assignment_type
                )

        elif (
            assignment_type == "coverage"
            and show_coverage
        ):

            draw_coverage(
                ax,
                player,
                concept["coverage"]
            )

    # Draw offensive movements.

    for player in offensive_players:

        assignment = offensive_assignments[
            player["name"]
        ]

        assignment_type = assignment["type"]

        if assignment_type == "route":

            draw_receiver_route(
                ax,
                player,
                assignment
            )

        elif assignment_type in [
            "pass_block",
            "run_block",
            "receiver_block"
        ]:

            if show_blocking:

                draw_block(
                    ax,
                    player["position"],
                    assignment_type
                )

        elif assignment_type == "run":

            draw_run_path(
                ax,
                player["position"],
                assignment["play"]
            )

    # Draw handoff for running plays.

    if concept["type"] == "run":

        ball_carrier = next(
            player
            for player in offensive_players
            if player["name"] == concept[
                "ball_carrier"
            ]
        )

        if ball_carrier["name"] != "QB":

            draw_handoff(
                ax,
                quarterback_position,
                ball_carrier["position"]
            )

    # Draw play-action fake.

    if concept.get("play_action", False):

        running_backs = [
            player
            for player in offensive_players
            if player["role"] == "running_back"
        ]

        if running_backs:

            draw_play_action(
                ax,
                quarterback_position,
                running_backs[-1]["position"]
            )

    # Draw player symbols above the paths.

    for player in offensive_players:

        draw_offensive_player(
            ax,
            player,
            offensive_assignments[
                player["name"]
            ]
        )

    for player in defensive_players:

        draw_defensive_player(
            ax,
            player,
            defensive_assignments[
                player["name"]
            ]
        )

    # Diagram title

    offense_name = concept[
        "offense"
    ].replace("_", " ").title()

    defense_name = concept["defense"]

    coverage_name = concept[
        "coverage"
    ].replace("_", " ").title()

    blitz_label = (
        "3+" if concept["blitzers"] >= 3
        else str(concept["blitzers"])
    )

    ax.set_title(
        f"{concept['name']}\n"
        f"{offense_name} vs. {defense_name} | "
        f"{coverage_name} | "
        f"{blitz_label} anticipated blitzers",
        color="white",
        fontsize=13,
        fontweight="bold",
        pad=15
    )

    # Diagram legend

    legend_items = []

    if concept["type"] == "pass":

        legend_items.extend([
            Line2D(
                [0], [0],
                color=PRIMARY_COLOR,
                linewidth=2.5,
                label="Primary route"
            ),
            Line2D(
                [0], [0],
                color=SECONDARY_COLOR,
                linewidth=2.5,
                label="Secondary route"
            ),
            Line2D(
                [0], [0],
                color=SUPPORT_COLOR,
                linewidth=1.5,
                label="Supporting route"
            )
        ])

    else:

        legend_items.append(
            Line2D(
                [0], [0],
                color=PRIMARY_COLOR,
                linewidth=2.5,
                label="Ball carrier"
            )
        )

    if show_rush:

        legend_items.extend([
            Line2D(
                [0], [0],
                color=DEFENSE_COLOR,
                linewidth=1.5,
                label="Defensive rush"
            ),
            Line2D(
                [0], [0],
                color=DEFENSE_COLOR,
                linewidth=2,
                linestyle="--",
                label="Additional blitz"
            )
        ])

    if show_blocking:

        legend_items.append(
            Line2D(
                [0], [0],
                color=BLOCK_COLOR,
                linewidth=2,
                label="Blocking"
            )
        )

    if show_coverage:

        legend_items.append(
            Line2D(
                [0], [0],
                color=DEFENSE_COLOR,
                linestyle=":",
                label="Coverage movement"
            )
        )

    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        facecolor=FIELD_COLOR,
        edgecolor="none",
        labelcolor="white",
        fontsize=8
    )

    fig.tight_layout()

    return fig


if __name__ == "__main__":

    from pathlib import Path

    from src.play_designer import (
        generate_play_concepts
    )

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
        history=history
    )

    concepts = generate_play_concepts(
        offense=offense,
        defense=defense,
        results=results,
        blitzers=blitzers,
        coverage=coverage
    )

    output = Path("results/play_diagrams")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    for i, concept in enumerate(concepts, 1):

        fig = draw_play(
            concept,
            yards_to_go=7,
            yardline_100=60
        )

        filename = (
            concept["name"]
            .lower()
            .replace(" ", "_")
        )

        path = output / f"{i}_{filename}.png"

        fig.savefig(
            path,
            dpi=180,
            bbox_inches="tight",
            facecolor=fig.get_facecolor()
        )

        plt.close(fig)

        print(f"Saved {path}")
