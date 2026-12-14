
from io import BytesIO

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

from src.predict import (
    load_formation_model,
    predict_formation
)

from src.dataset import OFFENSE_CLASSES

from src.recommend_play import DEFENSE_MAPPING

from src.recommend_play_type import (
    load_play_type_models,
    recommend_play_type
)

from src.recommend_advanced_play import (
    DEFENSIVE_PERSONNEL,
    COVERAGES,
    load_advanced_models,
    load_advanced_history,
    recommend_advanced_plays
)

from src.play_designer import (
    generate_play_concepts,
    ROUTE_NAMES
)

from src.play_diagrams import draw_play
from src.game_situation import choose_play_strategy


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Football Play Advisor",
    page_icon="🏈",
    layout="wide"
)


OFFENSE_NAMES = {
    "shotgun": "Shotgun",
    "pistol": "Pistol",
    "i_formation": "I-Formation",
    "singleback": "Singleback",
    "empty": "Empty"
}


COVERAGE_NAMES = {
    "COVER_0": "Cover 0",
    "COVER_1": "Cover 1",
    "COVER_2": "Cover 2",
    "COVER_3": "Cover 3",
    "COVER_4": "Cover 4",
    "COVER_6": "Cover 6",
    "COVER_9": "Cover 9",
    "2_MAN": "2 Man",
    "COMBO": "Combination Coverage",
    "PREVENT": "Prevent"
}


RANKING_OPTIONS = {
    "Success Probability": "success_probability",
    "Expected Yards": "expected_yards",
    "Expected EPA": "expected_epa"
}


CONCEPT_NAMES = {
    "success_probability": "High Success Probability",
    "expected_yards": "Maximum Expected Yards",
    "expected_epa": "Maximum Expected EPA"
}


# --------------------------------------------------
# LOAD MODELS AND DATA
# --------------------------------------------------

@st.cache_resource
def get_formation_model():
    return load_formation_model()


@st.cache_resource
def get_advanced_models():
    return load_advanced_models()


@st.cache_resource
def get_play_type_models():
    return load_play_type_models()


@st.cache_data
def get_history():
    return load_advanced_history()


# --------------------------------------------------
# FORMATTING FUNCTIONS
# --------------------------------------------------

def format_field_position(yardline):

    if yardline == 50:
        return "50-yard line"

    if yardline > 50:
        return f"Own {100 - yardline}"

    return f"Opponent {yardline}"


def format_down(down):

    return {
        1: "1st",
        2: "2nd",
        3: "3rd",
        4: "4th"
    }[down]


def format_prediction(result, rank_by):

    if rank_by == "success_probability":
        return f"{result[rank_by]:.2%}"

    if rank_by == "expected_epa":
        return f"{result[rank_by]:+.3f}"

    return f"{result[rank_by]:.2f}"


def display_support(prediction):

    st.write(
        f"Scenario Matches: "
        f"{prediction['sample_size']}"
    )

    st.write(
        f"Comparable Historical Plays: "
        f"{prediction['comparable_count']}"
    )

    if prediction["sample_size"] < 10:

        st.caption(
            "Limited close scenario support."
        )

    if prediction["comparable_count"] < 20:

        st.caption(
            "Limited comparable historical support."
        )


def display_metrics(result):

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Success Probability",
        f"{result['success_probability']:.2%}"
    )

    col2.metric(
        "Expected Yards",
        f"{result['expected_yards']:.2f}"
    )

    col3.metric(
        "Expected EPA",
        f"{result['expected_epa']:+.3f}"
    )


# --------------------------------------------------
# DISPLAY RECOMMENDATIONS
# --------------------------------------------------

def display_recommendations(
    results,
    title,
    rank_by
):

    st.subheader(title)

    if not results:

        st.info(
            "No eligible plays for this formation."
        )

        return

    best = results[0]

    st.caption("Highest-ranked model estimate")

    st.markdown(f"### {best['name']}")

    display_metrics(best)

    if best["sample_size"] < 10:

        st.warning(
            "Limited historical support for "
            "this specific scenario."
        )

    table = []

    for rank, result in enumerate(results, 1):

        table.append({
            "Rank": rank,
            "Play": result["name"],
            "Success": result["success_probability"],
            "Expected Yards": result["expected_yards"],
            "Expected EPA": result["expected_epa"],
            "Scenario Matches": result["sample_size"],
            "Comparable Plays": result["comparable_count"]
        })

    df = pd.DataFrame(table)

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Success": st.column_config.NumberColumn(
                "Success",
                format="percent"
            ),
            "Expected Yards": st.column_config.NumberColumn(
                "Expected Yards",
                format="%.2f"
            ),
            "Expected EPA": st.column_config.NumberColumn(
                "Expected EPA",
                format="%.3f"
            )
        }
    )

    chart_columns = {
        "success_probability": "Success",
        "expected_yards": "Expected Yards",
        "expected_epa": "Expected EPA"
    }

    st.bar_chart(
        df.set_index("Play")[chart_columns[rank_by]],
        horizontal=True
    )

    with st.expander("View Individual Play Details"):

        for result in results:

            st.markdown(f"**{result['name']}**")

            st.progress(
                result["success_probability"]
            )

            st.write(
                f"Success Probability: "
                f"{result['success_probability']:.2%}"
            )

            st.write(
                f"Expected Yards: "
                f"{result['expected_yards']:.2f}"
            )

            st.write(
                f"Expected EPA: "
                f"{result['expected_epa']:+.3f}"
            )

            display_support(result)

            st.divider()


# --------------------------------------------------
# DISPLAY FEATURED ROUTES
# --------------------------------------------------

def display_featured_route(featured):

    prediction = featured["prediction"]

    priority = featured["priority"].title()

    route_name = ROUTE_NAMES[featured["route"]]

    st.markdown(f"#### {priority} Route")

    st.write(
        f"**{featured['player']} — {route_name}**"
    )

    st.metric(
        "Success Probability",
        f"{prediction['success_probability']:.2%}"
    )

    st.write(
        f"Expected Yards: "
        f"{prediction['expected_yards']:.2f}"
    )

    st.write(
        f"Expected EPA: "
        f"{prediction['expected_epa']:+.3f}"
    )

    display_support(prediction)


# --------------------------------------------------
# DISPLAY PLAYER ASSIGNMENTS
# --------------------------------------------------

def display_assignments(concept):

    offense_table = []

    for player, assignment in concept[
        "offensive_assignments"
    ].items():

        assignment_type = assignment["type"]

        if assignment_type == "route":

            description = ROUTE_NAMES[
                assignment["route"]
            ]

            description += (
                f" ({assignment['priority']})"
            )

        elif assignment_type == "run":

            description = (
                assignment["play"]
                .replace("_", " ")
                .title()
            )

        elif assignment_type == "quarterback":

            description = (
                "Play Action"
                if assignment.get("play_action")
                else "Quarterback"
            )

        else:

            description = (
                assignment_type
                .replace("_", " ")
                .title()
            )

        offense_table.append({
            "Player": player,
            "Assignment": description
        })

    defense_table = []

    for player, assignment in concept[
        "defensive_assignments"
    ].items():

        description = (
            assignment["type"]
            .replace("_", " ")
            .title()
        )

        if assignment["type"] == "coverage":

            coverage = assignment.get(
                "coverage",
                concept["coverage"]
            )

            description = COVERAGE_NAMES.get(
                coverage,
                coverage
            )

        defense_table.append({
            "Player": player,
            "Assignment": description
        })

    offense_col, defense_col = st.columns(2)

    with offense_col:

        st.markdown("**Offensive Assignments**")

        st.dataframe(
            pd.DataFrame(offense_table),
            hide_index=True,
            use_container_width=True
        )

    with defense_col:

        st.markdown("**Defensive Assignments**")

        st.dataframe(
            pd.DataFrame(defense_table),
            hide_index=True,
            use_container_width=True
        )


# --------------------------------------------------
# AUTOMATIC CONCEPT SELECTION
# --------------------------------------------------

def select_recommended_concept(
    concepts,
    play_type,
    rank_by
):

    if play_type == "run":

        run_concepts = [
            concept for concept in concepts
            if concept["type"] == "run"
        ]

        if run_concepts:

            return max(
                run_concepts,
                key=lambda concept: (
                    concept["prediction"][rank_by]
                )
            )

    elif play_type == "pass":

        desired_name = CONCEPT_NAMES[rank_by]

        for concept in concepts:

            if (
                concept["type"] == "pass"
                and concept["name"] == desired_name
            ):

                return concept

    return None


# --------------------------------------------------
# PAGE HEADING
# --------------------------------------------------

st.title("🏈 Football Play Advisor")

st.write(
    "Analyze football formations, recommend "
    "running or passing plays, and automatically "
    "generate visual offensive play concepts "
    "using historical NFL data and machine learning."
)


try:

    models = get_advanced_models()

    play_type_models = get_play_type_models()

    history = get_history()

except Exception as error:

    st.error(
        f"Unable to load prediction models: {error}"
    )

    st.stop()


# --------------------------------------------------
# SECTION 1: FORMATION SELECTION
# --------------------------------------------------

st.header("1. Formation Selection")

input_method = st.radio(
    "How would you like to select formations?",
    [
        "Select Manually",
        "Upload Formation Image"
    ],
    horizontal=True
)

default_offense = "shotgun"

default_defense = "4-3"


if input_method == "Upload Formation Image":

    uploaded_file = st.file_uploader(
        "Upload a football formation diagram",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is None:

        st.info(
            "Upload an image to detect formations."
        )

        st.stop()

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        formation_model = get_formation_model()

        prediction = predict_formation(
            image,
            formation_model
        )

    except Exception as error:

        st.error(
            f"Formation prediction failed: {error}"
        )

        st.stop()

    default_offense = prediction["offense"]

    default_defense = prediction["defense"]

    image_col, prediction_col = st.columns(2)

    with image_col:

        st.image(
            image,
            caption="Uploaded Formation",
            width=350
        )

    with prediction_col:

        st.markdown("### Detected Formations")

        st.metric(
            "Offensive Formation",
            OFFENSE_NAMES[default_offense]
        )

        st.caption(
            f"Model confidence: "
            f"{prediction['offense_confidence']:.1%}"
        )

        st.metric(
            "Defensive Formation",
            default_defense
        )

        st.caption(
            f"Model confidence: "
            f"{prediction['defense_confidence']:.1%}"
        )

        st.info(
            "You can manually correct either "
            "formation below."
        )


offense_col, defense_col = st.columns(2)

defense_options = list(
    DEFENSIVE_PERSONNEL.keys()
)

with offense_col:

    offense = st.selectbox(
        "Offensive Formation",
        OFFENSE_CLASSES,
        index=OFFENSE_CLASSES.index(
            default_offense
        ),
        format_func=lambda x: OFFENSE_NAMES[x],
        key=f"offense_{input_method}_{default_offense}"
    )

with defense_col:

    defense = st.selectbox(
        "Defensive Formation",
        defense_options,
        index=defense_options.index(
            default_defense
        ),
        key=f"defense_{input_method}_{default_defense}"
    )


dl, lb, db = DEFENSIVE_PERSONNEL[defense]

col1, col2, col3 = st.columns(3)

col1.metric("Defensive Linemen", dl)

col2.metric("Linebackers", lb)

col3.metric("Defensive Backs", db)


# --------------------------------------------------
# SECTION 2: DEFENSIVE STRATEGY
# --------------------------------------------------

st.divider()

st.header("2. Defensive Strategy")

defense_col1, defense_col2, defense_col3 = (
    st.columns(3)
)

with defense_col1:

    box_count = st.number_input(
        "Defenders in the Box",
        min_value=1,
        max_value=11,
        value=DEFENSE_MAPPING.get(
            defense,
            dl + lb
        ),
        step=1,
        key=f"box_count_{defense}"
    )

with defense_col2:

    blitzers = st.selectbox(
        "Anticipated Blitzers",
        [0, 1, 2, 3],
        format_func=lambda x: (
            "3+" if x == 3 else str(x)
        )
    )

with defense_col3:

    coverage = st.selectbox(
        "Anticipated Coverage",
        COVERAGES,
        index=COVERAGES.index("COVER_3"),
        format_func=lambda x: COVERAGE_NAMES[x]
    )

st.caption(
    "Defensive personnel and box count affect "
    "run-versus-pass predictions. Anticipated "
    "blitzes and coverage affect specific "
    "passing route predictions."
)


# --------------------------------------------------
# SECTION 3: GAME SITUATION
# --------------------------------------------------

st.divider()

st.header("3. Game Situation")

game_col1, game_col2, game_col3 = st.columns(3)

with game_col1:

    down = st.selectbox(
        "Down",
        [1, 2, 3, 4],
        format_func=format_down
    )

with game_col2:

    yards_to_go = st.number_input(
        "Yards to Go",
        min_value=1,
        max_value=99,
        value=10,
        step=1
    )

with game_col3:

    yardline_100 = st.slider(
        "Yards to Opponent's End Zone",
        min_value=1,
        max_value=99,
        value=60
    )

quarter_col, minutes_col, seconds_col = st.columns(3)
quarter = quarter_col.selectbox("Quarter", [1, 2, 3, 4])
minutes = minutes_col.number_input("Minutes Left in Quarter", 0, 15, 15)
seconds = seconds_col.number_input(
    "Seconds", 0, 59, 0, disabled=minutes == 15
)
seconds_left = minutes * 60 + (seconds if minutes < 15 else 0)

score_col1, score_col2 = st.columns(2)
offense_score = score_col1.number_input("Offense Score", min_value=0, value=0)
defense_score = score_col2.number_input("Defense Score", min_value=0, value=0)

distance_label = "goal" if yards_to_go == yardline_100 else str(yards_to_go)
st.write(
    f"**Situation:** Q{quarter}, {seconds_left // 60}:{seconds_left % 60:02d}"
    f" · {offense_score}–{defense_score} (offense–defense)"
    f" · {format_down(down)} and {distance_label} at the "
    f"{format_field_position(yardline_100)}"
)

if yards_to_go > yardline_100:

    st.error(
        "Yards to go cannot exceed the distance "
        "to the opponent's end zone."
    )

    st.stop()


# --------------------------------------------------
# SECTION 4: RECOMMENDATION SETTINGS
# --------------------------------------------------

st.divider()

st.header("4. Recommendation Settings")

settings_col1, settings_col2 = st.columns(2)

with settings_col1:

    ranking = st.selectbox(
        "Rank Plays By",
        list(RANKING_OPTIONS.keys()),
        index=0
    )

with settings_col2:

    include_play_action = st.checkbox(
        "Include Play-Action Passes",
        value=False,
        disabled=offense == "empty"
    )

preferred_play, strategy_metric, strategy_reason = choose_play_strategy(
    quarter, seconds_left, offense_score - defense_score, down, yards_to_go
)
rank_by = strategy_metric or RANKING_OPTIONS[ranking]
effective_ranking = next(
    label for label, metric in RANKING_OPTIONS.items() if metric == rank_by
)

if rank_by == "expected_epa":

    st.caption(
        "The EPA regression model has low predictive "
        "power. Success probability is recommended "
        "as the default ranking method."
    )


# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

with st.spinner("Analyzing football situation..."):

    try:

        play_type_results = recommend_play_type(
            offense=offense,
            defense=defense,
            down=down,
            yards_to_go=yards_to_go,
            yardline_100=yardline_100,
            models=play_type_models,
            box_count=box_count,
            rank_by=rank_by
        )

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
            box_count=box_count,
            include_play_action=include_play_action,
            rank_by=rank_by
        )

        concepts = generate_play_concepts(
            offense=offense,
            defense=defense,
            results=results,
            blitzers=blitzers,
            coverage=coverage
        )

    except Exception as error:

        st.error(
            f"Unable to generate recommendations: "
            f"{error}"
        )

        st.stop()


if not play_type_results:

    st.error("No eligible play types were found.")

    st.stop()


preferred_type = next(
    (result for result in play_type_results if result["play"] == preferred_play),
    None
)
recommended_type = preferred_type or play_type_results[0]

recommended_concept = select_recommended_concept(
    concepts,
    recommended_type["play"],
    rank_by
)


# --------------------------------------------------
# SECTION 5: RUN VS PASS RECOMMENDATION
# --------------------------------------------------

st.divider()

st.header("5. Overall Play Recommendation")

st.subheader(
    f"Recommended Play Type: "
    f"{recommended_type['name']}"
)

st.write(
    f"Ranking Method: **{effective_ranking}**"
)

if strategy_reason:
    st.info(strategy_reason)
    if preferred_play and preferred_type is None:
        st.caption("The selected formation supports passing plays only.")
    st.caption("Clock and score guide the play call through strategy rules.")

if preferred_type is not None and len(play_type_results) == 2:
    st.caption("The comparison below shows the model estimates for both play types.")

elif len(play_type_results) == 2:

    difference = (
        play_type_results[0][rank_by]
        - play_type_results[1][rank_by]
    )

    if rank_by == "success_probability":

        st.write(
            f"The recommended play type has a "
            f"{difference * 100:.2f} percentage "
            f"point advantage in predicted success."
        )

        if difference < 0.03:

            st.warning(
                "The predicted success probabilities "
                "are close. Neither play type has a "
                "clear estimated advantage."
            )

    elif rank_by == "expected_yards":

        st.write(
            f"The recommended play type has a "
            f"{difference:.2f} yard advantage "
            f"in expected yards."
        )

    else:

        st.write(
            f"The recommended play type has a "
            f"{difference:.3f} advantage "
            f"in expected EPA."
        )

else:

    st.info(
        "Only passing plays are supported "
        "for the selected empty formation."
    )


comparison_columns = st.columns(
    len(play_type_results)
)

for column, result in zip(
    comparison_columns,
    play_type_results
):

    with column:

        with st.container(border=True):

            if result["play"] == recommended_type["play"]:

                st.markdown(
                    f"### {result['name']} — Recommended"
                )

            else:

                st.markdown(
                    f"### {result['name']}"
                )

            st.metric(
                "Success Probability",
                f"{result['success_probability']:.2%}"
            )

            st.progress(
                result["success_probability"]
            )

            st.metric(
                "Expected Yards",
                f"{result['expected_yards']:.2f}"
            )

            st.metric(
                "Expected EPA",
                f"{result['expected_epa']:+.3f}"
            )


comparison_table = pd.DataFrame([
    {
        "Play Type": result["name"],
        "Success Probability": result[
            "success_probability"
        ],
        "Expected Yards": result["expected_yards"],
        "Expected EPA": result["expected_epa"]
    }
    for result in play_type_results
])

st.dataframe(
    comparison_table,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Success Probability": (
            st.column_config.NumberColumn(
                format="percent"
            )
        ),
        "Expected Yards": (
            st.column_config.NumberColumn(
                format="%.2f"
            )
        ),
        "Expected EPA": (
            st.column_config.NumberColumn(
                format="%.3f"
            )
        )
    }
)

st.caption(
    "Run-versus-pass predictions use a shared "
    "historical dataset that includes sacks and "
    "quarterback scrambles as passing attempts."
)


# --------------------------------------------------
# SECTION 6: GENERATED PLAY DIAGRAMS
# --------------------------------------------------

st.divider()

st.header("6. Generated Play Diagrams")


if recommended_concept is not None:

    st.success(
        f"Recommended Concept: "
        f"{recommended_concept['name']}"
    )

    if recommended_concept["type"] == "pass":

        featured_names = [
            ROUTE_NAMES[featured["route"]]
            for featured in recommended_concept[
                "featured_routes"
            ]
        ]

        st.write(
            "**Featured Routes:** "
            + " and ".join(featured_names)
        )

    else:

        st.write(
            f"**Ball Carrier:** "
            f"{recommended_concept['ball_carrier']}"
        )


if concepts:

    concept_names = [
        concept["name"]
        for concept in concepts
    ]

    recommended_name = (
        recommended_concept["name"]
        if recommended_concept is not None
        else None
    )

    # Automatic mode always follows the current
    # recommendation when game conditions change.

    diagram_mode = st.radio(
        "Play Selection",
        [
            "Automatically Recommended Play",
            "Explore Alternative Plays"
        ],
        horizontal=True
    )

    if (
        diagram_mode == "Automatically Recommended Play"
        and recommended_concept is not None
    ):

        selected_concept = recommended_concept

    else:

        default_index = (
            concept_names.index(recommended_name)
            if recommended_name in concept_names
            else 0
        )

        selected_name = st.selectbox(
            "Select a Play Concept",
            concept_names,
            index=default_index,
            format_func=lambda name: (
                f"{name} (Recommended)"
                if name == recommended_name
                else name
            ),
            key=(
                f"concept_{offense}_{defense}_"
                f"{down}_{yards_to_go}_{yardline_100}_"
                f"{box_count}_{blitzers}_{coverage}_"
                f"{rank_by}_{include_play_action}_{recommended_name}"
            )
        )

        selected_concept = next(
            concept
            for concept in concepts
            if concept["name"] == selected_name
        )

    if selected_concept.get("play_action", False):

        st.info(
            "This concept includes a play-action fake."
        )

    option1, option2, option3 = st.columns(3)

    with option1:

        show_rush = st.checkbox(
            "Show Defensive Rush",
            value=True
        )

    with option2:

        show_coverage = st.checkbox(
            "Show Coverage Movement",
            value=False
        )

    with option3:

        show_blocking = st.checkbox(
            "Show Blocking",
            value=True
        )

    diagram_col, details_col = st.columns(
        [2, 1]
    )

    with diagram_col:

        fig = None

        try:

            fig = draw_play(
                selected_concept,
                yards_to_go=yards_to_go,
                yardline_100=yardline_100,
                show_rush=show_rush,
                show_coverage=show_coverage,
                show_blocking=show_blocking
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            image_buffer = BytesIO()

            fig.savefig(
                image_buffer,
                format="png",
                dpi=200,
                bbox_inches="tight",
                facecolor=fig.get_facecolor()
            )

            image_buffer.seek(0)

            filename = (
                selected_concept["name"]
                .lower()
                .replace(" ", "_")
            )

            st.download_button(
                label="Download Play Diagram",
                data=image_buffer.getvalue(),
                file_name=f"{filename}.png",
                mime="image/png"
            )

        except Exception as error:

            st.error(
                f"Unable to draw play: {error}"
            )

        finally:

            if fig is not None:

                plt.close(fig)

    with details_col:

        st.subheader("Play Details")

        if selected_concept["type"] == "pass":

            for featured in selected_concept[
                "featured_routes"
            ]:

                display_featured_route(featured)

                st.divider()

            st.caption(
                "These probabilities describe "
                "individual targeted receiver routes "
                "rather than the entire play concept."
            )

        else:

            prediction = selected_concept[
                "prediction"
            ]

            st.markdown(
                f"### {prediction['name']}"
            )

            st.metric(
                "Success Probability",
                f"{prediction['success_probability']:.2%}"
            )

            st.metric(
                "Expected Yards",
                f"{prediction['expected_yards']:.2f}"
            )

            st.metric(
                "Expected EPA",
                f"{prediction['expected_epa']:+.3f}"
            )

            st.write(
                f"Ball Carrier: "
                f"{selected_concept['ball_carrier']}"
            )

            display_support(prediction)

    with st.expander("View All Player Assignments"):

        display_assignments(
            selected_concept
        )

    st.caption(
        "Generated concepts combine individual "
        "route predictions with rule-based assignments. "
        "The complete play has not been independently "
        "evaluated by a machine learning model. "
        "Defensive movements are illustrative."
    )

else:

    st.info(
        "No play concepts are available."
    )


# --------------------------------------------------
# SECTION 7: DETAILED RECOMMENDATIONS
# --------------------------------------------------

st.divider()

st.header("7. Detailed Play Recommendations")

st.write(
    "Compare individual running plays and "
    "passing routes based on the selected "
    "game situation."
)

run_tab, pass_tab = st.tabs([
    "Running Plays",
    "Passing Routes"
])

with run_tab:

    display_recommendations(
        results["run"],
        "Running Play Recommendations",
        rank_by
    )

with pass_tab:

    display_recommendations(
        results["pass"],
        "Passing Route Recommendations",
        rank_by
    )


# --------------------------------------------------
# SECTION 8: MODEL INFORMATION
# --------------------------------------------------

st.divider()

st.header("8. Model Information")


with st.expander("About the Machine Learning Models"):

    st.markdown("""
    ### Formation Recognition

    A convolutional neural network identifies
    offensive and defensive formations from
    synthetic football formation diagrams.

    The model uses separate classification heads
    for offensive and defensive formations.

    ### Run-versus-Pass Prediction

    Three random forest models compare running
    and passing plays using the same historical
    dataset.

    These models predict:

    - Probability of positive EPA.
    - Expected yards gained.
    - Expected points added.

    The dataset contains 99,183 historical plays,
    including sacks and quarterback scrambles.

    ### Advanced Play Prediction

    Six additional random forest models evaluate
    specific running plays and targeted passing
    routes.

    Passing models incorporate anticipated
    blitz counts and defensive coverage.

    ### Automated Play Design

    The play designer uses the recommended play
    type to generate a complete offensive concept.

    Running concepts include a ball carrier and
    blocking assignments.

    Passing concepts include primary and secondary
    receiver routes, supporting routes and
    pass protection.

    Defensive movements are generated using
    rule-based assignments.

    All historical prediction models were trained
    using the 2022 and 2023 NFL seasons and tested
    using the 2024 season.
    """)


with st.expander("Model Evaluation Results"):

    metrics = pd.DataFrame({
        "Metric": [
            "Training Plays",
            "Testing Plays",
            "Baseline Accuracy",
            "Model Accuracy",
            "ROC-AUC",
            "Brier Score",
            "Yards MAE",
            "Yards RMSE",
            "Yards R-Squared",
            "EPA MAE",
            "EPA RMSE",
            "EPA R-Squared"
        ],
        "Run vs Pass": [
            "65,972",
            "33,211",
            "54.88%",
            "57.81%",
            "0.6050",
            "0.2389",
            "5.64",
            "8.52",
            "0.0331",
            "0.7763",
            "1.1339",
            "-0.0021"
        ],
        "Running": [
            "24,529",
            "12,744",
            "56.69%",
            "61.35%",
            "0.6208",
            "0.2328",
            "3.68",
            "6.21",
            "0.0302",
            "0.5224",
            "0.7937",
            "0.0092"
        ],
        "Passing": [
            "35,162",
            "17,255",
            "50.52%",
            "58.88%",
            "0.6250",
            "0.2386",
            "6.61",
            "9.28",
            "0.0764",
            "0.9064",
            "1.2602",
            "0.0059"
        ]
    })

    st.dataframe(
        metrics,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "The three model groups use different "
        "evaluation datasets. Their accuracy values "
        "are not directly comparable."
    )

    st.markdown("""
    ### Formation Classification

    - Offensive formation test accuracy: 100%.
    - Defensive formation test accuracy: 100%.

    These results were obtained using held-out
    synthetic diagrams generated from the same
    formation templates.
    """)


with st.expander("Understanding the Predictions"):

    st.markdown("""
    **Recommended Play Type**

    The run-versus-pass models compare both
    eligible play types using the selected
    ranking method.

    **Success Probability**

    The estimated probability that a play
    produces positive expected points added.

    This is not necessarily the probability
    of completing a pass or gaining a first down.

    **Expected Yards**

    The estimated average number of yards
    gained for the selected play and situation.

    **Expected EPA**

    The estimated change in expected points
    resulting from a play.

    **Scenario Matches**

    Historical training plays that match the
    selected conditions within narrow distance
    and field position tolerances.

    **Comparable Plays**

    Historical plays with similar personnel,
    offensive backfield, play category, down,
    box count and yards to go.

    Comparable play counts do not require
    matching blitzes, coverage or field position.

    **Primary and Secondary Routes**

    The two highest-ranked distinct receiver
    routes for the selected play concept and
    play-action setting.

    **Supporting Routes**

    Additional receiver assignments generated
    using football-based rules.

    **Defensive Blitzes**

    Dashed red arrows represent additional
    anticipated blitzers.

    Solid red arrows represent illustrative
    defensive line pass rush assignments.
    """)


with st.expander("Model Limitations"):

    st.markdown("""
    - Formation recognition was trained on
      synthetic diagrams.

    - Synthetic test accuracy does not demonstrate
      reliable recognition of real football images.

    - Defensive personnel counts do not always
      represent actual defensive alignment.

    - The 2-4-5 defense is supported through
      manual selection but is not recognized
      by the current CNN.

    - Blitzes and coverage must be anticipated
      by the user.

    - Blitzes and coverage affect specific passing
      route predictions but not the initial
      run-versus-pass decision.

    - Passing routes describe recorded targeted
      receiver routes rather than complete
      offensive play concepts.

    - The advanced passing route dataset excludes
      many sacks and plays without recorded routes.

    - The initial run-versus-pass model includes
      sacks and quarterback scrambles.

    - Individual play outcomes are difficult
      to predict and regression R-squared
      values are low.

    - The run-versus-pass EPA model has negative
      test-set R-squared.

    - Historical support counts are not
      statistical confidence intervals.

    - Generated play concepts have not been
      evaluated as complete offensive plays.

    - Route spacing and blocking assignments
      are simplified.

    - Defensive blitz paths and coverage
      movements are illustrative.

    - The selected box count affects predictions
      but does not reposition defenders in
      the diagram.

    - Predictions represent historical
      associations rather than guaranteed
      or causal outcomes.
    """)


st.divider()

st.caption(
    "Historical NFL data provided by nflverse "
    "and FTN charting data."
)

st.caption(
    "Football Play Advisor | Machine Learning "
    "and Automated Football Play Design"
)
