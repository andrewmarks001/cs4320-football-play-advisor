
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


# Page configuration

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


# Load models and data

@st.cache_resource
def get_formation_model():

    return load_formation_model()


@st.cache_resource
def get_advanced_models():

    return load_advanced_models()


@st.cache_data
def get_history():

    return load_advanced_history()


# Formatting functions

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
            "Limited exact scenario support."
        )

    if prediction["comparable_count"] < 20:

        st.caption(
            "Limited comparable historical support."
        )


# Display model recommendations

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

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Success Probability",
        f"{best['success_probability']:.1%}"
    )

    col2.metric(
        "Expected Yards",
        f"{best['expected_yards']:.2f}"
    )

    col3.metric(
        "Expected EPA",
        f"{best['expected_epa']:+.3f}"
    )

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

    chart_column = chart_columns[rank_by]

    st.bar_chart(
        df.set_index("Play")[chart_column],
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


# Display featured receiver route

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


# Display all player assignments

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


# Page heading

st.title("🏈 Football Play Advisor")

st.write(
    "Analyze football formations and generate "
    "offensive play concepts using machine learning "
    "and historical NFL data."
)


# Load models

try:

    models = get_advanced_models()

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

    except Exception as error:

        st.error(
            f"Unable to open image: {error}"
        )

        st.stop()

    image_col, prediction_col = st.columns(2)

    with image_col:

        st.image(
            image,
            caption="Uploaded Formation",
            width=350
        )

    try:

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

col1.metric(
    "Defensive Linemen",
    dl
)

col2.metric(
    "Linebackers",
    lb
)

col3.metric(
    "Defensive Backs",
    db
)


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
    "Blitzes and coverage affect passing "
    "predictions only. Defensive movements "
    "shown in diagrams are illustrative."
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

st.write(
    f"**Situation:** {format_down(down)} "
    f"and {yards_to_go} at the "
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
        list(RANKING_OPTIONS.keys())
    )

with settings_col2:

    include_play_action = st.checkbox(
        "Include Play-Action Passes",
        value=False,
        disabled=offense == "empty"
    )

rank_by = RANKING_OPTIONS[ranking]


# Generate model predictions

with st.spinner("Analyzing play options..."):

    try:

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

    except Exception as error:

        st.error(
            f"Unable to generate recommendations: "
            f"{error}"
        )

        st.stop()


# --------------------------------------------------
# SECTION 5: GENERATED PLAY DIAGRAMS
# --------------------------------------------------

st.divider()

st.header("5. Generated Play Diagrams")

st.write(
    "Explore complete offensive play concepts "
    "generated using historical machine learning "
    "predictions and rule-based player assignments."
)

try:

    concepts = generate_play_concepts(
        offense=offense,
        defense=defense,
        results=results,
        blitzers=blitzers,
        coverage=coverage
    )

except Exception as error:

    st.error(
        f"Unable to generate play concepts: {error}"
    )

    concepts = []


if concepts:

    concept_names = [
        concept["name"]
        for concept in concepts
    ]

    selected_name = st.selectbox(
        "Select a Play Concept",
        concept_names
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
                show_rush=show_rush,
                show_coverage=show_coverage,
                show_blocking=show_blocking
            )

            st.pyplot(
                fig,
                use_container_width=True
            )

            # Allow the user to save the diagram.

            from io import BytesIO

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
                "These probabilities describe individual "
                "targeted receiver routes rather than "
                "the entire play concept."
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
# SECTION 6: DETAILED RECOMMENDATIONS
# --------------------------------------------------

st.divider()

st.header("6. Detailed Play Recommendations")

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
# SECTION 7: MODEL INFORMATION
# --------------------------------------------------

st.divider()

st.header("7. Model Information")

with st.expander("About the Machine Learning Models"):

    st.markdown("""
    ### Formation Recognition

    A convolutional neural network identifies
    offensive and defensive formations from
    synthetic football formation diagrams.

    The model uses separate classification
    heads for offensive and defensive formations.

    ### Historical Play Prediction

    Six random forest models predict:

    - Probability of positive expected points added.
    - Expected yards gained.
    - Expected points added (EPA).

    Separate models are trained for running plays
    and passing routes.

    The models were trained using historical NFL
    data from the 2022 and 2023 seasons and tested
    using the 2024 season.

    ### Automated Play Design

    The play designer uses the model predictions
    to select primary and secondary receiver routes.

    Additional receiver routes, blocking assignments
    and defensive movements are generated using
    rule-based football logic.

    Matplotlib is used to visualize the resulting
    play concepts.
    """)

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


with st.expander("Understanding the Predictions"):

    st.markdown("""
    **Success Probability**

    The estimated probability that a play produces
    positive expected points added (EPA). This is
    not necessarily the probability of gaining a
    first down or completing a pass.

    **Expected Yards**

    The estimated average number of yards gained
    for the selected play and situation.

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

    Comparable play counts do not require matching
    blitzes, coverage or field position.

    **Primary and Secondary Routes**

    The two highest-ranked distinct receiver routes
    for the selected play concept and play-action
    setting.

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

    - Defensive personnel counts do not always
      represent actual defensive alignment.

    - The 2-4-5 defense is supported through
      manual selection but is not recognized
      by the current CNN.

    - Blitzes and coverage must be anticipated
      by the user.

    - Passing routes describe recorded targeted
      receiver routes rather than complete
      offensive play concepts.

    - Passing data excludes many sacks and
      plays without recorded receiver routes.

    - Running and passing predictions should
      not be directly compared because their
      datasets use different filtering criteria.

    - Individual play outcomes are difficult
      to predict and regression R-squared
      values are low.

    - Historical support counts are not
      statistical confidence intervals.

    - Generated play concepts have not been
      evaluated as complete offensive plays.

    - Route spacing and blocking assignments
      are simplified and may not represent
      optimal football strategy.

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
