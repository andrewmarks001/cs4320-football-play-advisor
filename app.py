
import streamlit as st
import pandas as pd

from PIL import Image

from src.predict import (
    load_formation_model,
    predict_formation
)

from src.dataset import (
    OFFENSE_CLASSES,
    DEFENSE_CLASSES
)

from src.recommend_play import DEFENSE_MAPPING

from src.recommend_detailed_play import (
    load_detailed_models,
    load_historical_data,
    recommend_detailed_plays
)


st.set_page_config(
    page_title="Football Play Advisor",
    page_icon="🏈",
    layout="wide"
)


@st.cache_resource
def load_models():

    return (
        load_formation_model(),
        load_detailed_models()
    )


@st.cache_data
def load_data():

    return load_historical_data()


formation_model, play_models = load_models()

historical_data = load_data()


st.title("🏈 Football Play Advisor")

st.write(
    "Identify football formations and receive "
    "offensive play recommendations based on "
    "historical NFL data."
)


# Upload formation

st.header("1. Upload Formation")

uploaded_file = st.file_uploader(
    "Upload a football formation diagram",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is None:

    st.info("Upload a formation to get started.")

    st.stop()


image = Image.open(uploaded_file)

prediction = predict_formation(
    image,
    formation_model
)


left, right = st.columns(2)


with left:

    st.image(
        image,
        caption="Uploaded Formation",
        width=350
    )


with right:

    st.subheader("Detected Formations")

    st.metric(
        "Offensive Formation",
        prediction["offense"]
        .replace("_", " ").title()
    )

    st.write(
        f"Model confidence: "
        f"{prediction['offense_confidence']:.2%}"
    )

    st.metric(
        "Defensive Formation",
        prediction["defense"]
    )

    st.write(
        f"Model confidence: "
        f"{prediction['defense_confidence']:.2%}"
    )


# Confirm formations

st.divider()

st.header("2. Confirm Formations")

st.caption(
    "Correct the detected formations if needed."
)

col1, col2 = st.columns(2)


with col1:

    offense = st.selectbox(
        "Offensive Formation",
        OFFENSE_CLASSES,
        index=OFFENSE_CLASSES.index(
            prediction["offense"]
        ),
        format_func=lambda x:
            x.replace("_", " ").title(),
        key=f"offense_{prediction['offense']}"
    )


with col2:

    defense = st.selectbox(
        "Defensive Formation",
        DEFENSE_CLASSES,
        index=DEFENSE_CLASSES.index(
            prediction["defense"]
        ),
        key=f"defense_{prediction['defense']}"
    )


# Game situation

st.divider()

st.header("3. Game Situation")

col1, col2, col3, col4 = st.columns(4)


with col1:

    down = st.selectbox(
        "Down",
        [1, 2, 3, 4]
    )


with col2:

    yards_to_go = st.number_input(
        "Yards to Go",
        min_value=1,
        max_value=99,
        value=10
    )


with col3:

    yardline_100 = st.number_input(
        "Yards from Opponent's End Zone",
        min_value=1,
        max_value=99,
        value=60
    )


with col4:

    box_count = st.number_input(
        "Defenders in the Box",
        min_value=0,
        max_value=11,
        value=DEFENSE_MAPPING[defense],
        key=f"box_{defense}"
    )


if yards_to_go > yardline_100:

    st.error(
        "Yards to go cannot exceed the distance "
        "from the opponent's end zone."
    )

    st.stop()


if yardline_100 > 50:

    field_position = f"Own {100 - yardline_100}"

elif yardline_100 < 50:

    field_position = f"Opponent {yardline_100}"

else:

    field_position = "Midfield"


st.write(f"Field Position: **{field_position}**")


# Recommendation settings

st.divider()

st.header("4. Play Recommendations")

ranking_options = {
    "Success Probability": "success_probability",
    "Expected Yards": "expected_yards",
    "Expected EPA": "expected_epa"
}

ranking = st.selectbox(
    "Rank Plays By",
    list(ranking_options.keys())
)


# Generate recommendations

recommendations = recommend_detailed_plays(
    offense=offense,
    defense=defense,
    down=down,
    yards_to_go=yards_to_go,
    yardline_100=yardline_100,
    models=play_models,
    historical_data=historical_data,
    box_count=box_count,
    rank_by=ranking_options[ranking]
)


best = recommendations[0]

st.subheader("Highest Ranked Play")

st.write(f"### {best['name']}")

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Success Probability",
        f"{best['success_probability']:.2%}"
    )


with col2:

    st.metric(
        "Expected Yards",
        f"{best['expected_yards']:.2f}"
    )


with col3:

    st.metric(
        "Expected EPA",
        f"{best['expected_epa']:+.3f}"
    )


with col4:

    st.metric(
        "Similar Historical Plays",
        best["sample_size"]
    )


if best["sample_size"] < 10:

    st.warning(
        "Limited historical support for this "
        "recommendation. Interpret the prediction "
        "with caution."
    )


# Comparison table

st.subheader("All Available Plays")

rows = []

for result in recommendations:

    rows.append({
        "Play": result["name"],

        "Success Probability":
            result["success_probability"],

        "Expected Yards":
            result["expected_yards"],

        "Expected EPA":
            result["expected_epa"],

        "Similar Plays":
            result["sample_size"]
    })


table = pd.DataFrame(rows)

st.dataframe(
    table,
    hide_index=True,
    use_container_width=True,
    column_config={

        "Success Probability":
            st.column_config.NumberColumn(
                format="percent"
            ),

        "Expected Yards":
            st.column_config.NumberColumn(
                format="%.2f"
            ),

        "Expected EPA":
            st.column_config.NumberColumn(
                format="%.3f"
            )
    }
)


# Success probability comparison

st.subheader("Success Probability Comparison")

chart_data = table.set_index("Play")

st.bar_chart(
    chart_data["Success Probability"]
)


# Individual play details

st.subheader("Detailed Play Breakdown")

for result in recommendations:

    with st.expander(result["name"]):

        st.write(
            f"Success Probability: "
            f"{result['success_probability']:.2%}"
        )

        st.progress(
            result["success_probability"]
        )

        st.write(
            f"Expected Yards: "
            f"{result['expected_yards']:.2f}"
        )

        st.write(
            f"Expected EPA: "
            f"{result['expected_epa']:+.3f}"
        )

        st.write(
            f"Similar Historical Plays: "
            f"{result['sample_size']}"
        )

        if result["sample_size"] < 10:

            st.warning(
                "Few closely matching historical "
                "plays were found."
            )


# Model information

st.divider()

with st.expander("About the Models"):

    st.write(
        "Formation recognition uses a convolutional "
        "neural network trained on 2,500 synthetic "
        "football formation diagrams."
    )

    st.write(
        "Play recommendations use three random forest "
        "models trained on 61,661 classified NFL plays "
        "from the 2022 and 2023 seasons."
    )

    st.write(
        "The models were evaluated on 31,042 plays "
        "from the 2024 NFL season."
    )

    st.write(
        "Success is defined as positive Expected "
        "Points Added (EPA)."
    )

    st.write(
        "Defensive box count is used as a proxy "
        "for defensive alignment."
    )

    st.write(
        "Detailed passing estimates exclude some "
        "unclassified plays, including many sacks."
    )

    st.write(
        "The models have limited individual-play "
        "predictive accuracy. Recommendations "
        "represent historical estimates rather "
        "than guaranteed outcomes."
    )

    st.write(
        "Similar historical play counts measure "
        "nearby observations in the training data, "
        "not the exact number of observations "
        "used by the random forest."
    )
