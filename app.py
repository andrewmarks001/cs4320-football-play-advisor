
import streamlit as st

from PIL import Image

from src.predict import (
    load_formation_model,
    predict_formation
)

from src.recommend_play import (
    load_play_model,
    recommend_plays,
    DEFENSE_MAPPING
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
        load_play_model()
    )


formation_model, play_model = load_models()

st.title("Football Play Advisor")

st.write(
    "Upload a football formation diagram to identify "
    "the offensive and defensive formations and "
    "receive a data-driven play recommendation."
)

uploaded_file = st.file_uploader(
    "Upload formation image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    prediction = predict_formation(
        image,
        formation_model
    )

    offense = prediction["offense"]
    defense = prediction["defense"]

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
            offense.replace("_", " ").title()
        )

        st.write(
            f"Confidence: "
            f"{prediction['offense_confidence']:.2%}"
        )

        st.metric(
            "Defensive Formation",
            defense
        )

        st.write(
            f"Confidence: "
            f"{prediction['defense_confidence']:.2%}"
        )

    st.divider()

    st.subheader("Game Situation")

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

    if st.button(
        "Recommend Play",
        type="primary"
    ):

        recommendations = recommend_plays(
            offense,
            defense,
            down,
            yards_to_go,
            yardline_100,
            play_model,
            box_count
        )

        best = recommendations[0]

        st.divider()

        st.subheader("Recommended Play")

        st.success(
            f"{best['play'].title()} — "
            f"{best['success_probability']:.2%} "
            "estimated success probability"
        )

        st.subheader("Play Comparison")

        for result in recommendations:

            probability = result[
                "success_probability"
            ]

            st.write(
                f"**{result['play'].title()}**"
                f" — {probability:.2%}"
            )

            st.progress(probability)

        st.caption(
            "Success is defined as positive expected "
            "points added (EPA). Predictions are based "
            "on historical NFL data from 2022–2024."
        )

        st.caption(
            "The recommendation model uses defensive "
            "box count rather than exact defensive "
            "formation labels."
        )

else:
    st.info(
        "Upload a football formation image "
        "to get started."
    )
