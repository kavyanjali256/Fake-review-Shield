import streamlit as st
import pandas as pd

from predictor import predict_review
from novelty_feature import sentiment_rating_mismatch

# Page config
st.set_page_config(
    page_title="Fake Review Shield",
    page_icon="🛡️",
    layout="centered"
)

# Title
st.title("🛡️ Fake Review Shield")

st.markdown(
    """
    AI-powered fake review detection system using DistilBERT
    and hybrid suspicion analysis.
    """
)

# ---------------- SINGLE REVIEW ----------------

st.header("Single Review Analysis")

review = st.text_area(
    "Enter Review Text",
    height=200
)

if st.button("Analyze Review"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:

        label, confidence = predict_review(review)

        hybrid_score = sentiment_rating_mismatch(
            review,
            confidence
        )

        st.divider()

        st.subheader("Prediction Result")

        if label == "Fake Review":
            st.error(label)
        else:
            st.success(label)

        st.subheader("Confidence Score")

        st.progress(float(confidence))

        st.write(f"{confidence:.2f}")

        st.subheader("Hybrid Suspicion Score")

        st.progress(min(float(hybrid_score), 1.0))

        st.write(f"{hybrid_score:.2f}")

# ---------------- CSV UPLOAD ----------------

st.divider()

st.header("Bulk Review Analysis")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.write("Uploaded Data")
    st.dataframe(df.head())

    # Check column
    if "review" not in df.columns:
        st.error(
            "CSV must contain a column named 'review'"
        )

    else:

        predictions = []
        confidences = []

        for review_text in df["review"]:

            label, confidence = predict_review(
                str(review_text)
            )

            predictions.append(label)
            confidences.append(round(confidence, 2))

        df["Prediction"] = predictions
        df["Confidence"] = confidences

        st.subheader("Prediction Results")

        st.dataframe(df)

# Footer
st.divider()

st.caption(
    "Built using DistilBERT, PyTorch, "
    "Hugging Face Transformers, and Streamlit."
)