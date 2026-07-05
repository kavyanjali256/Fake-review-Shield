import streamlit as st
import pandas as pd

from predictor import predict_review
from novelty_feature import sentiment_rating_mismatch

REVIEW_COLUMN_ALIASES = (
    "review",
    "review_text",
    "tweet_text",
    "full_text",
    "text",
    "content",
    "comment",
    "message",
)


def find_review_column(columns):
    normalized_columns = {
        str(column).strip().lower(): column
        for column in columns
    }
    for alias in REVIEW_COLUMN_ALIASES:
        if alias in normalized_columns:
            return normalized_columns[alias]
    return None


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

    review_column = find_review_column(df.columns)

    # Check column
    if review_column is None:
        st.error(
            "CSV must contain a review text column such as "
            "'review', 'review_text', 'tweet_text', 'full_text', "
            "'text', 'content', 'comment', or 'message'."
        )

    else:
        if review_column != "review":
            df = df.rename(columns={review_column: "review"})

        df["review"] = df["review"].astype(str).str.strip()
        df = df[df["review"] != ""]

        if df.empty:
            st.error("The selected review column does not contain any text.")
            st.stop()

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
        st.download_button(
            "Download Results CSV",
            df.to_csv(index=False),
            "fake_review_predictions.csv",
            "text/csv"
        )

# Footer
st.divider()

st.caption(
    "Built using DistilBERT, PyTorch, "
    "Hugging Face Transformers, and Streamlit."
)
