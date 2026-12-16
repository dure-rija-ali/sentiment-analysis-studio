import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="Sentiment Analysis Studio",
    page_icon="💬",
    layout="centered"
)

st.title("Sentiment Analysis Studio")
st.write("Analyze the sentiment of a text using Machine Learning.")

st.info(
    "Educational demo using a tiny illustrative dataset. "
    "Predictions are not reliable real-world measurements."
)

texts = [
    "I love this product",
    "This is amazing and wonderful",
    "I am very happy",
    "Excellent experience",
    "I really enjoyed this",
    "This is fantastic",
    "I hate this product",
    "This is terrible",
    "I am very disappointed",
    "Worst experience ever",
    "I do not like this",
    "This is awful"
]

labels = [
    "Positive", "Positive", "Positive",
    "Positive", "Positive", "Positive",
    "Negative", "Negative", "Negative",
    "Negative", "Negative", "Negative"
]

model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

model.fit(texts, labels)

st.subheader("Try Sentiment Analysis")

user_text = st.text_area(
    "Enter your text:",
    placeholder="Example: I really love this experience!"
)

if st.button("Analyze Sentiment"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        prediction = model.predict([user_text])[0]
        probabilities = model.predict_proba([user_text])[0]
        confidence = max(probabilities) * 100

        st.subheader("Analysis Result")

        if prediction == "Positive":
            st.success("Sentiment: Positive 😊")
        else:
            st.error("Sentiment: Negative")

        st.metric("Model Confidence", f"{confidence:.2f}%")

        st.caption(
            "Confidence is the model's estimated probability, "
            "not a guarantee of prediction accuracy."
        )

st.divider()
st.caption("Built with Python, Streamlit and Scikit-learn.")

