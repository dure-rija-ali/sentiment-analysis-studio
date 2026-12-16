import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

X = ["I loved this product", "excellent and helpful service", "wonderful experience",
     "I hate this product", "terrible and disappointing service", "awful experience",
     "The meeting starts at ten", "I received the package today"]
y = ["Positive", "Positive", "Positive", "Negative", "Negative", "Negative", "Neutral", "Neutral"]

@st.cache_resource
def model():
    pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
                     ("clf", LogisticRegression(max_iter=1000))])
    return pipe.fit(X, y)

st.title("Sentiment Analysis Studio")
st.write("Classify a short text as positive, negative, or neutral.")
text = st.text_area("Enter a review or comment")
if st.button("Analyze"):
    if not text.strip():
        st.warning("Enter some text first.")
    else:
        m = model()
        st.subheader(m.predict([text])[0])
        for label, score in zip(m.classes_, m.predict_proba([text])[0]):
            st.write(f"{label}: {score:.1%}")
            st.progress(float(score))
        st.warning("This demo uses a tiny illustrative dataset. It is not a validated model; predictions are not reliable real-world measurements.")\n