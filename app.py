import streamlit as st
import joblib
import re

st.set_page_config(
    page_title="Urdu Sentiment Analysis",
    page_icon="🎬"
)

@st.cache_resource
def load_models():
    model = joblib.load("urdu_sentiment_model.pkl")
    vectorizer = joblib.load("urdu_tfidf_vectorizer.pkl")
    return model, vectorizer


urdu_stopwords = [
    "ہے", "ہیں", "تھا", "تھی", "تھے",
    "کا", "کی", "کے", "اور", "میں",
    "کو", "سے", "پر", "یہ", "وہ"
]


def clean_text(text):
    text = re.sub(r"[^\w\s]", " ", str(text))
    text = re.sub(r"\d+", " ", text)
    words = text.split()
    words = [word for word in words if word not in urdu_stopwords]
    return " ".join(words)


st.title("Urdu Movie Review Sentiment Analysis")

st.write("اردو فلم کے ریویو کا Sentiment معلوم کریں۔")

review = st.text_area("اپنا اردو ریویو یہاں لکھیں:")

if st.button("Predict Sentiment"):
    if review.strip():
        try:
            model, vectorizer = load_models()

            cleaned_review = clean_text(review)
            features = vectorizer.transform([cleaned_review])
            prediction = model.predict(features)[0]

            st.success(f"Sentiment: {prediction}")

        except Exception as e:
            st.error(f"Prediction Error: {e}")
    else:
        st.warning("Please enter a review first.")
