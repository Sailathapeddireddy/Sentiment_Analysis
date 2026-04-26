import streamlit as st
import pandas as pd
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# -----------------------------
# Load pre-trained model & vectorizer
# -----------------------------
MODEL_PATH = 'final_sentiment_model.pkl'
VECTORIZER_PATH = 'tfidf_vectorizer.pkl'

try:
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    # Feature check: warn if model and vectorizer feature counts do not match
    model_n_features = getattr(model, 'n_features_in_', None)
    vect_n_features = len(getattr(vectorizer, 'get_feature_names_out', lambda: [])())
    if model_n_features is not None and vect_n_features != model_n_features:
        st.error(f"Feature mismatch: Model expects {model_n_features} features, but vectorizer provides {vect_n_features}. Please ensure you are using the correct vectorizer file.")
except Exception as e:
    st.error(f"Error loading model/vectorizer: {e}")

# -----------------------------
# NLP preprocessing setup
# -----------------------------
NEGATIVE_WORDS = {
    "not", "no", "nor", "never", "don't", "didn't", "doesn't", "isn't",
    "wasn't", "shouldn't", "wouldn't", "couldn't", "won't", "haven't",
    "hasn't", "hadn't", "mightn't", "mustn't", "shan't"
}
STOP_WORDS = set(stopwords.words('english')) - NEGATIVE_WORDS
PORTER_STEMMER = PorterStemmer()

def data_preprocessing(sentence: str) -> str:
    # Remove HTML tags
    sentence = re.sub(r'<.*?>', ' ', sentence)
    # Keep only letters
    sentence = re.sub(r'[^a-zA-Z]', ' ', sentence)
    sentence = sentence.lower().strip()
    # Remove extra spaces
    sentence = re.sub(' +', ' ', sentence)
    # Tokenize and remove stopwords
    words = [word for word in sentence.split() if word not in STOP_WORDS]
    # Stemming
    words = [PORTER_STEMMER.stem(word) for word in words]
    return ' '.join(words)

# -----------------------------
# Single Prediction
# -----------------------------
st.title("Production Sentiment Analysis")

input_text = st.text_area("Enter review text for sentiment prediction:")

if st.button("Predict Sentiment"):
    if input_text.strip():
        cleaned = data_preprocessing(input_text)
        try:
            X_vec = vectorizer.transform([cleaned])  # IMPORTANT: use transform, not fit_transform
            pred = model.predict(X_vec)[0]
            label = "Positive" if pred == 1 else "Negative"
            st.success(f"Predicted Sentiment: {label}")
        except ValueError as ve:
            st.error(f"Feature mismatch! Did you use the correct vectorizer?\n{ve}")
    else:
        st.warning("Please enter some text.")

# -----------------------------
# Batch Prediction
# -----------------------------
st.markdown("---")
st.header("Batch Prediction")

uploaded_file = st.file_uploader("Upload a CSV file with a 'Text' column:", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        if 'Text' not in df.columns:
            st.error("CSV must contain a 'Text' column.")
        else:
            df['Cleaned_Text'] = df['Text'].apply(data_preprocessing)
            X_vec = vectorizer.transform(df['Cleaned_Text'])
            preds = model.predict(X_vec)
            df['Predicted_Sentiment'] = ["Positive" if p == 1 else "Negative" for p in preds]
            st.write(df[['Text', 'Predicted_Sentiment']])
            st.download_button(
                "Download Results as CSV",
                df.to_csv(index=False),
                "sentiment_predictions.csv"
            )
    except Exception as e:
        st.error(f"Error processing the CSV file: {e}")
