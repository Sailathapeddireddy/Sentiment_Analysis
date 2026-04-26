from flask import Flask, render_template, request
import joblib
import re
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)

# Load model and vectorizer
MODEL_PATH = 'final_sentiment_model.pkl'
VECTORIZER_PATH = 'tfidf_vectorizer.pkl'
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

NEGATIVE_WORDS = {"not", "no", "nor", "never", "don't", "didn't", "doesn't", "isn't", "wasn't", "shouldn't", "wouldn't", "couldn't", "won't", "haven't", "hasn't", "hadn't", "mightn't", "mustn't", "shan't"}
STOP_WORDS = set(stopwords.words('english')) - NEGATIVE_WORDS
PORTER_STEMMER = PorterStemmer()

def data_preprocessing(sentence):
    sentence = re.sub(r'<.*?>', ' ', sentence)
    sentence = re.sub(r'[^a-zA-Z]', ' ', sentence)
    sentence = sentence.lower().strip()
    sentence = re.sub(' +', ' ', sentence)
    word_tokens = sentence.split()
    cleaned_text = [word for word in word_tokens if word not in STOP_WORDS]
    cleaned_text = [PORTER_STEMMER.stem(word) for word in cleaned_text]
    sentence = ' '.join(cleaned_text)
    return sentence

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    label = None
    if request.method == 'POST':
        input_text = request.form.get('review_text', '')
        if input_text.strip():
            cleaned = data_preprocessing(input_text)
            X_vec = vectorizer.transform([cleaned])
            pred = model.predict(X_vec)[0]
            label = "Positive" if pred == 1 else "Negative"
            prediction = f"Predicted Sentiment: {label}"
    return render_template('index.html', prediction=prediction)

@app.route('/batch', methods=['GET', 'POST'])
def batch():
    results = None
    error = None
    if request.method == 'POST':
        file = request.files.get('csv_file')
        if file:
            try:
                df = pd.read_csv(file)
                if 'Text' not in df.columns:
                    error = "CSV must contain a 'Text' column."
                else:
                    df['Cleaned_Text'] = df['Text'].apply(data_preprocessing)
                    X_vec = vectorizer.transform(df['Cleaned_Text'])
                    preds = model.predict(X_vec)
                    df['Predicted_Sentiment'] = ["Positive" if p == 1 else "Negative" for p in preds]
                    results = df[['Text', 'Predicted_Sentiment']].to_html(index=False)
            except Exception as e:
                error = f"Error processing the CSV file: {e}"
        else:
            error = "Please upload a CSV file."
    return render_template('batch.html', results=results, error=error)

if __name__ == '__main__':
    app.run(debug=True)
