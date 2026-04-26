import joblib

# Load the vectorizer from the training session
# This must be run after you have trained your model and vectorizer
# Make sure this is the same vectorizer used for model training

def save_vectorizer():
    # Load the vectorizer from the training script
    # (Assumes you have just run your training script and 'vectorizer' is available)
    # If not, you may need to copy this code into your training script
    import pandas as pd
    import re
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    # Load and preprocess data as in your training script
    df = pd.read_csv("Reviews.csv")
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
    df = df.dropna(subset=['Text'])
    df['Cleaned_Text'] = df['Text'].apply(data_preprocessing)
    X = df['Cleaned_Text']
    # Fit the vectorizer with the same parameters as in training
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    vectorizer.fit(X)
    # Save the vectorizer
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    print("Vectorizer saved as 'tfidf_vectorizer.pkl' with features:", len(vectorizer.get_feature_names_out()))

if __name__ == "__main__":
    save_vectorizer()
