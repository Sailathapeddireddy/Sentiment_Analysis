import sys
print("RUNNING PYTHON:", sys.executable)
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK stopwords once
nltk.download('stopwords')

# Initialize stopwords, negative words, and stemmer once
NEGATIVE_WORDS = {"not", "no", "nor", "never", "don't", "didn't", "doesn't", "isn't", "wasn't", "shouldn't", "wouldn't", "couldn't", "won't", "haven't", "hasn't", "hadn't", "mightn't", "mustn't", "shan't"}
STOP_WORDS = set(stopwords.words('english')) - NEGATIVE_WORDS
PORTER_STEMMER = PorterStemmer()
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score

def label_sentiment(df):
    # Label reviews: Score > 3 = Positive (1), < 3 = Negative (0), 3 = Neutral (drop)
    df = df[df['Score'] != 3].copy()
    df.loc[:, 'Class_Labels'] = df['Score'].apply(lambda x: 1 if x > 3 else 0)
    return df

def data_preprocessing(sentence):
    # Remove HTML tags
    sentence = re.sub(r'<.*?>', ' ', sentence)
    # Remove punctuations and special characters
    sentence = re.sub(r'[^a-zA-Z]', ' ', sentence)
    # Convert to lower case and strip extra spaces
    sentence = sentence.lower().strip()
    sentence = re.sub(' +', ' ', sentence)
    # Remove stop words (excluding negatives)
    word_tokens = sentence.split()
    cleaned_text = [word for word in word_tokens if word not in STOP_WORDS]
    # Stemming
    cleaned_text = [PORTER_STEMMER.stem(word) for word in cleaned_text]
    sentence = ' '.join(cleaned_text)
    return sentence

def preprocess_dataframe(df):
    df = df.dropna(subset=['Text'])
    df['Cleaned_Text'] = df['Text'].apply(data_preprocessing)
    return df

def text_to_tfidf(train_corpus, test_corpus):
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_corpus)
    X_test = vectorizer.transform(test_corpus)
    return X_train, X_test, vectorizer

def train_and_evaluate(X_train, y_train, X_test, y_test):
    results = {}
    # Logistic Regression (main classifier)
    lr = LogisticRegression(class_weight='balanced', max_iter=1500, random_state=42)
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    results['LogisticRegression'] = {
        'model': lr,
        'accuracy': accuracy_score(y_test, y_pred_lr),
        'f1': f1_score(y_test, y_pred_lr),
        'report': classification_report(y_test, y_pred_lr)
    }
 
    return results

## Hyperparameter tuning removed; using known best parameters directly

if __name__ == "__main__":
    # 1. Load data
    df = pd.read_csv("Reviews.csv")
    # For development/testing, sample a subset for speed (remove/comment this line for full data)
    # df = df.sample(n=5000, random_state=42)
    # 2. Label data
    df = label_sentiment(df)
    # 3. Preprocess text
    df = preprocess_dataframe(df)
    # 4. Prepare features and labels
    X = df['Cleaned_Text']
    y = df['Class_Labels']
    # 5. Split train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # 6. Convert text to TFIDF
    X_train_tfidf, X_test_tfidf, vectorizer = text_to_tfidf(X_train, X_test)
    # 7. Train and evaluate final model with known best parameters
    import joblib
    best_params = {'C': 1, 'solver': 'liblinear'}  # Update these if your best params are different
    final_model = LogisticRegression(class_weight='balanced', max_iter=1500, random_state=42, **best_params)
    final_model.fit(X_train_tfidf, y_train)
    # Evaluate on test set
    y_pred_test = final_model.predict(X_test_tfidf)
    test_acc = accuracy_score(y_test, y_pred_test)
    test_f1 = f1_score(y_test, y_pred_test)
    test_report = classification_report(y_test, y_pred_test)
    print("\nFinal Model Results (Test Data):")
    print(f"Accuracy: {test_acc:.4f}")
    print(f"F1 Score: {test_f1:.4f}")
    print(test_report)
    # Evaluate on train set
    y_pred_train = final_model.predict(X_train_tfidf)
    train_acc = accuracy_score(y_train, y_pred_train)
    train_f1 = f1_score(y_train, y_pred_train)
    train_report = classification_report(y_train, y_pred_train)
    print("\nFinal Model Results (Train Data):")
    print(f"Accuracy: {train_acc:.4f}")
    print(f"F1 Score: {train_f1:.4f}")
    print(train_report)
    # Refit on all data for production use
    X_all_tfidf = vectorizer.transform(X)
    final_model.fit(X_all_tfidf, y)
    joblib.dump(final_model, 'final_sentiment_model.pkl')
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    print("\nFinal model saved as 'final_sentiment_model.pkl'.")
    print("Vectorizer saved as 'tfidf_vectorizer.pkl'.")


