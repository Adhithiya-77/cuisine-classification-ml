import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import joblib
import os


def load_and_preprocess(path):
    df = pd.read_csv(path, encoding="latin1")

    df = df[['Cuisines', 'Restaurant Name', 'City']]
    df = df.dropna()

    # Keep only primary cuisine
    df['Cuisines'] = df['Cuisines'].apply(lambda x: x.split(',')[0].strip())

    # 🔥 REMOVE RARE CLASSES (IMPORTANT FIX)
    counts = df['Cuisines'].value_counts()
    df = df[df['Cuisines'].isin(counts[counts > 2].index)]

    # Combine text
    df['text'] = (
        df['Restaurant Name'].astype(str).str.lower() + " " +
        df['City'].astype(str).str.lower()
    )

    # TF-IDF
    vectorizer = TfidfVectorizer(
        stop_words='english',
        max_features=5000
    )

    X = vectorizer.fit_transform(df['text'])
    y = df['Cuisines']

    # ✅ Now stratify will work
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Save vectorizer
    os.makedirs("models", exist_ok=True)
    joblib.dump(vectorizer, "models/vectorizer.pkl")

    return X_train, X_test, y_train, y_test