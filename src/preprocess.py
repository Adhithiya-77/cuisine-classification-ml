import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def load_and_preprocess(path):
    # Load dataset
    df = pd.read_csv(path, encoding='latin1')

    # Select useful columns
    df = df[['Cuisines', 'Restaurant Name', 'City']]
    df = df.dropna()

    # Clean cuisine (take primary cuisine only)
    df['Cuisines'] = df['Cuisines'].apply(lambda x: x.split(',')[0].strip())

    # 🔥 Reduce imbalance (keep top 15 cuisines)
    top_cuisines = df['Cuisines'].value_counts().nlargest(15).index
    df = df[df['Cuisines'].isin(top_cuisines)]

    # 🔥 Better text feature (NO leakage)
    df['text'] = (
        df['Restaurant Name'].str.lower() + " " +
        df['City'].str.lower()
    )

    # 🔥 Advanced TF-IDF
    vectorizer = TfidfVectorizer(
        stop_words='english',
        ngram_range=(1, 2),      # unigram + bigram
        max_features=5000        # limit vocabulary
    )

    X = vectorizer.fit_transform(df['text'])
    y = df['Cuisines']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test