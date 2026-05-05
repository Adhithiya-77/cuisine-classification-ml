from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import os


def train_models(X_train, y_train):
    models = {}

    # 🔹 Logistic Regression (BEST for text)
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    models["Logistic Regression"] = lr

    # 🔹 Random Forest
    rf = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf

    # 🔥 Save best model (use Logistic Regression)
    os.makedirs("models", exist_ok=True)
    joblib.dump(lr, "models/model.pkl")

    return models