from src.preprocess import load_and_preprocess
from src.train import train_models
from src.evaluate import evaluate


def main():
    path = "data/Dataset.csv"

    print("Loading data...")
    X_train, X_test, y_train, y_test = load_and_preprocess(path)

    print("Training models...")
    models = train_models(X_train, y_train)

    print("Evaluating models...")
    results = evaluate(models, X_test, y_test)

    best_model = max(results, key=results.get)
    print(f"\nBest Model: {best_model}")


if __name__ == "__main__":
    main()