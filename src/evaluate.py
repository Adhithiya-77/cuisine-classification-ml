from sklearn.metrics import accuracy_score, classification_report


def evaluate(models, X_test, y_test):
    results = {}

    for name, model in models.items():
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        print(f"\n{name} Results:")
        print("Accuracy:", acc)

        # 🔥 Fix warning using zero_division
        print(classification_report(y_test, y_pred, zero_division=0))

        results[name] = acc

    return results