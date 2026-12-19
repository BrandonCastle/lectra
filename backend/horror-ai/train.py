import pandas as pd
import joblib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

# Load datasets
synthetic = pd.read_csv(DATA_DIR / "training.csv")
real = pd.read_csv(DATA_DIR / "real_training.csv")
test = pd.read_csv(DATA_DIR / "real_testing.csv")

# Combine training data
combined = pd.concat([synthetic, real], ignore_index=True)

targets = ["content_type", "importance", "horror_type"]

print(f"Synthetic training: {len(synthetic)}")
print(f"Combined training: {len(combined)}")
print(f"Real testing: {len(test)}")


def train_model(dataset, target):
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(dataset["text"], dataset[target])

    return model


def evaluate_model(model, target):
    predictions = model.predict(test["text"])

    accuracy = accuracy_score(test[target], predictions)

    f1 = f1_score(
        test[target],
        predictions,
        average="macro",
        zero_division=0
    )

    return accuracy, f1


MODEL_DIR.mkdir(exist_ok=True)

for target in targets:

    # Model A: synthetic only
    baseline = train_model(synthetic, target)

    # Model B: synthetic + real
    improved = train_model(combined, target)

    # Evaluate both on unseen real data
    acc_a, f1_a = evaluate_model(baseline, target)
    acc_b, f1_b = evaluate_model(improved, target)

    print(f"\n--- {target} ---")

    print(f"Synthetic only accuracy: {acc_a:.2%}")
    print(f"Combined accuracy: {acc_b:.2%}")
    print(f"Accuracy change: {(acc_b - acc_a) * 100:+.2f} pp")

    print(f"Synthetic only F1: {f1_a:.3f}")
    print(f"Combined F1: {f1_b:.3f}")

    # Save the combined-data model
    joblib.dump(improved, MODEL_DIR / f"{target}.joblib")

print("\nTraining completed!")