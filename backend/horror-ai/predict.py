import joblib

content_model = joblib.load("models/content_type.joblib")
importance_model = joblib.load("models/importance.joblib")
horror_model = joblib.load("models/horror_type.joblib")


def analyze_text(text):
    return {
        "content_type": content_model.predict([text])[0],
        "importance": importance_model.predict([text])[0],
        "horror_type": horror_model.predict([text])[0]
    }


if __name__ == "__main__":
    text = input("Enter a book passage: ")
    result = analyze_text(text)

    for key, value in result.items():
        print(f"{key}: {value}")