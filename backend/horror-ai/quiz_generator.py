import json
from gemini_service import client


def generate_quiz(num_questions=10):
    with open("data/book_summary.txt", encoding="utf-8") as file:
        summary = file.read()

    prompt = f"""
    Generate {num_questions} multiple-choice questions
    based on the following book summary.

    Test the reader on:
    - Characters
    - Plot
    - Important events
    - Conflicts
    - Horror themes

    Each question must have four options,
    one correct answer and a short explanation.

    Return a JSON array using this structure:

    [
        {{
            "question": "Question here",
            "options": ["Option A", "Option B",
                        "Option C", "Option D"],
            "answer": "Option A",
            "explanation": "Explanation here"
        }}
    ]

    Only use information from the summary.

    Book summary:
    {summary}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    return json.loads(response.text)


if __name__ == "__main__":
    quiz = generate_quiz()

    for i, question in enumerate(quiz, start=1):
        print(f"\nQuestion {i}: {question['question']}")

        for letter, option in zip("ABCD", question["options"]):
            print(f"{letter}. {option}")

        print(f"Answer: {question['answer']}")
        print(f"Explanation: {question['explanation']}")

    with open("data/quiz.json", "w", encoding="utf-8") as file:
        json.dump(quiz, file, indent=2, ensure_ascii=False)

    print("\nQuiz saved successfully!")