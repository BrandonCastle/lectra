import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

with open("data/analyzed_book.json", encoding="utf-8") as file:
    chunks = json.load(file)

texts = [chunk["text"] for chunk in chunks]

vectorizer = TfidfVectorizer()
document_vectors = vectorizer.fit_transform(texts)


def retrieve(question, top_k=5):
    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        document_vectors
    )[0]

    indices = scores.argsort()[::-1][:top_k]

    return [chunks[i] for i in indices]


if __name__ == "__main__":
    question = input("Ask about the book: ")
    results = retrieve(question)

    for result in results:
        print("\nChunk:", result["chunk_id"])
        print(result["text"])