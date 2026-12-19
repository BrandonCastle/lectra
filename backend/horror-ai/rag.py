import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class BookRAG:

    def __init__(self, chunks):
        self.chunks = chunks

        texts = [chunk["text"] for chunk in chunks]

        self.vectorizer = TfidfVectorizer()
        self.document_vectors = self.vectorizer.fit_transform(texts)

    def retrieve(self, question, top_k=5):
        question_vector = self.vectorizer.transform([question])

        scores = cosine_similarity(
            question_vector,
            self.document_vectors
        )[0]

        indices = scores.argsort()[::-1][:top_k]

        return [
            self.chunks[i]
            for i in indices
            if scores[i] > 0
        ]


if __name__ == "__main__":
    with open("data/analyzed_book.json", encoding="utf-8") as file:
        chunks = json.load(file)

    rag = BookRAG(chunks)

    question = input("Ask about the book: ")

    for result in rag.retrieve(question):
        print("\nChunk:", result["chunk_id"])
        print(result["text"])