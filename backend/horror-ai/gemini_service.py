import os
import json
from dotenv import load_dotenv
from google import genai
from rag import BookRAG

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def ask_book(question, rag):
    passages = rag.retrieve(question, top_k=5)

    if not passages:
        return "No relevant passages found in this book."

    context = "\n\n".join(
        f"Chunk {p['chunk_id']}:\n{p['text']}"
        for p in passages
    )

    prompt = f"""
    You are a book analysis assistant.

    Answer the question using only the provided book passages.
    Do not invent information.
    If the evidence is insufficient, say so.
    Cite the relevant chunk IDs.

    Book passages:
    {context}

    Question:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


if __name__ == "__main__":
    with open("data/analyzed_book.json",
              encoding="utf-8") as file:
        chunks = json.load(file)

    rag = BookRAG(chunks)

    question = input("Ask about the book: ")
    answer = ask_book(question, rag)

    print("\nAI Answer:")
    print(answer)