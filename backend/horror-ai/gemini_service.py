import os
from dotenv import load_dotenv
from google import genai
from rag import retrieve

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def ask_book(question):
    passages = retrieve(question, top_k=5)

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
    question = input("Ask about the book: ")
    answer = ask_book(question)

    print("\nAI Answer:")
    print(answer)