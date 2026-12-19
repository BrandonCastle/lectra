from gemini_service import client
import json


def summarize_batch(batch):
    context = "\n\n".join(
        f"Chunk {chunk['chunk_id']}:\n{chunk['text']}"
        for chunk in batch
    )

    prompt = f"""
    Summarize the following section of a book.

    Include:
    - Important events
    - Character development
    - Conflicts
    - Important discoveries
    - Horror elements

    Preserve chronological order.
    Do not invent information.

    Book section:
    {context}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


def summarize_book(chunks, batch_size=60):
    summaries = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        print(f"Summarizing batch {i // batch_size + 1}...")

        summary = summarize_batch(batch)
        summaries.append(summary)

    combined = "\n\n".join(summaries)

    prompt = f"""
    Combine these chronological section summaries
    into one coherent book summary.

    Include:
    - Overall plot
    - Main characters
    - Major events
    - Central conflicts
    - Horror themes
    - Ending

    Do not invent information.

    Section summaries:
    {combined}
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

    summary = summarize_book(chunks)

    print("\nFinal Book Summary:")
    print(summary)

    with open("data/book_summary.txt", "w",
              encoding="utf-8") as file:
        file.write(summary)

    print("\nSummary saved successfully!")