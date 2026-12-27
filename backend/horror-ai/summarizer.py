from gemini_service import client
import json
import re
import time

from google.genai import errors


def generate(prompt):
    for wait in (2, 4, 8, 16, None):
        try:
            return client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
        except errors.APIError as e:
            if wait is None or e.code not in (429, 500, 503):
                raise
            time.sleep(wait)


def keep_valid_citations(summary, chunks):
    pages = [int(n) for c in chunks for n in re.findall(r"^\[.*?, p\.(\d+)\]", c["text"])]
    if not pages:
        return summary

    def fix(match):
        kept = []
        for part in re.split(r"[,;]", match.group(1)):
            numbers = [int(n) for n in re.findall(r"\d+", part)]
            if numbers and all(min(pages) <= n <= max(pages) for n in numbers):
                kept.append(re.sub(r"\bpp?\.\s*", "", part).strip())
        return f" (p.{', '.join(kept)})" if kept else ""

    return re.sub(r"\s*\((pp?\.[^()]*)\)", fix, summary)


def summarize_batch(batch):
    context = "\n\n".join(
        chunk["text"]
        for chunk in batch
    )

    prompt = f"""
    Write study notes for a student from the course material below.

    Organise the notes by topic, in the order the material covers them.
    For each topic, write:
    - A heading with the topic name and its pages, like: ### Microscopy (p.13-20)
    - Two or three plain sentences that explain the main idea and why it matters
    - Bullet points for the key terms of that topic, as **Term:** short meaning
    - Any formula or process, written in plain text such as M = I / A, never LaTeX
    - One short example from the material, if it gives one

    When the material compares two or more things, such as two cell types or two
    molecules, add a small Markdown table that compares them side by side.

    Say each fact only once. Put a term under the topic it belongs to.
    Cite pages only in the topic heading, in the form (p.12) or (p.12-15).
    Take page numbers only from the [book, p.N] tag at the start of each passage.
    Ignore page numbers printed inside the passage, and never cite figure,
    section or equation numbers as pages.
    Leave out anything the material does not cover.
    Use only the text below. Do not invent information.

    Section:
    {context}
    """

    response = generate(prompt)

    return response.text


def summarize_book(chunks, batch_size=60):
    summaries = []

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        print(f"Summarizing batch {i // batch_size + 1}...")

        summary = keep_valid_citations(summarize_batch(batch), batch)
        summaries.append(summary)

    combined = "\n\n".join(summaries)

    prompt = f"""
    Combine these study notes, which are in order, into one set of notes for a student.

    Use this structure:
    1. ## Key points: three to five bullet points with the most important ideas
       to remember. Each one is a full sentence that teaches something.
       Do not describe the notes themselves.
    2. One section per topic, in the original order, each with a ### heading
       that keeps its page citation. Merge sections about the same topic.
       Keep the explanation sentences, key terms, plain-text formulas, examples
       and comparison tables.
    3. ## Check yourself: three short questions a student should be able to answer
       after reading, without answers.

    Say each fact only once. Write formulas in plain text, never LaTeX.
    Cite pages only in the ### topic headings, in the form (p.12) or (p.12-15).
    Use only the notes below. Do not invent information.

    Section summaries:
    {combined}
    """

    response = generate(prompt)

    return keep_valid_citations(response.text, chunks)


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