import json
from pdf_processor import extract_text, split_text
from predict import analyze_text


def analyze_book(file_path):
    text = extract_text(file_path)
    chunks = split_text(text)

    if not chunks:
        raise ValueError("No readable text found in PDF.")

    results = []

    for index, chunk in enumerate(chunks):
        analysis = analyze_text(chunk)

        results.append({
            "chunk_id": index + 1,
            "text": chunk,
            **analysis
        })

    return results


if __name__ == "__main__":
    results = analyze_book("books/book.pdf")

    print(f"Analyzed {len(results)} chunks")

    with open("data/analyzed_book.json", "w",
              encoding="utf-8") as file:
        json.dump(results, file, indent=2,
                  ensure_ascii=False)

    print("Analysis saved successfully!")