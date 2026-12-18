import json
from pdf_processor import extract_text, split_text
from predict import analyze_text

text = extract_text("books/book.pdf")
chunks = split_text(text)

results = []

for index, chunk in enumerate(chunks):

    analysis = analyze_text(chunk)

    results.append({
        "chunk_id": index + 1,
        "text": chunk,
        **analysis
    })

print(f"Analyzed {len(results)} chunks")

for result in results[:5]:
    print("\nChunk:", result["chunk_id"])
    print("Content type:", result["content_type"])
    print("Importance:", result["importance"])
    print("Horror type:", result["horror_type"])

with open("data/analyzed_book.json", "w", encoding="utf-8") as file:
    json.dump(results, file, indent=2, ensure_ascii=False)

print("\nAnalysis saved successfully!")