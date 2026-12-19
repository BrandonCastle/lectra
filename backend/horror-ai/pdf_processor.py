import pymupdf
import re


def extract_text(file_path):
    pages = []

    with pymupdf.open(file_path) as document:
        for page in document:
            pages.append(page.get_text())

    text = "\n".join(pages)

    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)

    # Remove page numbers
    text = re.sub(r"Page\s+\d+\s+of\s+\d+", "", text)

    # Remove timestamps
    text = re.sub(
        r"\d{4}/\d{1,2}/\d{1,2},\s*\d{1,2}:\d{2}\s*[AP]M",
        "",
        text
    )

    # Remove repeated headers
    text = text.replace("Dracula | Project Gutenberg", "")

    # Find the actual first chapter
    match = re.search(
        r"CHAPTER\s+I\s+JONATHAN HARKER",
        text,
        re.IGNORECASE
    )

    if match:
        text = text[match.start():]

    # Remove Gutenberg ending and license
    text = re.split(
        r"\*\*\* END OF THE PROJECT GUTENBERG",
        text
    )[0]

    return text.strip()

def split_text(text, chunk_size=300):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks


if __name__ == "__main__":
    text = extract_text("books/book.pdf")
    chunks = split_text(text)

    print(f"Total words: {len(text.split())}")
    print(f"Total chunks: {len(chunks)}")

    if chunks:
        print("\nFirst chunk:")
        print(chunks[0])
    else:
        print("No readable text found.")