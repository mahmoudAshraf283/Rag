import os
import json

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

if __name__ == "__main__":
    data_dir = "data"
    all_text = ""

    # Read books.json
    books_path = os.path.join(data_dir, "books.json")
    if os.path.exists(books_path):
        with open(books_path, "r", encoding="utf-8") as f:
            books = json.load(f)
            for book in books:
                book_str = f"Book: {book['name']}, Category: {book['category']}, Description: {book['description']}\n"
                all_text += book_str
    # Read additional txt files
    for filename in os.listdir(data_dir):
        if filename.endswith(".txt") and filename != "chunks.txt":
            with open(os.path.join(data_dir, filename), "r", encoding="utf-8") as f:
                all_text += f.read() + "\n"
    # Split into chunks
    chunks = chunk_text(all_text)

    # Save to chunks.txt
    with open("chunks.txt", "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(chunk.strip() + "\n")

    print(f"✅ Processed {len(chunks)} chunks from books.json in {data_dir}/")
