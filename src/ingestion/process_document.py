from hashlib import sha1
from pathlib import Path

from ingestion.chunker import chunk_text
from ingestion.pdf_loader import load_pdf


def process_document(file_path: str):
    """Convert one PDF into searchable chunks with stable IDs and metadata."""
    pdf_path = Path(file_path)
    pages = load_pdf(str(pdf_path))
    processed_chunks = []

    for page in pages:
        chunks = chunk_text(
            page["text"],
            chunk_size=500,
            overlap=100,
        )

        for chunk_index, chunk in enumerate(chunks):
            id_source = (
                f"{pdf_path.name}:{page['page_number']}:{chunk_index}:{chunk}"
            )
            chunk_id = sha1(id_source.encode("utf-8")).hexdigest()

            processed_chunks.append({
                "id": chunk_id,
                "text": chunk,
                "source": page["source"],
                "page_number": page["page_number"],
            })

    return processed_chunks


def process_directory(directory_path: str):
    """Process every PDF in a directory and merge the resulting chunks."""
    directory = Path(directory_path)

    if not directory.exists():
        raise FileNotFoundError(directory)

    if not directory.is_dir():
        raise NotADirectoryError(directory)

    all_chunks = []
    for pdf_path in sorted(directory.glob("*.pdf")):
        all_chunks.extend(process_document(str(pdf_path)))

    return all_chunks


if __name__ == "__main__":
    results = process_directory("data")

    print("Total chunks:", len(results))

    for item in results[:3]:
        print("\nChunk:", item["text"])
        print("Metadata:", {
            "source": item["source"],
            "page_number": item["page_number"],
        })
