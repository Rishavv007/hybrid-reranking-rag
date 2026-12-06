
import fitz
import re
from pathlib import Path


def clean_text(text: str) -> str:
    """
    Conservatively clean PDF-extracted text.
    Preserve word boundaries and hyphens.
    """

    # Normalize Windows and Mac line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Join hyphenated words across line breaks,
    # while retaining the hyphen.
    text = re.sub(r"-[ \t]*\n[ \t]*", "-", text)

    # Convert remaining line breaks into spaces
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing whitespace
    return text.strip()


def load_pdf(file_path: str):

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(file_path)

    pages = []

    with fitz.open(pdf_path) as document:

        for page_number, page in enumerate(document, start=1):

            raw_text = page.get_text("text")

            cleaned_text = clean_text(raw_text)

            pages.append({
                "page_number": page_number,
                "raw_text": raw_text,
                "text": cleaned_text,
                "source": pdf_path.name
            })

    return pages
