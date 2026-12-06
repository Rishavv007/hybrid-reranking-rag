
import re


def split_long_sentence(sentence: str, chunk_size: int):
    """
    Split unusually long sentences at word boundaries.
    """

    words = sentence.split()
    pieces = []
    current = []

    for word in words:

        candidate = " ".join(current + [word])

        if len(candidate) <= chunk_size:
            current.append(word)

        else:
            if current:
                pieces.append(" ".join(current))

            current = [word]

    if current:
        pieces.append(" ".join(current))

    return pieces


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
):
    """
    Create sentence-aware chunks with word-boundary overlap.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")

    # Normalize unnecessary whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    # Split text into sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)

    # Handle sentences longer than chunk_size
    units = []

    for sentence in sentences:

        sentence = sentence.strip()

        if not sentence:
            continue

        if len(sentence) > chunk_size:
            units.extend(
                split_long_sentence(sentence, chunk_size)
            )
        else:
            units.append(sentence)

    chunks = []
    current = []

    for unit in units:

        candidate = " ".join(current + [unit])

        if len(candidate) <= chunk_size:
            current.append(unit)

        else:

            if current:
                chunks.append(" ".join(current))

            # Retain previous context for overlap
            overlap_units = []
            overlap_length = 0

            for previous in reversed(current):

                additional_length = len(previous) + (
                    1 if overlap_units else 0
                )

                if overlap_length + additional_length > overlap:
                    break

                overlap_units.insert(0, previous)
                overlap_length += additional_length

            current = overlap_units + [unit]

    if current:
        chunks.append(" ".join(current))

    return chunks
