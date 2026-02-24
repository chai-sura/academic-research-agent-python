import re
from typing import List


def clean_text(text: str) -> str:
    """
    Basic cleaning:
    - Remove extra whitespace
    - Remove references section
    """
    split_patterns = ["references", "bibliography"]
    lower_text = text.lower()

    for pattern in split_patterns:
        idx = lower_text.find(pattern)
        if idx != -1:
            text = text[:idx]
            break

    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 350, overlap: int = 100) -> List[str]:
    """
    Splits text into overlapping chunks.
    
    chunk_size = number of words per chunk
    overlap = number of words overlapping between chunks
    """
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        cititaion_count = chunk.count('[')
        if cititaion_count < 5:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks