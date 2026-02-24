import fitz  # PyMuPDF
import os

def load_pdf_text(pdf_path: str) -> str:
    """
    Extracts full text from a PDF file.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")

    doc = fitz.open(pdf_path)
    full_text = ""

    for page in doc:
        full_text += page.get_text()

    doc.close()
    return full_text