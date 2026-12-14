
from pathlib import Path
import pymupdf  # PyMuPDF
from docx import Document


def process_pdf(file_path):
    """Extract text from a PDF, preserving page numbers."""

    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    pages = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            pages.append({
                "page_number": page_number,
                "text": text
            })

    return {
        "filename": pdf_path.name,
        "file_type": "PDF",
        "total_pages": len(pages),
        "pages": pages
    }


def process_docx(file_path):
    """Extract paragraphs from a Word document."""

    docx_path = Path(file_path)

    if not docx_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    document = Document(docx_path)

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return {
        "filename": docx_path.name,
        "file_type": "DOCX",
        "total_paragraphs": len(paragraphs),
        "text": "\n".join(paragraphs)
    }


def process_txt(file_path):
    """Extract text from a TXT document."""

    txt_path = Path(file_path)

    if not txt_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    text = txt_path.read_text(encoding="utf-8")

    return {
        "filename": txt_path.name,
        "file_type": "TXT",
        "text": text
    }


def extract_pdf_metadata(file_path):
    """Extract basic metadata from the first page of a PDF."""

    result = process_pdf(file_path)

    first_page_text = result["pages"][0]["text"]
    import re
    years = re.findall(r"\b20\d{2}\b", first_page_text)
    header_text = first_page_text.split("Abstract")[0].strip()

    lines = [
        line.strip()
        for line in header_text.splitlines()
        if line.strip()
    ]

    # First three lines contain the title in our sample paper
    title = " ".join(lines[:3])

    # The next line contains the authors
    authors = lines[3] if len(lines) > 3 else None

    # Remove numbered institutional affiliation markers
    if authors:
        import re
        authors = re.sub(r"(?<=[A-Za-z])\d+", "", authors)

    return {
    "filename": result["filename"],
    "title": title,
    "authors": authors,
    "publication_year": int(years[-1]) if years else None,
    "first_page_text": first_page_text
}
