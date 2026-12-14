import sqlite3
import hashlib
import re
import sys
from pathlib import Path

# Ensure the project root is importable when this file is run directly
# with: python src\database_manager.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.document_processor import (
    process_pdf,
    process_docx,
    process_txt,
    extract_pdf_metadata,
)


# ============================================================
# 1. DATABASE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "database" / "medilit.db"


def get_connection():
    """Connect to the MediLit SQLite database."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE_PATH)


# ============================================================
# 2. DATABASE TABLE AND MIGRATION
# ============================================================

def create_research_papers_table():
    """Create the research papers table if it does not exist."""
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS research_papers (
                paper_id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                authors TEXT,
                publication_year INTEGER,
                file_path TEXT NOT NULL,
                file_type TEXT NOT NULL,
                extracted_text TEXT
            )
        """)


def add_extracted_text_column():
    """Add extracted_text column to older databases if needed."""
    with get_connection() as connection:
        columns = {
            row[1] for row in connection.execute(
                "PRAGMA table_info(research_papers)"
            ).fetchall()
        }

        if "extracted_text" not in columns:
            connection.execute("""
                ALTER TABLE research_papers
                ADD COLUMN extracted_text TEXT
            """)


# ============================================================
# 3. DOCUMENT FINGERPRINTING
# ============================================================

def normalize_document_text(text):
    """Normalize text for duplicate comparison."""
    text = (text or "").lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def calculate_content_hash(text):
    """
    Generate a SHA-256 fingerprint from normalized document text.
    This detects exact textual duplicates even when filenames differ.
    """
    normalized = normalize_document_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _word_shingles(text, shingle_size=5):
    """
    Return a set of consecutive word shingles.

    Five-word shingles tolerate small formatting changes while retaining
    enough context to reduce accidental matches from common single words.
    """
    words = normalize_document_text(text).split()
    if len(words) < shingle_size:
        return set()

    return {
        tuple(words[index:index + shingle_size])
        for index in range(len(words) - shingle_size + 1)
    }


def _jaccard_similarity(set_a, set_b):
    """Calculate Jaccard similarity between two shingle sets."""
    if not set_a or not set_b:
        return 0.0

    union_size = len(set_a | set_b)
    if union_size == 0:
        return 0.0

    return len(set_a & set_b) / union_size


def find_near_duplicate_documents(
    threshold=0.80,
    shingle_size=5,
    min_words=100,
):
    """
    Find likely near-duplicate documents using word-shingle Jaccard similarity.

    This is a candidate detector, not proof of plagiarism or duplicate
    publication. Results must be reviewed by a person.

    Args:
        threshold: Minimum Jaccard similarity, between 0 and 1.
        shingle_size: Number of consecutive words per shingle.
        min_words: Ignore documents shorter than this number of words.

    Returns:
        List of dictionaries containing the two papers and similarity.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be greater than 0 and at most 1.")
    if shingle_size < 1:
        raise ValueError("shingle_size must be at least 1.")
    if min_words < shingle_size:
        raise ValueError("min_words must be at least shingle_size.")

    ensure_document_columns()

    with get_connection() as connection:
        rows = connection.execute("""
            SELECT paper_id, title, extracted_text, content_hash
            FROM research_papers
            ORDER BY paper_id
        """).fetchall()

    documents = []
    for paper_id, title, text, content_hash in rows:
        words = normalize_document_text(text).split()
        if len(words) < min_words:
            continue

        documents.append({
            "paper_id": paper_id,
            "title": title,
            "content_hash": content_hash,
            "word_count": len(words),
            "shingles": _word_shingles(text, shingle_size),
        })

    matches = []

    for index, first in enumerate(documents):
        for second in documents[index + 1:]:
            # Exact duplicates are already handled by SHA-256 registration.
            if (
                first["content_hash"]
                and first["content_hash"] == second["content_hash"]
            ):
                continue

            similarity = _jaccard_similarity(
                first["shingles"],
                second["shingles"],
            )

            if similarity >= threshold:
                matches.append({
                    "paper_id_1": first["paper_id"],
                    "title_1": first["title"],
                    "paper_id_2": second["paper_id"],
                    "title_2": second["title"],
                    "similarity": round(similarity, 4),
                    "word_count_1": first["word_count"],
                    "word_count_2": second["word_count"],
                    "method": (
                        f"{shingle_size}-word shingle Jaccard similarity"
                    ),
                })

    matches.sort(key=lambda item: item["similarity"], reverse=True)
    return matches


def detect_near_duplicates(threshold=0.80):
    """Convenience alias for the near-duplicate detector."""
    return find_near_duplicate_documents(threshold=threshold)


# ============================================================
# 4. AUTOMATIC DOCUMENT CLASSIFICATION
# ============================================================

def classify_document(text):
    """
    Rule-based classification of medical research documents.
    Classification is based on keyword frequency.
    """
    text = (text or "").lower()

    categories = {
        "Brain Tumour": [
            "brain tumor", "brain tumour", "glioma", "mri brain"
        ],
        "Breast Cancer": [
            "breast cancer", "histopathology", "carcinoma"
        ],
        "Chest X-Ray": [
            "chest x-ray", "chest radiograph", "thoracic pathology"
        ],
        "COVID-19": [
            "covid-19", "coronavirus", "sars-cov-2"
        ],
        "Osteoporosis": [
            "osteoporosis", "bone mineral density"
        ],
        "Pancreatitis": [
            "pancreatitis", "pancreatic necrosis"
        ],
        "Medical AI": [
            "deep learning", "machine learning", "neural network"
        ],
    }

    scores = {
        category: sum(text.count(keyword) for keyword in keywords)
        for category, keywords in categories.items()
    }

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return "Other Medical Research"

    return best_category


# ============================================================
# 5. DATABASE SCHEMA MIGRATION
# ============================================================

def ensure_document_columns():
    """
    Add metadata columns and migrate existing documents.
    Existing records receive content hashes and classifications.
    """
    create_research_papers_table()
    add_extracted_text_column()

    with get_connection() as connection:
        columns = {
            row[1] for row in connection.execute(
                "PRAGMA table_info(research_papers)"
            ).fetchall()
        }

        if "content_hash" not in columns:
            connection.execute("""
                ALTER TABLE research_papers
                ADD COLUMN content_hash TEXT
            """)

        if "category" not in columns:
            connection.execute("""
                ALTER TABLE research_papers
                ADD COLUMN category TEXT
            """)

        rows = connection.execute("""
            SELECT paper_id, extracted_text
            FROM research_papers
            WHERE content_hash IS NULL OR category IS NULL
        """).fetchall()

        for paper_id, extracted_text in rows:
            content_hash = calculate_content_hash(extracted_text)
            category = classify_document(extracted_text)

            connection.execute("""
                UPDATE research_papers
                SET content_hash = ?, category = ?
                WHERE paper_id = ?
            """, (content_hash, category, paper_id))


# ============================================================
# 6. DOCUMENT REGISTRATION AND EXACT DUPLICATE DETECTION
# ============================================================

def register_research_paper(file_path):
    """
    Register, update or reject a duplicate document.

    Supported formats: PDF, DOCX and TXT.
    Returns a dictionary describing the registration result.
    """
    ensure_document_columns()

    file_path = Path(file_path).resolve()

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    extension = file_path.suffix.lower()

    if extension == ".pdf":
        result = process_pdf(file_path)
        extracted_text = "\n".join(
            page["text"] for page in result["pages"]
        )
        metadata = extract_pdf_metadata(file_path)
        title = metadata.get("title") or file_path.stem
        authors = metadata.get("authors")
        publication_year = metadata.get("publication_year")

    elif extension == ".docx":
        result = process_docx(file_path)
        extracted_text = result["text"]
        title = file_path.stem
        authors = None
        publication_year = None

    elif extension == ".txt":
        result = process_txt(file_path)
        extracted_text = result["text"]
        title = file_path.stem
        authors = None
        publication_year = None

    else:
        raise ValueError(
            "Unsupported document format. Use PDF, DOCX or TXT."
        )

    if not extracted_text or not extracted_text.strip():
        raise ValueError("The document contains no extractable text.")

    content_hash = calculate_content_hash(extracted_text)
    category = classify_document(extracted_text)
    file_type = extension.replace(".", "").upper()

    with get_connection() as connection:
        duplicate = connection.execute("""
            SELECT paper_id, file_path
            FROM research_papers
            WHERE content_hash = ?
        """, (content_hash,)).fetchone()

        if duplicate:
            paper_id, existing_path = duplicate
            existing_path = Path(existing_path).resolve()

            if existing_path != file_path:
                return {
                    "status": "duplicate",
                    "paper_id": paper_id,
                    "category": category,
                    "message": (
                        "Duplicate document detected. "
                        "Existing document retained."
                    ),
                }

            connection.execute("""
                UPDATE research_papers
                SET title = ?, authors = ?, publication_year = ?,
                    file_type = ?, category = ?
                WHERE paper_id = ?
            """, (
                title, authors, publication_year,
                file_type, category, paper_id
            ))

            return {
                "status": "unchanged",
                "paper_id": paper_id,
                "category": category,
                "message": "Document is already up to date.",
            }

        existing_path = connection.execute("""
            SELECT paper_id
            FROM research_papers
            WHERE file_path = ?
        """, (str(file_path),)).fetchone()

        if existing_path:
            paper_id = existing_path[0]

            connection.execute("""
                UPDATE research_papers
                SET title = ?, authors = ?, publication_year = ?,
                    file_type = ?, extracted_text = ?, content_hash = ?,
                    category = ?
                WHERE paper_id = ?
            """, (
                title, authors, publication_year, file_type,
                extracted_text, content_hash, category, paper_id
            ))

            return {
                "status": "updated",
                "paper_id": paper_id,
                "category": category,
                "message": "Existing document content updated.",
            }

        cursor = connection.execute("""
            INSERT INTO research_papers (
                title, authors, publication_year, file_path,
                file_type, extracted_text, content_hash, category
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            title, authors, publication_year, str(file_path),
            file_type, extracted_text, content_hash, category
        ))

        return {
            "status": "inserted",
            "paper_id": cursor.lastrowid,
            "category": category,
            "message": "New document registered successfully.",
        }


# ============================================================
# 7. UPDATE DOCUMENT METADATA
# ============================================================

def update_research_paper_metadata(
    paper_id,
    title,
    authors,
    publication_year,
):
    """Update metadata for an existing research paper."""
    with get_connection() as connection:
        connection.execute("""
            UPDATE research_papers
            SET title = ?, authors = ?, publication_year = ?
            WHERE paper_id = ?
        """, (title, authors, publication_year, paper_id))


# ============================================================
# 8. INSERT DOCUMENT
# ============================================================

def insert_research_paper(
    title,
    authors,
    publication_year,
    file_path,
    file_type,
    extracted_text,
):
    """Insert a research paper into the database."""
    ensure_document_columns()

    content_hash = calculate_content_hash(extracted_text)
    category = classify_document(extracted_text)

    with get_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO research_papers (
                title, authors, publication_year, file_path,
                file_type, extracted_text, content_hash, category
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            title, authors, publication_year, file_path,
            file_type, extracted_text, content_hash, category
        ))

        return cursor.lastrowid


# ============================================================
# 9. SEARCH DOCUMENTS BY TITLE
# ============================================================

def search_papers_by_title(keyword):
    """Search research papers by title."""
    with get_connection() as connection:
        results = connection.execute("""
            SELECT paper_id, title, authors, publication_year
            FROM research_papers
            WHERE title LIKE ?
        """, (f"%{keyword}%",)).fetchall()

    return results


# ============================================================
# 10. SEARCH DOCUMENTS BY CONTENT
# ============================================================

def search_papers(keyword):
    """Search research papers by title and extracted text."""
    search_keyword = f"%{keyword}%"

    with get_connection() as connection:
        results = connection.execute("""
            SELECT paper_id, title, authors, publication_year
            FROM research_papers
            WHERE title LIKE ? OR extracted_text LIKE ?
        """, (search_keyword, search_keyword)).fetchall()

    return results


# ============================================================
# 11. SEARCH DOCUMENTS BY PUBLICATION YEAR
# ============================================================

def search_papers_by_year(year):
    """Find research papers by publication year."""
    with get_connection() as connection:
        results = connection.execute("""
            SELECT paper_id, title, authors, publication_year
            FROM research_papers
            WHERE publication_year = ?
        """, (year,)).fetchall()

    return results


# ============================================================
# 12. SEARCH DOCUMENTS BY CATEGORY
# ============================================================

def search_papers_by_category(category):
    """Find research papers belonging to a category."""
    ensure_document_columns()

    with get_connection() as connection:
        results = connection.execute("""
            SELECT paper_id, title, authors, publication_year,
                   file_type, category
            FROM research_papers
            WHERE category = ?
        """, (category,)).fetchall()

    return results


# ============================================================
# 13. GET ALL REGISTERED DOCUMENTS
# ============================================================

def get_all_research_papers():
    """Return all registered documents."""
    ensure_document_columns()

    with get_connection() as connection:
        results = connection.execute("""
            SELECT paper_id, title, authors, publication_year,
                   file_path, file_type, category
            FROM research_papers
            ORDER BY paper_id DESC
        """).fetchall()

    return results


# ============================================================
# 14. DATABASE STATISTICS
# ============================================================

def get_database_statistics():
    """Return document counts by category and format."""
    ensure_document_columns()

    with get_connection() as connection:
        total_documents = connection.execute("""
            SELECT COUNT(*) FROM research_papers
        """).fetchone()[0]

        categories = connection.execute("""
            SELECT category, COUNT(*)
            FROM research_papers
            GROUP BY category
        """).fetchall()

        formats = connection.execute("""
            SELECT file_type, COUNT(*)
            FROM research_papers
            GROUP BY file_type
        """).fetchall()

        hashed_documents = connection.execute("""
            SELECT COUNT(*)
            FROM research_papers
            WHERE content_hash IS NOT NULL
        """).fetchone()[0]

    return {
        "total_documents": total_documents,
        "categories": categories,
        "formats": formats,
        "hashed_documents": hashed_documents,
    }


# ============================================================
# 15. INITIALISE DATABASE
# ============================================================

if __name__ == "__main__":
    create_research_papers_table()
    ensure_document_columns()

    print("\nMediLit database initialised successfully.")
    print(get_database_statistics())

    print("\nChecking for near-duplicate documents...")
    near_duplicates = find_near_duplicate_documents(threshold=0.80)

    if not near_duplicates:
        print("No near-duplicate candidates found at threshold 0.80.")
    else:
        for match in near_duplicates:
            print(
                f"\nSimilarity: {match['similarity']:.1%}"
                f"\n  Paper 1: {match['title_1']}"
                f"\n  Paper 2: {match['title_2']}"
            )
