
from pathlib import Path
import sys

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.database_manager import (
    get_connection,
    ensure_document_columns,
)
from src.document_intelligence import analyse_document


def create_intelligence_tables():
    """Create tables for extracted entities and relationships."""
    ensure_document_columns()

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS extracted_entities (
            entity_id INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id INTEGER NOT NULL,
            entity_text TEXT NOT NULL,
            entity_type TEXT NOT NULL,
            start_offset INTEGER,
            end_offset INTEGER,
            FOREIGN KEY (paper_id)
                REFERENCES research_papers(paper_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS extracted_relationships (
            relationship_id INTEGER PRIMARY KEY AUTOINCREMENT,
            paper_id INTEGER NOT NULL,
            relation_type TEXT NOT NULL,
            entity_text TEXT NOT NULL,
            entity_type TEXT,
            evidence_sentence TEXT,
            confidence REAL,
            FOREIGN KEY (paper_id)
                REFERENCES research_papers(paper_id)
        )
    """)

    conn.commit()
    conn.close()


def process_paper_entities(paper_id, title, extracted_text):
    """Extract and store entities and relationships for one paper."""
    if not extracted_text:
        return {"entities": 0, "relationships": 0}

    analysis = analyse_document(extracted_text)

    conn = get_connection()
    cursor = conn.cursor()

    # Replace previous extraction results for this paper.
    cursor.execute(
        "DELETE FROM extracted_entities WHERE paper_id = ?",
        (paper_id,)
    )
    cursor.execute(
        "DELETE FROM extracted_relationships WHERE paper_id = ?",
        (paper_id,)
    )

    entities = analysis.get("entities", [])
    relationships = analysis.get("relationships", [])

    for entity in entities:
        cursor.execute("""
            INSERT INTO extracted_entities
            (paper_id, entity_text, entity_type, start_offset, end_offset)
            VALUES (?, ?, ?, ?, ?)
        """, (
            paper_id,
            entity.get("text", ""),
            entity.get("type", "UNKNOWN"),
            entity.get("start"),
            entity.get("end"),
        ))

    for relation in relationships:
        cursor.execute("""
            INSERT INTO extracted_relationships
            (paper_id, relation_type, entity_text, entity_type,
             evidence_sentence, confidence)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            paper_id,
            relation.get("relation", "RELATED_TO"),
            relation.get("entity", ""),
            relation.get("entity_type"),
            relation.get("sentence", ""),
            relation.get("confidence", 0.5),
        ))

    conn.commit()
    conn.close()

    return {
        "entities": len(entities),
        "relationships": len(relationships),
    }


def process_all_papers():
    """Process all papers currently registered in the database."""
    create_intelligence_tables()

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT paper_id, title, extracted_text
        FROM research_papers
        ORDER BY paper_id
    """)

    papers = cursor.fetchall()
    conn.close()

    total_entities = 0
    total_relationships = 0

    print(f"\nProcessing {len(papers)} research papers...\n")

    for paper in papers:
        paper_id, title, extracted_text = paper

        result = process_paper_entities(
            paper_id,
            title,
            extracted_text
        )

        total_entities += result["entities"]
        total_relationships += result["relationships"]

        print(
            f"{title}: "
            f"{result['entities']} entities, "
            f"{result['relationships']} relationships"
        )

    print("\nENTITY PROCESSING COMPLETE")
    print(f"Documents processed: {len(papers)}")
    print(f"Total entities: {total_entities}")
    print(f"Total relationships: {total_relationships}")

    return {
        "documents": len(papers),
        "entities": total_entities,
        "relationships": total_relationships,
    }


def search_entities(search_text):
    """Search extracted entities by text."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT e.entity_text, e.entity_type, p.title, e.paper_id
        FROM extracted_entities e
        JOIN research_papers p ON p.paper_id = e.paper_id
        WHERE LOWER(e.entity_text) LIKE LOWER(?)
        ORDER BY p.title
    """, (f"%{search_text}%",))

    results = cursor.fetchall()
    conn.close()
    return results


def get_paper_entities(paper_id):
    """Return all extracted entities for a paper."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT entity_text, entity_type, start_offset, end_offset
        FROM extracted_entities
        WHERE paper_id = ?
        ORDER BY start_offset
    """, (paper_id,))

    results = cursor.fetchall()
    conn.close()
    return results


def get_paper_relationships(paper_id):
    """Return all extracted relationships for a paper."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT relation_type, entity_text, entity_type,
               evidence_sentence, confidence
        FROM extracted_relationships
        WHERE paper_id = ?
    """, (paper_id,))

    results = cursor.fetchall()
    conn.close()
    return results


def get_cross_document_entity_summary():
    """Summarise how often each entity appears across papers."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            LOWER(entity_text) AS normalised_entity,
            MIN(entity_text) AS entity_text,
            entity_type,
            COUNT(DISTINCT paper_id) AS document_count
        FROM extracted_entities
        GROUP BY LOWER(entity_text), entity_type
        ORDER BY document_count DESC, entity_text
    """)

    results = cursor.fetchall()
    conn.close()
    return results


if __name__ == "__main__":
    process_all_papers()

    print("\nCROSS-DOCUMENT ENTITY SUMMARY")
    for row in get_cross_document_entity_summary()[:20]:
        print(
            f"{row[1]} ({row[2]}) "
            f"appears in {row[3]} document(s)"
        )
