
from pathlib import Path
import sqlite3
import sys

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

RAW_FOLDER = PROJECT_ROOT / "data" / "raw"

# --------------------------------------------------
# DATABASE IMPORTS
# --------------------------------------------------

from src.database_manager import (
    create_research_papers_table,
    register_research_paper,
    DATABASE_PATH
)


# --------------------------------------------------
# INGEST ALL PAPERS
# --------------------------------------------------

def ingest_all_papers():

    print("\nMEDILIT - BATCH PAPER INGESTION")
    print("=" * 50)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"PDF folder: {RAW_FOLDER}")

    if not RAW_FOLDER.exists():
        print("ERROR: data/raw folder does not exist!")
        return

    create_research_papers_table()

    # Find PDF files
    pdf_files = sorted(RAW_FOLDER.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/raw/")
        return

    print(f"Found {len(pdf_files)} PDF files.")

    successful = 0
    failed = []

    for index, pdf_path in enumerate(pdf_files, start=1):

        print(f"\n[{index}/{len(pdf_files)}] Processing: {pdf_path.name}")

        try:
            register_research_paper(pdf_path)
            successful += 1
            print("Status: Completed")

        except Exception as error:
            failed.append((pdf_path.name, str(error)))
            print(f"Status: Failed - {error}")

    # --------------------------------------------------
    # DATABASE VERIFICATION
    # --------------------------------------------------

    connection = sqlite3.connect(str(DATABASE_PATH))
    cursor = connection.cursor()

    cursor.execute("""
        SELECT COUNT(*)
        FROM research_papers
        WHERE file_type = 'PDF'
    """)

    total_papers = cursor.fetchone()[0]
    connection.close()

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 50)
    print("INGESTION SUMMARY")
    print("=" * 50)

    print(f"PDF files found: {len(pdf_files)}")
    print(f"Successfully processed: {successful}")
    print(f"Failed: {len(failed)}")
    print(f"Total PDF records in database: {total_papers}")

    if failed:
        print("\nFiles requiring attention:")
        for filename, error in failed:
            print(f"- {filename}: {error}")


if __name__ == "__main__":
    ingest_all_papers()
