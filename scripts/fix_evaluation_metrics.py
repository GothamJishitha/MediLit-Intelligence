
import json
import re
import sqlite3
from pathlib import Path
from difflib import SequenceMatcher

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "database" / "medilit.db"
RESULTS_PATH = (
    BASE_DIR / "data" / "evaluation" / "results"
    / "evaluation_results.json"
)


def normalize(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def load_paper_titles():
    connection = sqlite3.connect(DB_PATH)

    rows = connection.execute(
        "SELECT title, file_path FROM research_papers"
    ).fetchall()

    connection.close()

    return {
        Path(file_path).name.lower(): title
        for title, file_path in rows
    }


def title_matches(expected_title, retrieved_title):
    a = normalize(expected_title)
    b = normalize(retrieved_title)

    if not a or not b:
        return False

    return (
        a in b
        or b in a
        or SequenceMatcher(None, a, b).ratio() >= 0.85
    )


def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    title_map = load_paper_titles()

    evaluated = [
        item for item in data["results"]
        if item.get("status") == "success"
    ]

    source_hits = 0
    page_hits = 0
    checked = 0

    for item in evaluated:
        filename = str(
            item.get("expected_source_file", "")
        ).lower()

        expected_title = title_map.get(filename)

        if not expected_title:
            item["corrected_source_found"] = False
            item["corrected_page_found"] = False
            continue

        retrieved_titles = item.get("retrieved_sources", [])
        retrieved_pages = item.get("retrieved_pages", [])

        matches = []

        for title, page in zip(retrieved_titles, retrieved_pages):
            if title_matches(expected_title, title):
                matches.append(page)

        source_found = bool(matches)

        expected_page = item.get("expected_source_page")
        page_found = (
            expected_page in matches
            if expected_page is not None
            else False
        )

        item["expected_database_title"] = expected_title
        item["corrected_source_found"] = source_found
        item["corrected_page_found"] = page_found

        source_hits += int(source_found)
        page_hits += int(page_found)
        checked += 1

    data["corrected_retrieval_summary"] = {
        "checked_questions": checked,
        "source_hits": source_hits,
        "source_retrieval_rate": round(
            source_hits / checked, 4
        ) if checked else 0,
        "source_page_hits": page_hits,
        "source_page_retrieval_rate": round(
            page_hits / checked, 4
        ) if checked else 0,
        "note": (
            "Recalculated by matching retrieved paper titles "
            "against database titles. Page success requires "
            "the expected page to occur with a matching title."
        )
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    print("\nCORRECTED RETRIEVAL METRICS")
    print("=" * 40)
    print("Questions checked:", checked)
    print("Source retrieval rate:",
          f"{source_hits / checked:.2%}" if checked else "N/A")
    print("Correct source and page rate:",
          f"{page_hits / checked:.2%}" if checked else "N/A")
    print("\nUpdated:", RESULTS_PATH)


if __name__ == "__main__":
    main()
