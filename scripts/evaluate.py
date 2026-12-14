
import json
import csv
import re
import sys
import time
from pathlib import Path
from collections import Counter

from answer_generator import generate_answer


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = BASE_DIR / "data" / "evaluation" / "evaluation_questions.json"
RESULTS_DIR = BASE_DIR / "data" / "evaluation" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b[a-zA-Z0-9]+\b", str(text).lower())


def calculate_token_f1(predicted, expected):
    """Calculate token-level precision, recall and F1."""
    predicted_tokens = tokenize(predicted)
    expected_tokens = tokenize(expected)

    if not predicted_tokens or not expected_tokens:
        return 0.0

    predicted_counts = Counter(predicted_tokens)
    expected_counts = Counter(expected_tokens)

    common = sum((predicted_counts & expected_counts).values())

    precision = common / len(predicted_tokens)
    recall = common / len(expected_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def get_expected_answer(item):
    """Support common evaluation dataset field names."""
    for key in ("expected_answer", "reference_answer", "answer"):
        if item.get(key):
            return str(item[key])

    return ""


def get_answer(result):
    """Extract answer text from the answer generator."""
    if isinstance(result, dict):
        return str(result.get("answer", ""))

    return str(result)


def get_sources(result):
    """Extract retrieved sources."""
    if isinstance(result, dict):
        return result.get("sources", []) or []

    return []


def evaluate():
    if not QUESTIONS_FILE.exists():
        print(f"Evaluation file not found: {QUESTIONS_FILE}")
        return

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = dataset.get("evaluation_questions", [])

    if not questions:
        print("No evaluation questions found.")
        return

    results = []

    print("=" * 65)
    print("MEDILIT INTELLIGENCE - AUTOMATED EVALUATION")
    print("=" * 65)
    print(f"Total questions: {len(questions)}")
    print()

    for index, item in enumerate(questions, start=1):
        question = item.get("question", "").strip()
        expected = get_expected_answer(item)

        if not question:
            print(f"[{index}/{len(questions)}] Skipped: missing question")
            continue

        print(f"[{index}/{len(questions)}] {question}")

        start_time = time.time()

        try:
            response = generate_answer(
                question=question,
                top_k=5,
                verify=False
            )

            elapsed = time.time() - start_time

            predicted = get_answer(response)
            sources = get_sources(response)

            f1 = calculate_token_f1(predicted, expected)

            expected_file = item.get("source_file", "")
            expected_page = item.get("source_page")

            retrieved_files = [
                str(source.get("paper_title", ""))
                for source in sources
            ]

            retrieved_pages = [
                source.get("page")
                for source in sources
            ]

            source_found = False

            if expected_file:
                source_found = any(
                    expected_file.lower() in title.lower()
                    or Path(title).name.lower() == expected_file.lower()
                    for title in retrieved_files
                )

            page_found = (
                expected_page in retrieved_pages
                if expected_page is not None
                else False
            )

            record = {
                "id": item.get("id", index),
                "question": question,
                "expected_answer": expected,
                "generated_answer": predicted,
                "token_f1": round(f1, 4),
                "response_time_seconds": round(elapsed, 2),
                "expected_source_file": expected_file,
                "expected_source_page": expected_page,
                "source_found": source_found,
                "page_found": page_found,
                "retrieved_sources": retrieved_files,
                "retrieved_pages": retrieved_pages,
                "status": "success"
            }

            print(
                f"    F1: {f1:.3f} | "
                f"Time: {elapsed:.2f}s | "
                f"Sources: {len(sources)}"
            )

        except Exception as error:
            elapsed = time.time() - start_time

            record = {
                "id": item.get("id", index),
                "question": question,
                "expected_answer": expected,
                "generated_answer": "",
                "token_f1": 0.0,
                "response_time_seconds": round(elapsed, 2),
                "expected_source_file": item.get("source_file", ""),
                "expected_source_page": item.get("source_page"),
                "source_found": False,
                "page_found": False,
                "retrieved_sources": [],
                "retrieved_pages": [],
                "status": f"failed: {error}"
            }

            print(f"    ERROR: {error}")

        results.append(record)

    successful = [
        item for item in results
        if item["status"] == "success"
    ]

    if successful:
        average_f1 = sum(
            item["token_f1"] for item in successful
        ) / len(successful)

        average_time = sum(
            item["response_time_seconds"] for item in successful
        ) / len(successful)

        source_accuracy = sum(
            item["source_found"] for item in successful
        ) / len(successful)

        page_accuracy = sum(
            item["page_found"] for item in successful
        ) / len(successful)

    else:
        average_f1 = 0
        average_time = 0
        source_accuracy = 0
        page_accuracy = 0

    summary = {
        "total_questions": len(questions),
        "evaluated_questions": len(results),
        "successful_questions": len(successful),
        "failed_questions": len(results) - len(successful),
        "average_token_f1": round(average_f1, 4),
        "average_response_time_seconds": round(average_time, 2),
        "source_retrieval_rate": round(source_accuracy, 4),
        "source_page_retrieval_rate": round(page_accuracy, 4),
        "evaluation_note": (
            "Token F1 is an automatic lexical-overlap metric, "
            "not a human-verified correctness score. "
            "Source and page rates measure retrieval, not answer validity."
        )
    }

    json_path = RESULTS_DIR / "evaluation_results.json"
    csv_path = RESULTS_DIR / "evaluation_results.csv"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            {"summary": summary, "results": results},
            file,
            indent=4,
            ensure_ascii=False
        )

    if results:
        with open(csv_path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )
            writer.writeheader()
            writer.writerows(results)

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)
    print(f"Questions evaluated: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(results) - len(successful)}")
    print(f"Average token F1: {average_f1:.4f}")
    print(f"Average response time: {average_time:.2f} seconds")
    print(f"Source retrieval rate: {source_accuracy:.2%}")
    print(f"Source page retrieval rate: {page_accuracy:.2%}")
    print("\nResults saved:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":
    evaluate()
