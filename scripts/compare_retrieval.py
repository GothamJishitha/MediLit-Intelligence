
import json
import re
import sqlite3
import time
from pathlib import Path
from collections import defaultdict

import numpy as np

from paper_search import (
    DATABASE_PATH,
    build_search_index,
    get_model,
    calculate_bm25_scores,
    normalize_scores,
    choose_retrieval_weights,
)


BASE_DIR = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = BASE_DIR / "data" / "evaluation" / "evaluation_questions.json"
OUTPUT_DIR = BASE_DIR / "data" / "evaluation" / "results"

TOP_K = 5


def normalize_text(value):
    value = str(value or "").lower()
    return re.sub(r"[^a-z0-9]+", "", value)


def get_question_data(item):
    question = item.get("question") or item.get("query")
    expected_answer = (
        item.get("expected_answer")
        or item.get("reference_answer")
        or item.get("ground_truth")
        or ""
    )
    source_file = (
        item.get("source_file")
        or item.get("expected_source")
        or item.get("source")
        or ""
    )
    source_page = (
        item.get("source_page")
        or item.get("expected_page")
        or item.get("page_number")
    )

    if not question:
        raise ValueError(f"Question text missing in item: {item}")

    return question, expected_answer, source_file, source_page


def load_questions():
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        data = data.get("questions", data.get("evaluation_questions", []))

    if not data:
        raise ValueError("No evaluation questions found.")

    return data


def load_expected_titles():
    mapping = {}

    with sqlite3.connect(DATABASE_PATH) as connection:
        rows = connection.execute(
            "SELECT title, file_path FROM research_papers"
        ).fetchall()

    for title, file_path in rows:
        if file_path:
            mapping[Path(file_path).name.lower()] = title

    return mapping


def find_expected_title(source_file, title_mapping):
    if not source_file:
        return None

    filename = Path(str(source_file)).name.lower()

    if filename in title_mapping:
        return title_mapping[filename]

    return Path(filename).stem.replace("_", " ").lower()


def retrieve_bm25(query, chunks, top_k):
    scores = calculate_bm25_scores(query, chunks)
    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in indices:
        result = chunks[int(index)].copy()
        result["score"] = float(scores[index])
        results.append(result)

    return results


def retrieve_semantic(query, chunks, embeddings, model, top_k):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    scores = np.dot(embeddings, query_embedding[0])
    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in indices:
        result = chunks[int(index)].copy()
        result["score"] = float(scores[index])
        results.append(result)

    return results


def retrieve_hybrid(query, chunks, embeddings, model, top_k):
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    semantic_scores = np.dot(embeddings, query_embedding[0])
    bm25_scores = calculate_bm25_scores(query, chunks)

    semantic_normalized = normalize_scores(semantic_scores)
    bm25_normalized = normalize_scores(bm25_scores)

    bm25_weight, semantic_weight, mode = choose_retrieval_weights(query)

    combined_scores = (
        bm25_weight * bm25_normalized
        + semantic_weight * semantic_normalized
    )

    indices = np.argsort(combined_scores)[::-1][:top_k]

    results = []

    for index in indices:
        result = chunks[int(index)].copy()
        result["score"] = float(combined_scores[index])
        result["retrieval_mode"] = mode
        results.append(result)

    return results


def evaluate_retrieval(results, expected_title, expected_page):
    source_found = False
    source_page_found = False
    reciprocal_rank = 0.0

    expected_normalized = normalize_text(expected_title)

    for rank, result in enumerate(results, start=1):
        retrieved_title = normalize_text(result.get("title", ""))

        title_match = (
            expected_normalized
            and (
                expected_normalized in retrieved_title
                or retrieved_title in expected_normalized
            )
        )

        if title_match:
            source_found = True

            if reciprocal_rank == 0:
                reciprocal_rank = 1.0 / rank

            retrieved_page = result.get("page_number")

            if (
                expected_page is not None
                and retrieved_page is not None
                and str(retrieved_page) == str(expected_page)
            ):
                source_page_found = True

    return {
        "source_found": source_found,
        "source_page_found": source_page_found,
        "reciprocal_rank": reciprocal_rank,
    }


def run_comparison():
    print("\nLoading evaluation questions...")
    questions = load_questions()
    title_mapping = load_expected_titles()

    print("Loading document search index...")
    chunks, embeddings = build_search_index()
    model = get_model()

    strategies = {
        "BM25": retrieve_bm25,
        "Semantic": retrieve_semantic,
        "Hybrid": retrieve_hybrid,
    }

    summary = defaultdict(list)
    detailed_results = []

    for number, item in enumerate(questions, start=1):
        question, expected_answer, source_file, source_page = (
            get_question_data(item)
        )

        expected_title = find_expected_title(
            source_file, title_mapping
        )

        print(f"\nQuestion {number}/{len(questions)}: {question[:90]}")

        for strategy_name, strategy_function in strategies.items():
            start_time = time.perf_counter()

            if strategy_name == "BM25":
                results = strategy_function(question, chunks, TOP_K)

            elif strategy_name == "Semantic":
                results = strategy_function(
                    question, chunks, embeddings, model, TOP_K
                )

            else:
                results = strategy_function(
                    question, chunks, embeddings, model, TOP_K
                )

            elapsed = time.perf_counter() - start_time

            metrics = evaluate_retrieval(
                results, expected_title, source_page
            )

            summary[strategy_name].append({
                **metrics,
                "time": elapsed,
            })

            detailed_results.append({
                "question_number": number,
                "question": question,
                "strategy": strategy_name,
                "expected_source": source_file,
                "expected_title": expected_title,
                "expected_page": source_page,
                "source_found": metrics["source_found"],
                "source_page_found": metrics["source_page_found"],
                "reciprocal_rank": metrics["reciprocal_rank"],
                "retrieval_time_seconds": round(elapsed, 4),
                "retrieved_sources": [
                    {
                        "title": result.get("title"),
                        "page": result.get("page_number"),
                        "score": result.get("score"),
                    }
                    for result in results
                ],
            })

    print("\n" + "=" * 65)
    print("RETRIEVAL STRATEGY COMPARISON")
    print("=" * 65)

    final_summary = {}

    for strategy_name, records in summary.items():
        total = len(records)

        source_rate = (
            sum(r["source_found"] for r in records) / total * 100
        )

        page_rate = (
            sum(r["source_page_found"] for r in records) / total * 100
        )

        mrr = (
            sum(r["reciprocal_rank"] for r in records) / total
        )

        average_time = (
            sum(r["time"] for r in records) / total
        )

        final_summary[strategy_name] = {
            "questions": total,
            "source_retrieval_rate_percent": round(source_rate, 2),
            "correct_source_and_page_percent": round(page_rate, 2),
            "mean_reciprocal_rank": round(mrr, 4),
            "average_retrieval_time_seconds": round(average_time, 4),
        }

        print(f"\n{strategy_name}")
        print(f"  Source retrieval:       {source_rate:.2f}%")
        print(f"  Correct source + page:  {page_rate:.2f}%")
        print(f"  Mean reciprocal rank:  {mrr:.4f}")
        print(f"  Average retrieval time: {average_time:.4f} seconds")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "evaluation_type": "Retrieval strategy comparison",
        "top_k": TOP_K,
        "number_of_questions": len(questions),
        "summary": final_summary,
        "detailed_results": detailed_results,
    }

    output_path = OUTPUT_DIR / "retrieval_comparison.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\nResults saved to:")
    print(output_path)


if __name__ == "__main__":
    run_comparison()
