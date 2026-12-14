
import json
import urllib.request
import urllib.error

from src.paper_search import semantic_search

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


def ask_medilit(question):
    print("\nSearching research papers...")
    candidates = semantic_search(question, top_k=15)

    results = []
    paper_counts = {}

    for result in candidates:
        paper_id = result["paper_id"]
        if paper_counts.get(paper_id, 0) < 2:
           results.append(result)
           paper_counts[paper_id] = paper_counts.get(paper_id, 0) + 1

        if len(results) == 5:
           break

    if not results:
        print("No relevant research evidence found.")
        return

    context_parts = []

    for i, result in enumerate(results, start=1):
        context_parts.append(
            f"[S{i}] Paper: {result['title']}\n"
            f"Page: {result['page_number']}\n"
            f"Evidence: {result['text']}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are MediLit Intelligence, an academic research assistant.

Answer the question using ONLY the research evidence below.

Rules:
- Do not invent facts.
- Cite claims using [S1], [S2], etc.
- If evidence is insufficient, say so.
- Distinguish evidence from assumptions.

RESEARCH EVIDENCE:
{context}

QUESTION:
{question}

ANSWER:
"""

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1}
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    print("\nGenerating evidence-based answer with Qwen...\n")

    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read().decode("utf-8"))

        print("=" * 65)
        print("MEDILIT INTELLIGENCE - ANSWER")
        print("=" * 65)
        print(data.get("response", "No answer returned."))

    except urllib.error.URLError as error:
        print("Could not connect to Ollama.")
        print("Make sure Ollama is running.")
        print(error)

    print("\n" + "=" * 65)
    print("RETRIEVED RESEARCH SOURCES")
    print("=" * 65)

    for i, result in enumerate(results, start=1):
        print(f"\n[S{i}] {result['title']}")
        print(f"Page: {result['page_number']}")
        print(f"Similarity: {result['score']:.4f}")
        print(f"Evidence: {result['text'][:500]}")


if __name__ == "__main__":
    question = input("Enter your research question: ").strip()

    if question:
        ask_medilit(question)
    else:
        print("Please enter a question.")
