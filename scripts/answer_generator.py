
import json
import urllib.request
import urllib.error
import re
from pathlib import Path
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
# Support both package imports and direct execution.
try:
    from src.paper_search import hybrid_search
except ImportError:
    from paper_search import hybrid_search


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"

QUICK_MODEL = "qwen2.5:1.5b"
DETAILED_MODEL = "qwen2.5:3b"

DEFAULT_TOP_K = 5
MAX_SUBQUESTIONS = 4
MAX_PASSAGES_PER_PAPER = 2


# --------------------------------------------------
# OLLAMA CONNECTION
# --------------------------------------------------

def call_ollama(
    prompt,
    temperature=0.1,
    max_tokens=350,
    model_name=None
):
    """Send a request to the local Ollama model."""

    if model_name is None:
        model_name = QUICK_MODEL

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": 4096,
            "num_thread": 8
        }
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=180) as response:
        data = json.loads(response.read().decode("utf-8"))

    return data.get("response", "").strip()


# --------------------------------------------------
# MULTI-STEP QUESTION DETECTION
# --------------------------------------------------

def is_multi_step_question(question):
    """
    Detect questions requiring multiple pieces of evidence
    or comparisons across research papers.
    """

    text = question.lower()

    indicators = [
        "compare",
        "comparison",
        "difference between",
        "similarities",
        "across different papers",
        "across studies",
        "across multiple studies",
        "multiple papers",
        "relationship between",
        "how do",
        "why do",
        "advantages and disadvantages",
        "which performs better",
        "performance of",
        "methods and results",
        "models and datasets",
        "compare the findings",
        "combined evidence",
        "strengths and weaknesses"
    ]

    return any(term in text for term in indicators)


# --------------------------------------------------
# QUERY DECOMPOSITION
# --------------------------------------------------

def decompose_question(question):
    """
    Deterministic decomposition for common compound research questions.
    LLM decomposition is used only as a fallback for other complex forms.
    """
    text = question.strip()
    lower = text.lower()

    # Models + datasets / evaluation questions.
    if re.search(r"\b(models?|architectures?)\b", lower) and re.search(r"\bdatasets?\b", lower):
        topic_match = re.search(
            r"(?:used|applied|evaluated)\s+(?:for|in)\s+(.+?)\s+and\s+(?:what|which)\s+datasets?",
            text, flags=re.I
        )
        if topic_match:
            topic = topic_match.group(1).strip(" ?.")
        else:
            topic = re.sub(r"^(which|what)\s+", "", text, flags=re.I).strip(" ?.")
        return [
            f"Which models or architectures are reported for {topic}?",
            f"Which datasets or image collections are used to train or evaluate models for {topic}?"
        ]

    # Model + performance/result compound.
    if re.search(r"\b(models?|architectures?)\b", lower) and re.search(r"\b(accuracy|performance|results?|scores?)\b", lower):
        return [
            f"Which models or architectures are evaluated in this question: {text}",
            f"What performance metrics and numerical results are reported for those models?"
        ]

    # Comparison or relationship: split on explicit conjunction.
    if re.search(r"\b(compare|comparison|difference|relationship|whereas|versus|vs\.?)\b", lower):
        if " and " in lower:
            left, right = re.split(r"\s+and\s+", text, maxsplit=1, flags=re.I)
            return [
                f"What does the research evidence report about {left.strip(' ?')}?",
                f"What does the research evidence report about {right.strip(' ?')}?",
                f"What similarities or differences are supported between {left.strip(' ?')} and {right.strip(' ?')}?"
            ][:MAX_SUBQUESTIONS]

    # Generic conjunction of two answer targets.
    match = re.search(r"\b(what|which|how|why)\b(.+?)\s+and\s+(what|which|how|why)\b(.+)", text, flags=re.I)
    if match:
        first = (match.group(1) + match.group(2)).strip(" ?.")
        second = (match.group(3) + match.group(4)).strip(" ?.")
        return [first + "?", second + "?"]

    if not is_multi_step_question(text):
        return [text]

    prompt = f"""
Break the research question into 2 to 4 distinct searchable subquestions.
Return JSON only: {{"subquestions":["question 1","question 2"]}}
Do not answer the question.
Question: {text}
"""
    try:
        response = call_ollama(prompt, temperature=0.0, max_tokens=220, model_name=QUICK_MODEL)
        match = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if match:
            items = json.loads(match.group(0)).get("subquestions", [])
            cleaned = list(dict.fromkeys(
                item.strip() for item in items
                if isinstance(item, str) and item.strip()
            ))
            if len(cleaned) >= 2:
                return cleaned[:MAX_SUBQUESTIONS]
    except Exception as error:
        print(f"Question decomposition fallback: {error}")
    return [text]


# --------------------------------------------------
# MULTI-STEP RETRIEVAL
# --------------------------------------------------

def retrieve_multi_step_evidence(question, top_k=5):
    """
    Retrieve passages independently for each subquestion.

    Preserve different passages from the same paper when
    they support different parts of the research question.
    """

    subquestions = decompose_question(question)

    all_results = []

    for step_number, subquestion in enumerate(
        subquestions,
        start=1
    ):
        try:
            results = hybrid_search(
                subquestion,
                top_k=top_k
            )

            for result in results:

                item = result.copy()

                item["retrieval_question"] = subquestion
                item["retrieval_step"] = step_number

                all_results.append(item)

        except Exception as error:
            print(
                f"Retrieval failed for step "
                f"{step_number}: {error}"
            )

    # Retry the original question if all retrieval steps fail.
    if not all_results:

        try:
            results = hybrid_search(
                question,
                top_k=top_k
            )

            for result in results:
                item = result.copy()
                item["retrieval_question"] = question
                item["retrieval_step"] = 1

                all_results.append(item)

        except Exception as error:
            print(f"Fallback retrieval failed: {error}")

    # Merge identical passages, not entire papers.
    merged_passages = {}

    for result in all_results:

        paper_id = result.get("paper_id")
        text = result.get("text", "")
        page = result.get("page_number")

        if paper_id is None or not text.strip():
            continue

        passage_key = (
            paper_id,
            page,
            re.sub(r"\s+", " ", text).strip().lower()
        )

        if passage_key not in merged_passages:

            result["matched_subquestions"] = [
                result["retrieval_question"]
            ]

            result["retrieval_steps"] = [
                result["retrieval_step"]
            ]

            merged_passages[passage_key] = result

        else:

            existing = merged_passages[passage_key]

            if (
                result["retrieval_question"]
                not in existing["matched_subquestions"]
            ):
                existing["matched_subquestions"].append(
                    result["retrieval_question"]
                )

            if (
                result["retrieval_step"]
                not in existing["retrieval_steps"]
            ):
                existing["retrieval_steps"].append(
                    result["retrieval_step"]
                )

            if result.get("score", 0) > existing.get("score", 0):

                matched_questions = existing[
                    "matched_subquestions"
                ]

                matched_steps = existing["retrieval_steps"]

                replacement = result.copy()

                replacement["matched_subquestions"] = (
                    matched_questions
                )

                replacement["retrieval_steps"] = matched_steps

                merged_passages[passage_key] = replacement

    # Rank passages by retrieval score.
    ranked_passages = sorted(
        merged_passages.values(),
        key=lambda item: float(item.get("score", 0) or 0),
        reverse=True
    )

    # Limit the number of passages from any one paper.
    selected = []
    paper_counts = {}

    for result in ranked_passages:

        paper_id = result.get("paper_id")

        count = paper_counts.get(paper_id, 0)

        if count >= MAX_PASSAGES_PER_PAPER:
            continue

        selected.append(result)
        paper_counts[paper_id] = count + 1

        if len(selected) >= top_k:
            break

    return selected, subquestions


# --------------------------------------------------
# SOURCE PREPARATION
# --------------------------------------------------

def prepare_evidence(results):
    """
    Prepare evidence text and source metadata.

    Uses the actual result keys returned by paper_search:
    title, paper_id, page_number, publication_year,
    text and score.
    """

    evidence = []
    sources = []

    for index, result in enumerate(results, start=1):

        source_id = f"S{index}"

        title = result.get("title") or "Unknown paper"
        paper_id = result.get("paper_id")
        page_number = result.get("page_number")
        publication_year = result.get("publication_year")
        file_path = result.get("file_path")
        passage = result.get("text", "")

        if page_number is None:
            page_label = "Not available"
        else:
            page_label = str(page_number)

        matched_questions = result.get(
            "matched_subquestions",
            []
        )

        if not matched_questions:
            matched_questions = [
                result.get("retrieval_question", "")
            ]

        source = {
            "source_id": source_id,
            "paper_id": paper_id,
            "paper_title": title,
            "file_name": (
                Path(file_path).name
                if file_path
                else "Unknown"
            ),
            "page": page_number,
            "publication_year": publication_year,
            "similarity": round(
                float(result.get("score", 0) or 0), 4
            ),
            "semantic_score": round(
                float(result.get("semantic_score", 0) or 0), 4
            ),
            "bm25_score": round(
                float(result.get("bm25_score", 0) or 0), 4
            ),
            "entity_score": round(
                float(result.get("entity_score", 0) or 0), 4
            ),
            "retrieval_mode": result.get(
                "retrieval_mode",
                "hybrid"
            ),
            "query_type": result.get("query_type"),
            "temporal_status": result.get("temporal_status"),
            "passage": passage,
            "matched_subquestions": matched_questions,
            "retrieval_steps": result.get(
                "retrieval_steps",
                []
            )
        }

        sources.append(source)

        evidence.append(
            f"""
[{source_id}]
Paper title: {title}
Paper ID: {paper_id}
Publication year: {publication_year}
Page: {page_label}
Retrieved for: {", ".join(matched_questions)}

Passage:
{passage}
"""
        )

    return "\n\n".join(evidence), sources


# --------------------------------------------------
# ANSWER GENERATION
# --------------------------------------------------

def generate_answer(
    question,
    top_k=DEFAULT_TOP_K,
    verify=False,
    multi_step=True
):
    """
    Generate evidence-grounded research answers.

    Features:
    - Hybrid retrieval
    - Multi-step query decomposition
    - Multi-paper evidence aggregation
    - Source and page citations
    - Optional second-pass evidence audit
    """

    if not question or not question.strip():
        raise ValueError("Please enter a research question.")

    # STEP 1: Retrieve research evidence.
    if multi_step:

        results, subquestions = retrieve_multi_step_evidence(
            question,
            top_k=top_k
        )

    else:

        results = hybrid_search(
            question,
            top_k=top_k
        )

        subquestions = [question]

    if not results:

        return {
            "question": question,
            "answer": "No relevant research evidence was found.",
            "verification": (
                "Verification skipped because no evidence was found."
            ),
            "verification_method": "Not performed.",
            "sources": [],
            "subquestions": subquestions,
            "multi_step_used": len(subquestions) > 1,
            "retrieval_plan": subquestions
        }

    # STEP 2: Prepare evidence and source metadata.
    context, sources = prepare_evidence(results)

    # STEP 3: Generate answer using retrieved evidence only.
    answer_prompt = f"""
You are MediLit Intelligence, an academic research assistant.

Answer the original research question using ONLY the
research evidence provided below.

ORIGINAL QUESTION:

{question}

RESEARCH SUBQUESTIONS:

{json.dumps(subquestions, indent=2)}

RESEARCH EVIDENCE:

{context}

STRICT RULES:

1. Do not invent facts.
2. Do not use outside knowledge.
3. Cite every factual claim using [S1], [S2], etc.
4. Only cite sources supplied in the evidence.
5. Combine findings from multiple papers when relevant.
6. Explain which source supports each part of the answer.
7. Distinguish methods implemented by a study from methods
   mentioned only in its literature review.
8. Do not claim that different papers agree unless evidence
   supports that conclusion.
9. Mention missing or insufficient evidence.
10. Do not invent dataset names, numerical results or metrics.
11. If a dataset is not identified in a passage, say so.
12. If a reported result is not present in the evidence,
    state that it cannot be established.
13. Do not treat a paper's references as its own experimental
    results.
14. Make clear when evidence comes from a review paper.

Use this structure when appropriate:

- Main findings
- Models and methods
- Datasets
- Reported findings
- Combined interpretation
- Limitations or missing evidence

EVIDENCE-BASED ANSWER:
"""

    try:

        answer = call_ollama(
            answer_prompt,
            temperature=0.1,
            max_tokens=450,
            model_name=QUICK_MODEL
        )

        if not answer:
            answer = "The model returned an empty answer."

    except urllib.error.URLError:

        answer = (
            "Could not connect to Ollama. "
            "Please ensure Ollama is running."
        )

    except Exception as error:

        answer = f"Answer generation failed: {error}"

    # STEP 4: Optional second-pass evidence audit.
    verification = (
        "Detailed evidence verification was not performed. "
        "Enable Detailed Verification to run the additional audit."
    )

    verification_method = (
        "One-pass Qwen answer generation. "
        "No independent verification performed."
    )

    if verify:

        verification_prompt = f"""
You are a strict scientific evidence auditor.

Review the proposed answer against the exact passages.

Evaluate EACH factual claim separately.

For each claim provide:

- Claim
- Citation
- Status: SUPPORTED, PARTIALLY SUPPORTED, or UNSUPPORTED
- Evidence from the supplied passage
- Explanation

STRICT RULES:

1. Never group different factual claims together.
2. A method appearing in references does not prove implementation.
3. Distinguish implemented methods from literature reviews.
4. Check whether each cited passage supports its claim.
5. Do not invent evidence or source IDs.
6. If evidence is insufficient, mark it UNSUPPORTED.
7. Identify claims that combine evidence from different papers.
8. Do not treat agreement between sources as proof of correctness.
9. Check dataset names and numerical results against the passages.
10. Identify claims that have no direct supporting quotation.

Finish with:

SUPPORTED CLAIMS:
PARTIALLY SUPPORTED CLAIMS:
UNSUPPORTED CLAIMS:
MISSING INFORMATION:
OVERALL ASSESSMENT:

RESEARCH EVIDENCE:

{context}

PROPOSED ANSWER:

{answer}

DETAILED EVIDENCE AUDIT:
"""

        try:

            verification = call_ollama(
                verification_prompt,
                temperature=0.0,
                max_tokens=550,
                model_name=DETAILED_MODEL
            )

            verification_method = (
                "Second-pass review by Qwen 2.5 3B. "
                "This is an automated model audit, "
                "not independent proof of factual correctness."
            )

        except Exception as error:

            verification = (
                f"Evidence verification failed: {error}"
            )

            verification_method = (
                "Verification could not be completed."
            )

    # STEP 5: Return complete result.
    return {
        "question": question,
        "answer": answer,
        "verification": verification,
        "verification_method": verification_method,
        "sources": sources,
        "subquestions": subquestions,
        "multi_step_used": len(subquestions) > 1,
        "retrieval_plan": subquestions
    }


# --------------------------------------------------
# BASIC MODULE TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("\nMediLit Intelligence - Answer Generator")
    print("----------------------------------------")

    test_question = (
        "Compare the models and datasets used in "
        "brain tumor segmentation studies and explain "
        "their reported findings."
    )

    print("\nQuestion:")
    print(test_question)

    result = generate_answer(
        test_question,
        top_k=5,
        verify=False,
        multi_step=True
    )

    print("\nSUBQUESTIONS:")

    for item in result["subquestions"]:
        print("-", item)

    print("\nMULTI-STEP USED:")
    print(result["multi_step_used"])

    print("\nGENERATED ANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    for source in result["sources"]:

        print(
            source["source_id"],
            "|",
            source["paper_title"],
            "| Page:",
            source["page"],
            "| Year:",
            source["publication_year"]
        )

    print("\n----------------------------------------")
    print("Answer generation test completed.")
