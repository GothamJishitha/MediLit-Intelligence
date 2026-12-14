
from pathlib import Path
import sys
import sqlite3
import json
import hashlib
import re
import math
from collections import Counter

import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.document_processor import process_pdf

DATABASE_PATH = BASE_DIR / "database" / "medilit.db"

CACHE_DIR = BASE_DIR / "data" / "cache"

CHUNKS_CACHE = CACHE_DIR / "document_chunks.json"
EMBEDDINGS_CACHE = CACHE_DIR / "document_embeddings.npy"
METADATA_CACHE = CACHE_DIR / "index_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 120
CHUNK_OVERLAP = 30

_model = None
_cached_chunks = None
_cached_embeddings = None
_cached_fingerprint = None


# --------------------------------------------------
# MEDICAL TOPIC DEFINITIONS
# --------------------------------------------------

TOPIC_GROUPS = {
    "brain_tumor": [
        "brain tumor",
        "brain tumour",
        "brain tumors",
        "brain tumours",
        "glioma",
        "glioblastoma",
        "meningioma",
        "brain neoplasm",
        "intracranial tumor",
        "intracranial tumour"
    ],

    "breast_cancer": [
        "breast cancer",
        "breast carcinoma",
        "breast tumor",
        "breast tumour",
        "histopathology",
        "breakhis"
    ],

    "lung_cancer": [
        "lung cancer",
        "lung carcinoma",
        "pulmonary cancer",
        "lung nodule"
    ],

    "covid": [
        "covid-19",
        "covid 19",
        "coronavirus",
        "sars-cov-2",
        "covid pneumonia"
    ],

    "skin_disease": [
        "skin disease",
        "skin lesion",
        "dermatology",
        "melanoma",
        "psoriasis",
        "acne"
    ],

    "osteoporosis": [
        "osteoporosis",
        "bone density",
        "bone mineral density",
        "osteoporotic"
    ],

    "pancreatitis": [
        "pancreatitis",
        "pancreatic inflammation",
        "pancreatic disease"
    ],

    "chest_xray": [
        "chest x-ray",
        "chest xray",
        "chest radiograph",
        "pulmonary opacity"
    ]
}


# Terms that identify common medical imaging methods.
IMAGING_TERMS = [
    "medical image",
    "medical imaging",
    "image segmentation",
    "image classification",
    "mri",
    "magnetic resonance imaging",
    "ct scan",
    "computed tomography",
    "x-ray",
    "radiograph",
    "deep learning",
    "convolutional neural network",
    "cnn",
    "neural network"
]


# --------------------------------------------------
# LOAD EMBEDDING MODEL
# --------------------------------------------------

def get_model():
    """Load the embedding model only once per process."""

    global _model

    if _model is None:
        print("Loading semantic search model...")
        _model = SentenceTransformer(MODEL_NAME)

    return _model


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------

def normalize_text(text):
    """Normalize text for matching and comparison."""

    text = (text or "").lower()

    text = text.replace("ﬁ", "fi")
    text = text.replace("ﬂ", "fl")
    text = text.replace("‑", "-")
    text = text.replace("–", "-")
    text = text.replace("—", "-")

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def contains_phrase(text, phrase):
    """Check a phrase without matching it inside another word."""

    text = normalize_text(text)
    phrase = normalize_text(phrase)

    if not phrase:
        return False

    pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"

    return bool(re.search(pattern, text))


# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------

def split_into_chunks(
    text,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
):
    """Split text into overlapping word-based chunks."""

    words = text.split()

    if not words:
        return []

    chunks = []
    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# --------------------------------------------------
# LOAD PAPERS FROM SQLITE
# --------------------------------------------------

def load_papers():
    """Load registered research papers."""

    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_PATH}"
        )

    with sqlite3.connect(DATABASE_PATH) as connection:

        cursor = connection.cursor()

        cursor.execute("""
            SELECT paper_id, title, file_path,
                   extracted_text, publication_year
            FROM research_papers
            ORDER BY paper_id
        """)

        return cursor.fetchall()


# --------------------------------------------------
# INDEX FINGERPRINT
# --------------------------------------------------

def get_index_fingerprint():
    """Identify whether the document collection has changed."""

    papers = load_papers()

    fingerprint_data = []

    for paper_id, title, file_path, extracted_text, publication_year in papers:

        file_info = None

        if file_path:

            path = Path(file_path)

            if path.exists():

                stat = path.stat()

                file_info = {
                    "size": stat.st_size,
                    "modified": stat.st_mtime
                }

        fingerprint_data.append({
            "paper_id": paper_id,
            "title": title,
            "publication_year": publication_year,
            "file_path": file_path,
            "text_hash": hashlib.sha256(
                (extracted_text or "").encode("utf-8")
            ).hexdigest(),
            "file_info": file_info
        })

    fingerprint_payload = {
        "model": MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "papers": fingerprint_data
    }

    serialized = json.dumps(
        fingerprint_payload,
        sort_keys=True
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


# --------------------------------------------------
# BUILD DOCUMENT CHUNKS
# --------------------------------------------------

def build_document_chunks():
    """Extract text and preserve page references."""

    papers = load_papers()

    all_chunks = []

    for paper_id, title, file_path, extracted_text, publication_year in papers:

        pdf_path = Path(file_path) if file_path else None

        if (
            pdf_path
            and pdf_path.exists()
            and pdf_path.suffix.lower() == ".pdf"
        ):

            document = process_pdf(pdf_path)

            for page in document["pages"]:

                page_number = page["page_number"]
                page_text = page["text"]

                for chunk in split_into_chunks(page_text):

                    all_chunks.append({
                        "paper_id": paper_id,
                        "title": title,
                        "publication_year": publication_year,
                        "page_number": page_number,
                        "text": chunk,
                        "file_path": str(pdf_path)
                    })

        elif extracted_text:

            for chunk in split_into_chunks(extracted_text):

                all_chunks.append({
                    "paper_id": paper_id,
                    "title": title,
                    "publication_year": publication_year,
                    "page_number": None,
                    "text": chunk,
                    "file_path": file_path
                })

    return all_chunks


# --------------------------------------------------
# LOAD SAVED DISK INDEX
# --------------------------------------------------

def load_disk_index(fingerprint):
    """Load saved chunks and embeddings if they are valid."""

    try:

        if not (
            CHUNKS_CACHE.exists()
            and EMBEDDINGS_CACHE.exists()
            and METADATA_CACHE.exists()
        ):
            return None

        with open(METADATA_CACHE, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        if metadata.get("fingerprint") != fingerprint:
            print("Documents changed. Rebuilding search index.")
            return None

        with open(CHUNKS_CACHE, "r", encoding="utf-8") as file:
            chunks = json.load(file)

        embeddings = np.load(
            EMBEDDINGS_CACHE,
            allow_pickle=False
        )

        if len(chunks) != len(embeddings):
            return None

        print(
            f"Loaded saved search index: {len(chunks)} chunks."
        )

        return chunks, embeddings

    except Exception as error:

        print(f"Could not load saved index: {error}")
        return None


# --------------------------------------------------
# SAVE INDEX TO DISK
# --------------------------------------------------

def save_disk_index(chunks, embeddings, fingerprint):
    """Save chunks and embeddings for future application runs."""

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    temporary_chunks = CHUNKS_CACHE.with_suffix(".tmp")
    temporary_embeddings = EMBEDDINGS_CACHE.with_suffix(".tmp")
    temporary_metadata = METADATA_CACHE.with_suffix(".tmp")

    with open(
        temporary_chunks,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(chunks, file, ensure_ascii=False)

    with open(temporary_embeddings, "wb") as file:
        np.save(file, embeddings)

    metadata = {
        "fingerprint": fingerprint,
        "model": MODEL_NAME,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_chunks": len(chunks)
    }

    with open(
        temporary_metadata,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    temporary_chunks.replace(CHUNKS_CACHE)
    temporary_embeddings.replace(EMBEDDINGS_CACHE)
    temporary_metadata.replace(METADATA_CACHE)

    print("Search index saved to disk successfully.")


# --------------------------------------------------
# BUILD OR LOAD SEARCH INDEX
# --------------------------------------------------

def build_search_index(force_rebuild=False):
    """Load cached embeddings or build a new search index."""

    global _cached_chunks
    global _cached_embeddings
    global _cached_fingerprint

    fingerprint = get_index_fingerprint()

    if (
        not force_rebuild
        and _cached_chunks is not None
        and _cached_embeddings is not None
        and _cached_fingerprint == fingerprint
    ):

        print("Using in-memory semantic search index.")

        return _cached_chunks, _cached_embeddings

    if not force_rebuild:

        disk_index = load_disk_index(fingerprint)

        if disk_index is not None:

            _cached_chunks, _cached_embeddings = disk_index
            _cached_fingerprint = fingerprint

            return _cached_chunks, _cached_embeddings

    print("Building a new semantic search index...")

    chunks = build_document_chunks()

    if not chunks:

        raise ValueError(
            "No document text found. Register a research paper first."
        )

    model = get_model()

    texts = [chunk["text"] for chunk in chunks]

    print(
        f"Creating embeddings for {len(texts)} chunks..."
    )

    embeddings = model.encode(
        texts,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    save_disk_index(
        chunks,
        embeddings,
        fingerprint
    )

    _cached_chunks = chunks
    _cached_embeddings = embeddings
    _cached_fingerprint = fingerprint

    print("Semantic search index created successfully!")

    return _cached_chunks, _cached_embeddings


# --------------------------------------------------
# SEMANTIC SEARCH
# --------------------------------------------------

def semantic_search(query, top_k=5, force_rebuild=False):
    """Retrieve the most relevant research passages."""

    if not query or not query.strip():
        raise ValueError("Please enter a search question.")

    chunks, document_embeddings = build_search_index(
        force_rebuild=force_rebuild
    )

    model = get_model()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    scores = np.dot(
        document_embeddings,
        query_embedding[0]
    )

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        result = chunks[int(index)].copy()

        result["score"] = float(scores[index])

        results.append(result)

    return results


# --------------------------------------------------
# BM25 KEYWORD RETRIEVAL
# --------------------------------------------------

def tokenize(text):
    """Convert text into lowercase searchable tokens."""

    return re.findall(r"\b[a-zA-Z0-9]+\b", (text or "").lower())


def calculate_bm25_scores(query, chunks, k1=1.5, b=0.75):
    """BM25 ranking implemented from scratch."""

    query_terms = tokenize(query)

    if not query_terms or not chunks:
        return np.zeros(len(chunks), dtype=np.float32)

    tokenized_documents = [
        tokenize(chunk["text"]) for chunk in chunks
    ]

    document_lengths = [
        len(tokens) for tokens in tokenized_documents
    ]

    total_documents = len(chunks)

    average_length = (
        sum(document_lengths) / total_documents
        if total_documents else 0
    )

    if average_length == 0:
        return np.zeros(total_documents, dtype=np.float32)

    document_frequencies = Counter()

    for tokens in tokenized_documents:
        document_frequencies.update(set(tokens))

    scores = []

    for tokens, doc_length in zip(
        tokenized_documents,
        document_lengths
    ):

        term_frequencies = Counter(tokens)
        score = 0.0

        for term in query_terms:

            frequency = term_frequencies.get(term, 0)

            if frequency == 0:
                continue

            df = document_frequencies.get(term, 0)

            idf = math.log(
                1 + (
                    total_documents - df + 0.5
                ) / (df + 0.5)
            )

            numerator = frequency * (k1 + 1)

            denominator = frequency + k1 * (
                1 - b + b * doc_length / average_length
            )

            score += idf * numerator / denominator

        scores.append(score)

    return np.asarray(scores, dtype=np.float32)


# --------------------------------------------------
# SCORE NORMALIZATION
# --------------------------------------------------

def normalize_scores(scores):
    """Normalize scores to a 0-to-1 range."""

    scores = np.asarray(scores, dtype=np.float32)

    if len(scores) == 0:
        return scores

    minimum = float(np.min(scores))
    maximum = float(np.max(scores))

    if maximum - minimum < 1e-9:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


# --------------------------------------------------
# ADAPTIVE QUERY ANALYSIS
# --------------------------------------------------

def choose_retrieval_weights(query):
    """Choose retrieval weights based on query characteristics."""

    has_quotes = '"' in query or "'" in query

    has_numbers = bool(re.search(r"\d", query))

    has_acronyms = bool(
        re.search(r"\b[A-Z]{2,}\b", query)
    )

    if has_quotes or has_numbers or has_acronyms:
        return 0.65, 0.35, "keyword-focused hybrid"

    return 0.40, 0.60, "semantic-focused hybrid"


# --------------------------------------------------
# QUERY INTENT
# --------------------------------------------------

def analyse_query_intent(query):
    """Classify query intent."""

    text = (query or "").lower()

    years = [
        int(value)
        for value in re.findall(r"\b(?:19|20)\d{2}\b", text)
    ]

    temporal_terms = (
        "before", "after", "since", "during",
        "latest", "recent", "newest", "earliest",
        "oldest", "in the year", "published",
        "over time", "historically", "trend", "trends"
    )

    is_temporal = (
        bool(years)
        or any(term in text for term in temporal_terms)
        or ("between" in text and len(years) >= 2)
    )

    relationship_terms = (
        "relationship", "relation", "associated with",
        "linked to", "correlate", "correlated",
        "effect of", "impact of", "uses", "used",
        "used for", "applied to", "trained on",
        "evaluated by", "evaluate", "compared with",
        "compared to", "predicts", "depends on",
        "connect", "which models", "models are",
        "models used", "methods used", "techniques used",
        "performance of", "classify"
    )

    is_relationship = any(
        term in text for term in relationship_terms
    )

    has_quotes = '"' in query or "'" in query

    has_acronyms = bool(
        re.search(r"\b[A-Z]{2,}\b", query)
    )

    if is_temporal and is_relationship:
        query_type = "temporal_relationship"
    elif is_temporal:
        query_type = "temporal"
    elif is_relationship:
        query_type = "relationship"
    elif has_quotes or has_acronyms:
        query_type = "exact"
    else:
        query_type = "semantic"

    return {
        "query_type": query_type,
        "years": years,
        "is_temporal": is_temporal,
        "is_relationship": is_relationship
    }


# --------------------------------------------------
# TOPIC DETECTION
# --------------------------------------------------

def detect_query_topics(query):
    """Identify medical topics explicitly present in the query."""

    text = normalize_text(query)

    detected = []

    for topic, phrases in TOPIC_GROUPS.items():

        if any(contains_phrase(text, phrase) for phrase in phrases):
            detected.append(topic)

    return detected


def topic_match_score(query, chunk):
    """
    Calculate topic relevance using query terms, passage text
    and paper title.

    Returns:
        score between 0 and 1
        topic metadata
    """

    query_topics = detect_query_topics(query)

    if not query_topics:
        return 0.5, {
            "topic_filter_applied": False,
            "query_topics": [],
            "matched_topics": []
        }

    title = normalize_text(chunk.get("title", ""))
    passage = normalize_text(chunk.get("text", ""))

    combined = title + " " + passage

    matched_topics = []

    for topic in query_topics:

        phrases = TOPIC_GROUPS[topic]

        if any(
            contains_phrase(combined, phrase)
            for phrase in phrases
        ):
            matched_topics.append(topic)

    if not matched_topics:

        return 0.0, {
            "topic_filter_applied": True,
            "query_topics": query_topics,
            "matched_topics": []
        }

    # Stronger weight when the paper title matches the topic.
    title_match = any(
        contains_phrase(title, phrase)
        for topic in query_topics
        for phrase in TOPIC_GROUPS[topic]
    )

    score = 1.0 if title_match else 0.75

    return score, {
        "topic_filter_applied": True,
        "query_topics": query_topics,
        "matched_topics": matched_topics
    }



def filter_topic_candidates(query, chunks, scores):
    """
    Filter topic candidates while rejecting bibliography-only
    mentions and incidental mentions in unrelated papers.
    """
    query_topics = detect_query_topics(query)

    if not query_topics:
        return list(range(len(chunks))), {}

    eligible = []
    topic_details = {}

    reference_markers = [
        "https://doi.org/",
        "http://doi.org/",
        "doi.org/",
        "references",
        "bibliography",
        "retrieved from",
    ]

    task_terms = [
        "segmentation",
        "detection",
        "classification",
        "prediction",
        "diagnosis",
        "localization",
        "localisation",
    ]

    query_lower = normalize_text(query)
    requested_tasks = [
        term for term in task_terms if term in query_lower
    ]

    for index, chunk in enumerate(chunks):
        title = normalize_text(chunk.get("title", ""))
        passage = normalize_text(chunk.get("text", ""))

        title_matches = []
        passage_matches = []

        for topic in query_topics:
            phrases = TOPIC_GROUPS[topic]

            if any(contains_phrase(title, phrase) for phrase in phrases):
                title_matches.append(topic)

            if any(contains_phrase(passage, phrase) for phrase in phrases):
                passage_matches.append(topic)

        # Detect passages that look like reference-list entries.
        url_count = passage.count("http://") + passage.count("https://")
        doi_count = passage.count("doi.org")
        year_citation_count = sum(
            1 for year in range(2000, 2031)
            if f"({year})" in passage
        )

        looks_like_references = (
            url_count >= 2
            or doi_count >= 2
            or (
                any(marker in passage for marker in reference_markers)
                and (url_count >= 1 or year_citation_count >= 2)
            )
        )

        # A passage in an unrelated paper must contain the requested
        # task as well as the topic to qualify.
        task_match = (
            not requested_tasks
            or any(term in passage for term in requested_tasks)
        )

        title_topic_match = bool(title_matches)

        passage_topic_match = (
            bool(passage_matches)
            and task_match
            and not looks_like_references
        )

        is_relevant = title_topic_match or passage_topic_match

        topic_details[index] = {
            "topic_filter_applied": True,
            "query_topics": query_topics,
            "matched_topics": list(set(title_matches + passage_matches)),
            "title_matches": title_matches,
            "passage_matches": passage_matches,
            "looks_like_references": looks_like_references,
            "task_match": task_match,
        }

        if is_relevant:
            eligible.append(index)

    if eligible:
        return eligible, topic_details

    # Avoid returning zero results if the filter is too restrictive.
    return list(range(len(chunks))), topic_details
# --------------------------------------------------
# TEMPORAL FILTER
# --------------------------------------------------

def apply_temporal_filter(chunks, query):
    """Apply explicit publication-year constraints."""

    intent = analyse_query_intent(query)
    years = intent["years"]

    if not intent["is_temporal"]:
        return list(range(len(chunks))), "no temporal filter"

    eligible = []
    query_lower = query.lower()

    for index, chunk in enumerate(chunks):

        year = chunk.get("publication_year")

        if year is None:
            continue

        try:
            year = int(year)
        except (TypeError, ValueError):
            continue

        keep = True

        if len(years) >= 2 and "between" in query_lower:
            keep = min(years) <= year <= max(years)

        elif years:

            target = years[0]

            if "before" in query_lower or "earlier than" in query_lower:
                keep = year < target

            elif "after" in query_lower or "since" in query_lower:
                keep = year >= target

            else:
                keep = year == target

        if keep:
            eligible.append(index)

    if eligible:
        return eligible, "publication-year filter applied"

    return (
        list(range(len(chunks))),
        "no matching publication-year metadata; filter not applied"
    )


# --------------------------------------------------
# ENTITY MATCHING
# --------------------------------------------------

def find_query_entities(query):
    """Find query terms represented in the extracted entity database."""

    tokens = [
        token for token in tokenize(query)
        if len(token) >= 3
    ]

    if not tokens:
        return []

    matches = []

    try:

        with sqlite3.connect(DATABASE_PATH) as connection:

            table_exists = connection.execute("""
                SELECT 1 FROM sqlite_master
                WHERE type = 'table'
                AND name = 'extracted_entities'
            """).fetchone()

            if not table_exists:
                return []

            for token in tokens:

                rows = connection.execute("""
                    SELECT DISTINCT entity_text
                    FROM extracted_entities
                    WHERE LOWER(entity_text) LIKE ?
                    LIMIT 10
                """, (f"%{token}%",)).fetchall()

                matches.extend(
                    row[0] for row in rows if row[0]
                )

    except sqlite3.Error:
        return []

    unique = {}

    for value in matches:
        unique.setdefault(value.lower(), value)

    return list(unique.values())


def calculate_entity_relevance(query, chunks):
    """Create an entity-aware relevance signal."""

    entities = find_query_entities(query)

    scores = np.zeros(len(chunks), dtype=np.float32)

    if not entities:
        return scores, []

    entity_terms = [value.lower() for value in entities]

    for index, chunk in enumerate(chunks):

        text = (
            chunk.get("text", "")
            + " "
            + chunk.get("title", "")
        ).lower()

        matched = sum(
            1 for entity in entity_terms
            if entity in text
        )

        if matched:
            scores[index] = min(
                1.0,
                matched / max(1, min(3, len(entity_terms)))
            )

    return scores, entities


# --------------------------------------------------
# HYBRID RETRIEVAL
# --------------------------------------------------

def hybrid_search(query, top_k=5, force_rebuild=False):
    """
    Adaptive retrieval combining:

    - BM25 keyword retrieval
    - MiniLM semantic retrieval
    - Entity-aware relevance
    - Topic-aware filtering
    - Publication-year filtering

    Returns at most one result per research paper.
    """

    if not query or not query.strip():
        raise ValueError("Please enter a search question.")

    chunks, document_embeddings = build_search_index(
        force_rebuild=force_rebuild
    )

    model = get_model()

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    semantic_scores = np.dot(
        document_embeddings,
        query_embedding[0]
    )

    bm25_scores = calculate_bm25_scores(query, chunks)

    semantic_normalized = normalize_scores(semantic_scores)
    bm25_normalized = normalize_scores(bm25_scores)

    intent = analyse_query_intent(query)

    bm25_weight, semantic_weight, retrieval_mode = (
        choose_retrieval_weights(query)
    )

    if intent["query_type"] in (
        "temporal",
        "temporal_relationship"
    ):

        bm25_weight, semantic_weight = 0.55, 0.45
        retrieval_mode = "temporal-aware hybrid"

    elif intent["query_type"] == "relationship":

        bm25_weight, semantic_weight = 0.35, 0.50
        retrieval_mode = "relationship-aware hybrid"

    entity_scores, matched_entities = calculate_entity_relevance(
        query,
        chunks
    )

    combined_scores = (
        bm25_weight * bm25_normalized
        + semantic_weight * semantic_normalized
        + 0.15 * entity_scores
    )

    # Apply topic-aware filtering.
    eligible_indices, topic_details = filter_topic_candidates(
        query,
        chunks,
        combined_scores
    )

    # Apply publication-year filtering.
    temporal_indices, temporal_status = apply_temporal_filter(
        chunks,
        query
    )

    temporal_set = set(temporal_indices)

    filtered_indices = [
        index for index in eligible_indices
        if index in temporal_set
    ]

    # If both filters remove everything, fall back safely.
    if not filtered_indices:
        filtered_indices = eligible_indices

    # Re-rank with topic relevance.
    final_scores = combined_scores.copy()

    for index in filtered_indices:

        details = topic_details.get(index)

        if details and details.get("topic_filter_applied"):

            topic_score, _ = topic_match_score(
                query,
                chunks[index]
            )

            final_scores[index] *= (
                0.70 + 0.30 * topic_score
            )

    ranked_indices = sorted(
        filtered_indices,
        key=lambda index: final_scores[index],
        reverse=True
    )

    results = []
    seen_paper_ids = set()

    for index in ranked_indices:

        chunk = chunks[index]

        paper_id = chunk.get("paper_id")

        if paper_id in seen_paper_ids:
            continue

        seen_paper_ids.add(paper_id)

        result = chunk.copy()

        result["score"] = float(final_scores[index])
        result["semantic_score"] = float(semantic_scores[index])
        result["bm25_score"] = float(bm25_scores[index])
        result["entity_score"] = float(entity_scores[index])

        result["retrieval_mode"] = retrieval_mode
        result["query_type"] = intent["query_type"]
        result["temporal_status"] = temporal_status

        result["matched_entities"] = matched_entities

        result["topic_filter_applied"] = bool(
            detect_query_topics(query)
        )

        result["query_topics"] = detect_query_topics(query)

        result["matched_topics"] = topic_details.get(
            index, {}
        ).get("matched_topics", [])

        results.append(result)

        if len(results) >= top_k:
            break

    return results


# --------------------------------------------------
# CLEAR CACHE
# --------------------------------------------------

def clear_search_cache():
    """Clear in-memory and persistent search caches."""

    global _cached_chunks
    global _cached_embeddings
    global _cached_fingerprint

    _cached_chunks = None
    _cached_embeddings = None
    _cached_fingerprint = None

    for cache_file in [
        CHUNKS_CACHE,
        EMBEDDINGS_CACHE,
        METADATA_CACHE
    ]:

        if cache_file.exists():
            cache_file.unlink()

    print("Semantic search cache cleared.")


# --------------------------------------------------
# RETRIEVAL DIAGNOSTICS
# --------------------------------------------------

def print_search_diagnostics(query, top_k=10):
    """Print retrieval results for manual relevance inspection."""

    results = hybrid_search(query, top_k=top_k)

    print("\nSEARCH QUERY:")
    print(query)

    print("\nDETECTED TOPICS:")
    print(detect_query_topics(query))

    print("\nRETRIEVED RESULTS:")
    print("-" * 70)

    for index, result in enumerate(results, start=1):

        print(f"\nRank: {index}")
        print("Paper ID:", result.get("paper_id"))
        print("Title:", result.get("title"))
        print("Page:", result.get("page_number"))
        print("Score:", round(result.get("score", 0), 4))
        print("Matched topics:", result.get("matched_topics"))
        print("Passage:", result.get("text", "")[:700])

    return results


# --------------------------------------------------
# BASIC TEST
# --------------------------------------------------

if __name__ == "__main__":

    test_query = (
        "Which models are used for brain tumor segmentation?"
    )

    print_search_diagnostics(test_query, top_k=10)
