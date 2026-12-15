
import streamlit as st
import sys
import time
import json
import sqlite3
from pathlib import Path

# Resolve all project paths from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

# Make project modules importable when Streamlit runs src/app.py.
for import_path in (PROJECT_ROOT, SRC_DIR, SCRIPTS_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = PROJECT_ROOT
RAW_DIR = BASE_DIR / "data" / "raw"
CACHE_DIR = BASE_DIR / "data" / "cache"
RESULTS_DIR = BASE_DIR / "data" / "evaluation" / "results"
DATABASE_PATH = BASE_DIR / "database" / "medilit.db"

RAW_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PROJECT IMPORTS
# ============================================================

from database_manager import register_research_paper

from answer_generator import (
    call_ollama,
    QUICK_MODEL,
    decompose_question,
)

from evidence_auditor import audit_evidence

from paper_search import (
    semantic_search,
    hybrid_search,
    calculate_bm25_scores,
    build_search_index,
    clear_search_cache,
)


# ============================================================
# 3. STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MediLit Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 4. PROFESSIONAL LIGHT THEME
# ============================================================

st.markdown(
    """
    <style>

    /* Main application */

    .stApp {
        background-color: #F7F9FC;
        color: #172B4D;
    }

    .main .block-container {
        padding-top: 1.8rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    /* Sidebar */

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E5EAF2;
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 2rem;
    }

    /* Headings */

    h1, h2, h3 {
        color: #172B4D !important;
        font-weight: 700 !important;
    }

    p, label {
        color: #42526E;
    }

    /* Metric cards */

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E3EAF3;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 2px 8px rgba(30, 55, 90, 0.04);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748B;
    }

    div[data-testid="stMetricValue"] {
        color: #2457A7;
        font-weight: 700;
    }

    /* Buttons */

    .stButton > button {
        background-color: #2457A7;
        color: white;
        border: none;
        border-radius: 8px;
        min-height: 42px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #174581;
        color: white;
        border: none;
    }

    /* Input fields */

    div[data-baseweb="select"] > div,
    .stTextArea textarea,
    .stTextInput input {
        border-radius: 8px;
        border-color: #DCE4EF;
        background-color: #FFFFFF;
    }

    /* Upload area */

    section[data-testid="stFileUploader"] {
        background-color: #FFFFFF;
        border: 1px dashed #A9BDD8;
        border-radius: 12px;
        padding: 15px;
    }

    /* Expanders */

    details {
        background-color: #FFFFFF;
        border: 1px solid #E3EAF3;
        border-radius: 10px;
        margin-bottom: 10px;
    }

    /* Dividers */

    hr {
        border-color: #E5EAF2;
    }

    /* Custom classes */

    .brand-subtitle {
        color: #64748B;
        font-size: 14px;
        margin-top: -10px;
    }

    .section-caption {
        color: #64748B;
        font-size: 13px;
    }

    .answer-panel {
        background: #FFFFFF;
        border: 1px solid #DCE7F5;
        border-left: 5px solid #3269B1;
        border-radius: 12px;
        padding: 22px;
        margin: 12px 0 20px 0;
        color: #243B5A;
    }

    .source-label {
        color: #2457A7;
        font-weight: 700;
        font-size: 12px;
    }

    .footer-text {
        color: #8794A8;
        font-size: 12px;
        text-align: center;
        padding-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 5. DATABASE UTILITIES
# ============================================================

def get_database_documents():

    if not DATABASE_PATH.exists():
        return []

    try:
        with sqlite3.connect(DATABASE_PATH) as connection:

            rows = connection.execute(
                """
                SELECT
                    paper_id,
                    title,
                    authors,
                    publication_year,
                    file_path,
                    file_type
                FROM research_papers
                ORDER BY paper_id DESC
                """
            ).fetchall()

        return rows

    except Exception as error:
        st.error(f"Database error: {error}")
        return []


def get_chunk_count():

    cache_file = CACHE_DIR / "document_chunks.json"

    if not cache_file.exists():
        return 0

    try:
        with open(cache_file, "r", encoding="utf-8") as file:
            chunks = json.load(file)

        return len(chunks)

    except Exception:
        return 0


def get_evaluation_results():

    result_file = RESULTS_DIR / "retrieval_comparison.json"

    if not result_file.exists():
        return None

    try:
        with open(result_file, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception:
        return None


# ============================================================
# 6. RETRIEVAL METHODS
# ============================================================

def bm25_search(query, top_k):

    chunks, _ = build_search_index()

    scores = calculate_bm25_scores(query, chunks)

    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in indices:

        result = chunks[int(index)].copy()

        result["score"] = float(scores[index])

        results.append(result)

    return results


def run_retrieval(query, method, top_k):

    if method == "BM25":
        return bm25_search(query, top_k)

    elif method == "Semantic":
        return semantic_search(query, top_k)

    elif method == "Hybrid":
        return hybrid_search(query, top_k)

    raise ValueError("Unknown retrieval method.")


# ============================================================
# 7. QWEN ANSWER GENERATION
# ============================================================

def generate_selected_answer(question, results):

    if not results:
        return (
            "I could not find relevant evidence in the "
            "indexed research documents."
        )

    context_parts = []

    for index, result in enumerate(results, start=1):

        context_parts.append(
            f"""
[S{index}]
Document: {result.get('title', 'Unknown')}
Page: {result.get('page_number', 'Unavailable')}
Evidence:
{result.get('text', '')}
"""
        )

    context = "\n".join(context_parts)

    prompt = f"""
You are MediLit Intelligence, an academic research assistant.

Answer the user's question using ONLY the evidence provided.

STRICT RULES:

1. Never invent facts or numerical results.
2. Cite supporting passages using [S1], [S2], etc.
3. If evidence is insufficient, clearly state this.
4. Distinguish reported findings from your own inference.
5. Keep the answer clear and concise.
6. Do not claim that a paper supports something unless its
   retrieved passage supports that statement.
7. Do not mix findings from different papers without
   clearly identifying their sources.

RETRIEVED EVIDENCE:

{context}

USER QUESTION:

{question}

EVIDENCE-BASED ANSWER:
"""

    answer = call_ollama(
        prompt,
        temperature=0.1,
        max_tokens=220,
        model_name=QUICK_MODEL,
    )

    return answer


# ============================================================
# 8. APPLICATION HEADER
# ============================================================

header_left, header_right = st.columns([4, 1])

with header_left:

    st.markdown(
        """
        # 🔬 MediLit Intelligence

        <div class="brand-subtitle">
        Intelligent Multi-Document Investigation System
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_right:

    st.markdown(
        "<div style='text-align:right;padding-top:12px;'>"
        "<span style='background:#E6F4EA;color:#18864B;"
        "padding:7px 12px;border-radius:20px;font-size:12px;"
        "font-weight:600;'>● Research workspace</span></div>",
        unsafe_allow_html=True,
    )

st.divider()


# ============================================================
# 9. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding:5px 0 20px 0;">
            <div style="font-size:30px;">🔬</div>
            <div style="font-size:21px;font-weight:800;color:#172B4D;">
                MediLit
            </div>
            <div style="font-size:12px;color:#7B8798;">
                Research Intelligence
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "Documents",
            "Research Investigation",
            "Evaluation",
        ],
        label_visibility="visible",
    )

    st.divider()

    st.markdown("**SYSTEM INFORMATION**")

    st.caption("Embedding model")
    st.code("all-MiniLM-L6-v2", language=None)

    st.caption("Answer generation")
    st.code(QUICK_MODEL, language=None)

    st.caption("Retrieval methods")
    st.write("BM25 · Semantic · Hybrid")

    st.divider()

    st.caption("MediLit Intelligence")
    st.caption("NLP Master's Project")


# ============================================================
# 10. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.subheader("Research Dashboard")

    st.markdown(
        '<div class="section-caption">'
        'Overview of your research collection and investigation system.'
        '</div>',
        unsafe_allow_html=True,
    )

    documents = get_database_documents()

    document_count = len(documents)
    chunk_count = get_chunk_count()

    raw_file_count = len(
        list(RAW_DIR.glob("*"))
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Registered Documents",
        document_count,
        help="Number of documents registered in SQLite.",
    )

    col2.metric(
        "Indexed Passages",
        f"{chunk_count:,}",
        help="Number of passages in the saved search index.",
    )

    col3.metric(
        "Source Files",
        raw_file_count,
        help="Number of files currently in data/raw.",
    )

    col4.metric(
        "Retrieval Methods",
        "3",
        help="BM25, Semantic and Hybrid.",
    )

    st.divider()

    st.subheader("Research Workspace")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 📚 Document Library")

            st.write(
                "Upload and manage your research documents."
            )

            if st.button(
                "Open Document Library",
                use_container_width=True,
            ):
                st.session_state["navigation_page"] = "Documents"
                st.rerun()

    with col2:

        with st.container(border=True):

            st.markdown("### 🔎 Research Investigation")

            st.write(
                "Ask questions and inspect supporting evidence."
            )

            if st.button(
                "Start Investigation",
                use_container_width=True,
            ):
                st.session_state["navigation_page"] = (
                    "Research Investigation"
                )
                st.rerun()

    st.divider()

    st.subheader("Recent Research Documents")

    if documents:

        display_rows = []

        for row in documents[:8]:

            paper_id, title, authors, year, path, file_type = row

            display_rows.append(
                {
                    "Document": title or Path(path).name,
                    "Authors": authors or "Not specified",
                    "Year": year or "Not specified",
                    "Format": file_type or Path(path).suffix,
                }
            )

        st.dataframe(
            display_rows,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No documents are registered yet. "
            "Visit the Documents section to upload research papers."
        )


# ============================================================
# 11. DOCUMENT MANAGEMENT PAGE
# ============================================================

elif page == "Documents":

    st.subheader("Document Management")

    st.markdown(
        '<div class="section-caption">'
        'Upload, process and review your research collection.'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Upload Research Documents")

    uploaded_files = st.file_uploader(
        "Select PDF, DOCX or TXT documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        help="You can upload multiple research documents.",
    )

    if uploaded_files:

        st.write(
            f"Selected files: **{len(uploaded_files)}**"
        )

        for uploaded_file in uploaded_files:

            st.caption(
                f"📄 {uploaded_file.name} — "
                f"{uploaded_file.size / 1024:.1f} KB"
            )

        if st.button(
            "Process Documents",
            type="primary",
            use_container_width=True,
        ):

            successful = 0
            failed = 0

            progress = st.progress(0)

            status = st.empty()

            for index, uploaded_file in enumerate(uploaded_files):

                destination = RAW_DIR / Path(uploaded_file.name).name

                try:

                    status.write(
                        f"Processing {uploaded_file.name}..."
                    )

                    with open(destination, "wb") as file:
                        file.write(uploaded_file.getbuffer())

                    register_research_paper(str(destination))

                    successful += 1

                except Exception as error:

                    failed += 1

                    st.error(
                        f"Failed to process {uploaded_file.name}: {error}"
                    )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            if successful:

                clear_search_cache()

                st.success(
                    f"Successfully processed {successful} document(s)."
                )

                st.info(
                    "The search index will be rebuilt automatically "
                    "when you run the next investigation."
                )

            if failed:

                st.warning(
                    f"{failed} document(s) could not be processed."
                )

            status.empty()

            st.rerun()

    st.divider()

    st.subheader("Registered Document Library")

    documents = get_database_documents()

    if documents:

        st.caption(
            f"{len(documents)} document(s) registered in the database."
        )

        table_data = []

        for row in documents:

            paper_id, title, authors, year, path, file_type = row

            table_data.append(
                {
                    "ID": paper_id,
                    "Title": title or Path(path).name,
                    "Authors": authors or "Unknown",
                    "Year": year or "Unknown",
                    "Format": file_type or "Unknown",
                    "Filename": Path(path).name if path else "Unknown",
                }
            )

        st.dataframe(
            table_data,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info("Your document library is currently empty.")


# ============================================================
# 12. RESEARCH INVESTIGATION PAGE
# ============================================================

elif page == "Research Investigation":

    st.subheader("Research Investigation")

    st.markdown(
        '<div class="section-caption">'
        'Search across multiple papers and generate evidence-based answers.'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):

        st.markdown("### Investigation Settings")

        col1, col2 = st.columns(2)

        with col1:

            retrieval_method = st.selectbox(
                "Retrieval Strategy",
                ["Hybrid", "BM25", "Semantic"],
                help=(
                    "Hybrid combines keyword and semantic retrieval. "
                    "BM25 prioritises lexical matches. Semantic uses "
                    "MiniLM embeddings."
                ),
            )

        with col2:

            top_k = st.slider(
                "Number of Evidence Passages",
                min_value=3,
                max_value=8,
                value=5,
            )

        question = st.text_area(
            "Your Research Question",
            placeholder=(
                "Example: Which model achieved the highest "
                "accuracy in the chest X-ray study?"
            ),
            height=120,
        )

        investigate = st.button(
            "🔎 Investigate Documents",
            type="primary",
            use_container_width=True,
            disabled=not question.strip(),
        )

    if investigate:

        try:

            total_start = time.perf_counter()

            with st.spinner(
                f"Searching research documents using {retrieval_method}..."
            ):

                retrieval_start = time.perf_counter()

                subquestions = decompose_question(question)
                if len(subquestions) > 1:
                    merged = []
                    seen = set()
                    for subquestion in subquestions:
                        for item in run_retrieval(
                            subquestion, retrieval_method, max(2, top_k // 2)
                        ):
                            key = (
                                item.get("paper_id"),
                                item.get("page_number"),
                                item.get("text", "")[:180],
                            )
                            if key not in seen:
                                seen.add(key)
                                item = dict(item)
                                item["retrieved_for"] = subquestion
                                merged.append(item)
                    results = merged[:top_k * 2]
                else:
                    results = run_retrieval(
                        question,
                        retrieval_method,
                        top_k,
                    )

                retrieval_time = (
                    time.perf_counter() - retrieval_start
                )

            with st.spinner(
                "Generating an evidence-based answer with Qwen..."
            ):

                answer = generate_selected_answer(
                    question,
                    results,
                )

            total_time = time.perf_counter() - total_start

            st.session_state["last_investigation"] = {
                "question": question,
                "method": retrieval_method,
                "results": results,
                "subquestions": subquestions,
                "answer": answer,
                "retrieval_time": retrieval_time,
                "total_time": total_time,
            }

        except Exception as error:

            st.error(f"Investigation failed: {error}")
            st.exception(error)

    # Display the last completed investigation after reruns.

    investigation = st.session_state.get(
        "last_investigation"
    )

    if investigation:

        st.divider()

        st.markdown("### Generated Research Answer")

        st.markdown(
            f"""
            <div class="answer-panel">
                <div class="source-label">EVIDENCE-BASED RESPONSE</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(investigation["answer"])

        if len(investigation.get("subquestions", [])) > 1:
            with st.expander("Multi-step retrieval plan", expanded=True):
                for number, subquestion in enumerate(investigation["subquestions"], 1):
                    st.write(f"{number}. {subquestion}")

        # Independent non-LLM evidence audit of generated claims.
        audit = audit_evidence(
            investigation["answer"],
            investigation["results"],
        )
        with st.expander("Independent claim verification", expanded=True):
            verification = audit["verification"]
            st.metric(
                "Claims passing lexical/numeric checks",
                f"{verification['supported_count']} / {len(verification['claims'])}",
            )
            st.write("Overall:", verification["overall"])
            st.caption(verification["note"])
            for claim in verification["claims"]:
                st.write(f"**{claim['status']}** — {claim['claim']}")
                if claim["best_evidence"]:
                    st.caption(
                        f"Best match: {claim['best_evidence']['source']} | "
                        f"{claim['best_evidence']['title']} | "
                        f"page {claim['best_evidence']['page']} | "
                        f"overlap {claim['best_evidence']['token_overlap']}"
                    )

        with st.expander("Contradiction and scope analysis"):
            candidates = audit["contradictions"]
            if not candidates:
                st.info("No candidate metric conflicts detected in the retrieved passages.")
            for item in candidates:
                st.write(f"**{item['classification']}**")
                st.write(
                    f"{item['metric']}: {item['values_a']} vs {item['values_b']}"
                )
                st.caption(
                    f"{item['source_a']} (p.{item['page_a']}) vs "
                    f"{item['source_b']} (p.{item['page_b']})"
                )

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Retrieval Strategy",
            investigation["method"],
        )

        metric2.metric(
            "Retrieved Passages",
            len(investigation["results"]),
        )

        metric3.metric(
            "Total Response Time",
            f"{investigation['total_time']:.2f} sec",
        )

        st.caption(
            f"Retrieval time: "
            f"{investigation['retrieval_time']:.3f} seconds"
        )

        st.divider()

        st.markdown("### Supporting Evidence")

        st.caption(
            "Inspect the passages returned by the selected retrieval method."
        )

        for index, result in enumerate(
            investigation["results"],
            start=1,
        ):

            title = result.get(
                "title",
                "Unknown document",
            )

            page_number = result.get(
                "page_number",
                "Unavailable",
            )

            score = result.get("score", 0.0)

            with st.expander(
                f"[S{index}] {title} | Page {page_number}",
                expanded=(index == 1),
            ):

                st.markdown("**Retrieved passage**")

                st.write(result.get("text", ""))

                st.markdown(
                    f"**Retrieval score:** `{score:.4f}`"
                )

                if "semantic_score" in result:

                    st.caption(
                        f"Semantic score: "
                        f"{result['semantic_score']:.4f}"
                    )

                if "bm25_score" in result:

                    st.caption(
                        f"BM25 score: "
                        f"{result['bm25_score']:.4f}"
                    )

                if "retrieval_mode" in result:

                    st.caption(
                        f"Adaptive mode: "
                        f"{result['retrieval_mode']}"
                    )

        st.warning(
            "Retrieved passages are candidate evidence. "
            "Inspect the original source before treating a generated "
            "claim as verified."
        )


# ============================================================
# 13. EVALUATION DASHBOARD
# ============================================================

elif page == "Evaluation":

    st.subheader("Retrieval Evaluation")

    st.markdown(
        '<div class="section-caption">'
        'Measured comparison of BM25, semantic and hybrid retrieval '
        'using your evaluation benchmark.'
        '</div>',
        unsafe_allow_html=True,
    )

    evaluation = get_evaluation_results()

    if evaluation:

        summary = evaluation.get("summary", {})

        st.markdown("### Evaluation Overview")

        st.metric(
            "Evaluation Questions",
            evaluation.get("number_of_questions", "Unknown"),
        )

        st.divider()

        st.markdown("### Retrieval Strategy Performance")

        strategy_order = [
            "BM25",
            "Semantic",
            "Hybrid",
        ]

        columns = st.columns(3)

        for column, strategy in zip(columns, strategy_order):

            metrics = summary.get(strategy, {})

            with column:

                with st.container(border=True):

                    st.markdown(f"#### {strategy}")

                    st.metric(
                        "Source retrieval",
                        f"{metrics.get('source_retrieval_rate_percent', 0):.2f}%",
                    )

                    st.metric(
                        "Correct source + page",
                        f"{metrics.get('correct_source_and_page_percent', 0):.2f}%",
                    )

                    st.metric(
                        "MRR",
                        f"{metrics.get('mean_reciprocal_rank', 0):.4f}",
                    )

                    st.metric(
                        "Average retrieval time",
                        f"{metrics.get('average_retrieval_time_seconds', 0):.4f} s",
                    )

        st.divider()

        st.markdown("### Correct Source and Page Comparison")

        chart_data = {
            strategy: summary[strategy].get(
                "correct_source_and_page_percent", 0
            )
            for strategy in strategy_order
            if strategy in summary
        }

        if chart_data:

            st.bar_chart(
                chart_data,
                y_label="Correct source and page (%)",
                color="#3269B1",
            )

        st.caption(
            "These figures measure retrieval performance, not "
            "the factual correctness of generated answers."
        )

        st.divider()

        st.markdown("### Evaluation Details")

        st.json({
            "evaluation_type": evaluation.get("evaluation_type"),
            "questions": evaluation.get("number_of_questions"),
            "top_k": evaluation.get("top_k"),
        })

    else:

        st.info(
            "No retrieval comparison results found. "
            "Run src/compare_retrieval.py to generate the evaluation file."
        )

        st.code(
            ".\\.venv\\Scripts\\python.exe src/compare_retrieval.py",
            language="powershell",
        )


# ============================================================
# 14. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer-text">
        MediLit Intelligence · NLP Master's Project
        <br>
        BM25 · MiniLM Semantic Retrieval · Adaptive Hybrid Retrieval
        <br>
        Evidence-based Multi-Document Research Investigation
    </div>
    """,
    unsafe_allow_html=True,
)
