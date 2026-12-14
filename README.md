# MediLit Intelligence
### Intelligent Multi-Document Investigation System for Healthcare Research

MediLit Intelligence is a Python NLP application for investigating information across multiple healthcare and scientific research papers. It processes uploaded documents, retrieves relevant passages using lexical and semantic search, generates evidence-grounded answers, and provides source details such as paper titles and page numbers.

The project focuses on traceable research answers and making missing or insufficient evidence visible.

> **Research prototype:** Automated checks do not guarantee factual correctness. Review answers against the cited papers. This application is for literature investigation, not clinical diagnosis or treatment.

## Key Features

- Upload and process PDF, DOCX and TXT research documents.
- Extract document text and metadata such as title, authors and publication year.
- Split extracted text into searchable passages (chunks).
- BM25 lexical retrieval.
- Semantic retrieval using `all-MiniLM-L6-v2`.
- Hybrid retrieval combining lexical and semantic results.
- Multi-step query decomposition for complex research questions.
- Evidence-grounded answer generation using Qwen through Ollama.
- Source and page references for retrieved evidence.
- Claim/evidence checks to flag statements that may need review.
- Retrieval comparison and resource experiment scripts.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Interface | Streamlit |
| Document formats | PDF, DOCX, TXT |
| Database | SQLite |
| Lexical retrieval | BM25 |
| Embeddings | Sentence Transformers, `all-MiniLM-L6-v2` |
| Answer generation | Qwen 2.5 through Ollama |
| Transformer experiment | DistilBERT token-classification / NER |
| Evaluation | Python scripts and JSON results |

## Architecture

```text
Research papers (PDF / DOCX / TXT)
                |
                v
       Document processing
                |
                v
    Text and metadata extraction
                |
                v
         Passage chunking
                |
        +-------+--------+
        |                |
        v                v
   SQLite store      Search index
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
           BM25       Semantic     Hybrid
             |           |           |
             +-----------+-----------+
                         |
                         v
             Query decomposition
                         |
                         v
              Relevant evidence
             with source and page
                         |
                         v
              Qwen answer generation
                         |
                         v
              Evidence / claim checks
                         |
                         v
             Answer and evidence review
```

## Project Structure

```text
GJMediLit_Intelligence/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── scripts/
│   ├── ingest_papers.py
│   ├── resource_experiments.py
│   ├── train_transformers.py
│   └── fix_evaluation_metrics.py
├── src/
│   ├── database_manager.py
│   ├── document_processor.py
│   ├── document_intelligence.py
│   ├── entity_database.py
│   ├── evidence_auditor.py
│   └── paper_search.py
├── tests/
├── data/
├── database/
├── models/
├── docs/
└── Report/
```

*This is a representative structure. Confirm filenames against the actual project before publishing.*

## Installation (Windows)

### 1. Clone the repository

```powershell
git clone https://github.com/GothamJishitha/MediLit-Intelligence.git
cd MediLit-Intelligence
```

### 2. Create and activate a virtual environment

The development environment used Python 3.14. If a dependency is incompatible, use a supported Python version and adjust the command.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Set up Ollama

Install [Ollama](https://ollama.com/) and download the Qwen model configured in the project. For example, if the configured model is Qwen 2.5 1.5B:

```powershell
ollama pull qwen2.5:1.5b
```

Ensure Ollama is running before using answer generation.

### 5. Start the application

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## How to Use

1. Open **Documents** and upload supported research papers.
2. Process the documents and confirm they appear in the document library.
3. Open **Research Investigation**.
4. Enter a question about the research literature.
5. Select BM25, Semantic or Hybrid retrieval and the evidence depth where available.
6. Review the answer, retrieved passages, paper names and page references.
7. Inspect evidence-checking results and manually review unsupported or uncertain claims.

Example question:

> Which datasets are explicitly named in the research papers for brain tumour segmentation? Provide the source and page for each dataset. If the information is unavailable, say so.

## Evaluation and Experiments

The project includes scripts and recorded results for comparing retrieval methods. Metrics used in the experiments include:

- Source hit rate
- Source-page hit rate
- Mean Reciprocal Rank (MRR)
- Average retrieval latency

The resource experiment script compares BM25, semantic and hybrid retrieval at different `top-k` depths. Results can vary with hardware and runtime conditions.

Example commands (run from the project root and confirm the script paths in your checkout):

```powershell
python scripts/resource_experiments.py
python scripts/train_transformers.py --task ner --epochs 1 --max_examples 500
```

The NER experiment used weakly/automatically derived labels for a one-epoch training run. Its loss values are not independently validated entity-level precision, recall or F1.

**Evaluation status:** Do not claim that all examination requirements are complete based only on these experiments. Confirm the final 50-query test set and independently verified ground truth, transformer-task comparisons, independent verifier evaluation, and all required resource-optimisation experiments.

## Data and Model Files

The repository should contain source code and documentation. Raw research papers, local databases, caches, virtual environments and large model weights may be excluded from Git.

- Include PDFs only when redistribution is permitted by their licences.
- Never commit passwords, API keys or personal credentials.
- Exclude `.venv/`, generated caches and private database files.
- Document how excluded data and model assets can be obtained, including source links and licence terms.
- Check file sizes before committing model weights.

See `docs/DATASET_DATASHEET.md` for corpus provenance, formats, metadata, preprocessing, licensing and limitations. Complete all fields marked for verification before submission.

## Documentation

- `docs/TECHNICAL_REPORT.md` — architecture, methods, experiments, results and limitations.
- `docs/DATASET_DATASHEET.md` — dataset sources, metadata, preprocessing and usage restrictions.
- `docs/AI_USAGE.md` — AI-assisted work and verification disclosure.

Ensure these documents match the final code and experiments included in the repository.

## Limitations and Responsible Use

- Retrieval quality depends on extraction, chunking, metadata and retrieval configuration.
- PDF tables, figures, scanned pages and mathematical notation may not extract completely.
- A paper mentioning a dataset does not prove that it used the dataset in its own experiments.
- Lexical/numeric checks can miss semantic errors or produce false positives.
- Generated answers must be checked against cited passages and original papers.
- This is an academic research prototype, not a medical device or clinical decision-support system.

## Author

**Gotham Jishitha**  
GitHub: [@GothamJishitha](https://github.com/GothamJishitha)

## Repository

[github.com/GothamJishitha/MediLit-Intelligence](https://github.com/GothamJishitha/MediLit-Intelligence)

## Acknowledgement

Developed as part of a Master's-level NLP examination project. Cite external libraries, pretrained models and research papers, and disclose AI-assisted work according to the university's requirements.
