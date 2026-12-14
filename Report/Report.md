# MediLit Intelligence — Technical Report

## 1. Project overview

MediLit Intelligence is a Python-based multi-document research investigation application for healthcare and scientific literature. It allows users to upload research documents, search across their contents, inspect retrieved passages and generate answers grounded in the available evidence.

The system combines lexical retrieval, semantic retrieval and hybrid retrieval with a locally hosted language model.

## 2. Objectives

The project aims to:
- Process multiple research-document formats.
- Retrieve relevant evidence using different search strategies.
- Support complex questions through query decomposition.
- Display source and page information for retrieved passages.
- Identify potential contradictions and unsupported claims.
- Compare retrieval performance experimentally.

## 3. System architecture

The application is implemented in Python with a Streamlit interface.

| Component | Implementation |
|---|---|
| User interface | Streamlit |
| Document formats | PDF, DOCX and TXT upload support |
| Document metadata | SQLite |
| Lexical retrieval | BM25 |
| Semantic retrieval | Sentence Transformers, `all-MiniLM-L6-v2` |
| Hybrid retrieval | Combination of lexical and semantic scores |
| Answer generation | Qwen 2.5 1.5B through Ollama |
| Transformer NER | DistilBERT token-classification model |
| Tests | Python `unittest` |

The main application is launched with:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 4. Document processing

The application accepts PDF, DOCX and TXT files through its document-upload interface. Extracted content is used for indexing and retrieval. Document metadata is stored in SQLite, and retrieved passages are presented with document titles and page information when available.

The project includes document-processing and indexing components. The completeness of automatic document classification, near-duplicate detection, relationship extraction and incremental indexing should be verified against the final source code before claiming full compliance with every document-processing requirement.

## 5. Retrieval methods

Three retrieval strategies are available:

- **BM25:** lexical retrieval based on query-term relevance.
- **Semantic retrieval:** embedding-based similarity using `all-MiniLM-L6-v2`.
- **Hybrid retrieval:** combines lexical and semantic relevance signals.

### BM25 mathematical basis

A standard BM25 scoring function is:

\[
\operatorname{BM25}(D,Q)=
\sum_{t\in Q}
IDF(t)\cdot
\frac{f(t,D)(k_1+1)}
{f(t,D)+k_1(1-b+b\frac{|D|}{avgdl})}
\]

where \(f(t,D)\) is the frequency of term \(t\) in document \(D\), \(|D|\) is document length, \(avgdl\) is average document length, and \(k_1\) and \(b\) are tuning parameters.

BM25 is included as a project retrieval method. The implementation should be checked to ensure the report's mathematical explanation matches the exact code used.

## 6. Multi-step investigation and evidence

The application supports complex-question decomposition into smaller sub-questions, retrieval of supporting passages and presentation of evidence. Retrieved evidence is displayed with source titles, page numbers and retrieval scores.

A tested example asked which models are used for brain-tumour segmentation and which datasets are used to evaluate them. The system decomposed the question into model-related and dataset-related sub-questions.

A subsequent dataset-specific test showed a limitation: the retrieved passage explicitly named an RSNA-MICCAI brain tumour radiogenomic classification competition dataset on Kaggle, while the generated response focused on related BraTS references and did not clearly preserve the distinction. This demonstrates why users must inspect the cited source passages and why answer generation requires further evaluation.

## 7. Transformer training

A DistilBERT token-classification model was trained for the NER task.

| Item | Recorded result |
|---|---:|
| Base model | `distilbert-base-uncased` |
| Training examples | 400 |
| Evaluation examples | 100 |
| Epochs | 1 |
| Training loss | 0.512 |
| Evaluation loss | 0.2762 |
| Training runtime | 119.2 seconds |

The labels were weak/lexicon-derived. Therefore, the evaluation loss must not be interpreted as independently verified entity-level precision, recall or F1. The project has demonstrated one trained transformer task; it should not claim that three transformer tasks have all been trained.

## 8. Testing

The following three automated tests passed:

| Test | Result |
|---|---|
| Contradiction detector flags numeric candidate | Passed |
| Models and datasets query decomposition | Passed |
| Verifier flags unsupported number | Passed |

Command:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_sprint_features.py" -v
```

These tests verify selected behaviours and do not establish complete correctness across all application functions.

## 9. Retrieval evaluation and resource experiment

The resource experiment compared BM25, semantic and hybrid retrieval at different top-k values. The recorded results below are from one run; latency can vary between runs and hardware conditions.

| Method | Top-k | Source hit rate | Source-page hit rate | MRR | Avg. latency (s) |
|---|---:|---:|---:|---:|---:|
| BM25 | 3 | 0.90 | 0.66 | 0.8567 | 0.0858 |
| Semantic | 3 | 0.90 | 0.36 | 0.8467 | 0.1613 |
| Hybrid | 3 | 0.96 | 0.52 | 0.9100 | 0.4367 |
| BM25 | 5 | 0.92 | 0.72 | 0.8607 | 0.0901 |
| Semantic | 5 | 0.94 | 0.56 | 0.8557 | 0.0325 |
| Hybrid | 5 | 0.98 | 0.52 | 0.9140 | 0.3677 |
| BM25 | 8 | 0.92 | 0.80 | 0.8607 | 0.0922 |
| Semantic | 8 | 0.94 | 0.66 | 0.8557 | 0.0271 |
| Hybrid | 8 | 1.00 | 0.52 | 0.9173 | 0.3309 |

**Interpretation:** In this run, hybrid retrieval at top-k 8 achieved the highest source hit rate and MRR. BM25 at top-k 8 achieved the highest source-page hit rate. Hybrid retrieval had higher average latency in this experiment. These measurements concern retrieval, not factual accuracy of generated answers.

The experiment varies retrieval strategy and retrieval depth. It does not by itself cover every optimisation dimension listed in the assignment, such as model size, chunk size, embedding-model alternatives, exact versus approximate indexing and context length.

## 10. Limitations and requirement gaps

The assignment requires at least 50 distinct test queries with independently verified reference answers and relevant source evidence, kept separate from training and tuning data. The work documented here does not establish that this complete benchmark has been created and independently verified.

Other items requiring verification or additional work include:

- Quantitative answer-quality evaluation and independent evaluation of the claim verifier.
- Evidence that the final multi-step answer depends on combined evidence from multiple passages.
- Full coverage of the three selected transformer-understanding tasks and a baseline comparison.
- Robust automatic document classification, duplicate/near-duplicate detection, entity and relationship extraction, and incremental addition without a full rebuild.
- Additional resource experiments across the optimisation dimensions specified in the assignment.
- Dataset provenance, reuse permissions and clear access instructions.

The current evidence verifier has shown both useful flags and a false-positive case. It should therefore be described as a heuristic aid, not a fully reliable factuality guarantee.

## 11. Reproducibility

Create and activate a virtual environment, install dependencies and run the application:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The answer-generation component uses Ollama and the configured Qwen model. Ensure Ollama is installed and the required model is available locally before testing answer generation.

Run the automated tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_sprint_features.py" -v
```

Run the resource experiment:

```powershell
.\.venv\Scripts\python.exe resource_experiments.py
```

Train the NER model:

```powershell
.\.venv\Scripts\python.exe train_transformers.py --task ner --epochs 1 --max_examples 500
```

## 12. AI usage

AI tools were used as development support for coding assistance, debugging, explanations and documentation. The local Qwen model is used by the application for answer generation. The separate `AI_USAGE.md` file should record significant prompts, generated or adapted components, verification steps and corrections, as required by the assignment.

## 13. Conclusion

MediLit Intelligence provides a working research-document investigation interface with lexical, semantic and hybrid retrieval, evidence display, local answer generation, a trained NER component and initial testing and retrieval experiments.

The measured results and failure examples also show that retrieval quality and generated-answer reliability are different concerns. The limitations above must be addressed or clearly disclosed before the final examination submission.
