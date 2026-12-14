# MediLit Intelligence — Dataset Datasheet

**Project domain:** Healthcare research and scientific literature  
**Purpose:** Document the research-paper corpus used by MediLit Intelligence.  
**Status:** Draft — confirm the final corpus inventory, sources, counts and licences before submission.

## 1. Dataset overview

MediLit Intelligence uses research papers as a searchable evidence corpus. It extracts document text and metadata, divides text into chunks, indexes the chunks, and retrieves relevant passages to answer research questions.

**Important:** This is a research-literature corpus, not a collection of patient MRI or X-ray images and not a clinical dataset.

| Item | Project location / status |
|---|---|
| Original documents | `data/raw/` |
| Extracted passages | `data/cache/document_chunks.json` |
| Evaluation files | `data/evaluation/` |
| Document metadata | SQLite database |
| Document and chunk totals | Read from the application Dashboard; record final values |

## 2. Research papers identified

These titles appear in the available project index or evaluation records. Check `data/raw/` and the application database to confirm the final list.

1. *Brain tumor segmentation and detection in MRI using convolutional neural networks and VGG16* (indexed metadata shows 2025).
2. *Research Article Automated Technique for Brain Tumor Detection From Magnetic Resonance Imaging Based on Local Features, Ensemble*.
3. *Pain Neuroimaging in Humans: A Primer for Beginners and Non-Imagers*.
4. *Research Article COV-DLS: Prediction of COVID-19 from X-Rays Using Enhanced Deep Transfer Learning Techniques*.
5. *Breast Cancer Histopathology Image Classification*.
6. *Deep-learning based osteoporosis classification in knee X-rays using transfer-learning approach*.

## 3. Dataset names found in the project evidence

| Dataset / source | Evidence found |
|---|---|
| BraTS 2021 | An extracted passage from the brain-tumour paper says the research used the BraTS 2021 dataset. |
| RSNA-MICCAI Brain Tumor Radiogenomic Classification | The same paper describes this competition dataset and image labelling/training/testing. |
| BrainWeb | The paper's extracted text mentions using BrainWeb data. |
| Kaggle brain MRI datasets | Mentioned in evaluation reference material; exact dataset identity needs confirmation from the paper. |

A dataset mentioned in a paper is not necessarily included as a file in this project. Verify each dataset's exact name, version and role against the original paper before making a final claim.

## 4. Sources and file formats

The exact download URLs and access dates have not yet been confirmed. Record the publisher/repository landing page or DOI for each paper; do not invent links.

The application supports:
- **PDF** (`.pdf`) — research papers.
- **DOCX** (`.docx`) — Word documents.
- **TXT** (`.txt`) — plain-text documents.

Confirm which formats are actually present in `data/raw/`.

## 5. Data fields and metadata

| Level | Fields | Meaning |
|---|---|---|
| Document | `paper_id`, `title`, `authors`, `publication_year`, `file_path`, `file_type` | Identifies and describes each source paper. |
| Chunk | `paper_id`, `title`, `publication_year`, `page_number`, `text`, `file_path` | Stores an extracted passage and links it to its source and page. |

Retrieval results may also contain source IDs, retrieval scores, retrieval method and matched subquestions.

## 6. Collection and preprocessing

1. Users upload research documents through the application.
2. Files are stored in `data/raw/` and registered in the SQLite database.
3. Text and page information are extracted.
4. Available metadata such as title, authors and year is recorded.
5. Extracted text is split into smaller passages (chunks).
6. Passages are indexed for BM25 lexical search and MiniLM semantic search.
7. BM25, semantic or hybrid retrieval returns relevant passages with source information.

PDF extraction may lose tables, figures, equations or layout. Metadata can be incomplete, and chunk boundaries can separate statements from their context. Record the actual chunk size and overlap used in the final configuration.

## 7. Licensing and usage restrictions

The licence for each paper has not yet been verified. Before sharing the corpus or publishing the repository:

- Check each paper's licence and publisher terms.
- Record the original URL/DOI, access date, licence and redistribution permission.
- Do not publish copyrighted or paywalled PDFs unless redistribution is allowed.
- Check the licence of an underlying medical-image dataset separately.
- Do not include confidential or identifiable patient information.

## 8. Limitations

- The final document count and complete paper inventory must be confirmed.
- The available records show several medical topics, so unrelated papers may affect retrieval.
- A paper may mention a dataset without using it in its own experiments.
- Extracted text and metadata may contain errors.
- The system is for research-literature investigation, not clinical diagnosis.
- Evaluation query count and independent ground-truth verification must be checked before reporting final evaluation compliance.

## 9. Final inventory checklist

Complete these values from the actual project before submission.

| Measure | Final value |
|---|---:|
| Registered research papers | To measure in Dashboard |
| Files in `data/raw/` | To count |
| PDF / DOCX / TXT files | To count |
| Indexed chunks | To measure in Dashboard |
| Evaluation queries | To count in final evaluation file |

## 10. Source manifest

Maintain one row per document with these fields:

`document_id, title, authors, publication_year, file_name, file_format, source_url, doi, access_date, licence, redistribution_allowed`

**Declaration:** This datasheet is based on the project code and available indexed/evaluation records. Confirm all marked items against the final local corpus and original publications before submission.
