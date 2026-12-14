# Examination requirements: implementation status

This status is based on the code and saved results included in this package. It deliberately distinguishes implemented features from partial work and missing evidence.

| Requirement | Status | What is present / what remains |
|---|---|---|
| A. Multi-format document ingestion | Partial | PDF, DOCX and TXT extraction functions are present and sample DOCX/TXT files are included. The registered corpus in the supplied database is 11 PDFs; demonstrate DOCX/TXT ingestion in the live app for evidence. |
| A. Classification and metadata | Partial | Rule-based document categorisation and metadata fields exist. Verify the category output on unseen documents. |
| A. Duplicate / near-duplicate detection | Partial | SHA-256 duplicate detection and shingle/Jaccard near-duplicate checks exist. The supplied corpus did not produce confirmed near-duplicate pairs in prior tests. |
| A. NER and relationship extraction | Partial | Medical entity and relationship extraction is rule/pattern based. It is not a trained NER transformer. |
| A. Incremental addition | Partial | New documents can be registered, but index fingerprint changes can trigger a full index rebuild; true per-document incremental embedding/index updates are not established. |
| B. Three retrieval approaches | Implemented | BM25 lexical, MiniLM semantic, and hybrid retrieval are included. |
| B. Adaptive retrieval | Partial | Query intent signals and hybrid weighting exist. Need more systematic validation on unseen query types. |
| B. Algorithm from scratch with mathematics | Partial | BM25 is implemented in code from scratch. Include its equations, parameter definitions, and a worked example in the report. |
| C. Three transformer tasks | Not demonstrated | No evidence in this package of three implemented transformer tasks. |
| C. Fine-tune a task-specific transformer | Not satisfied | MiniLM is used as a pre-trained sentence embedding model; this is not task-specific fine-tuning. Add and train at least one task-specific model, save its weights, and report training/evaluation. |
| D. Multi-step retrieval | Partial | A decomposition and multi-step evidence path exists, but a recent test returned the original question only and `multi_step_used=False`. Verify and fix before claiming this requirement. |
| E. Contradiction and evidence analysis | Partial / not demonstrated | Evidence passages and citations are generated, but no independently validated contradiction classifier or reliable contradiction-vs-scope/time/entity analysis is established. |
| F. Self-evaluating generation | Not satisfied | An optional LLM audit exists, but it is not an independent claim-level verifier and previously timed out. Do not claim independent verification. |
| G. Resource optimisation experiments | Partial | Chunk size/model settings and retrieval latency comparisons are saved. A complete controlled experiment over model size, chunk size, top-k, context length, approximate indexing and generation latency is not present. |
| Evaluation: 50 queries | Present, with caveats | A 50-question evaluation set and result files are included. Ground truth independence and manual verification are not established by the files alone. |
| Evaluation: baselines and metrics | Partial | BM25, semantic and hybrid comparisons report source/page hit rates, MRR and retrieval time. Answer token F1 is lexical overlap, not factual correctness. |
| Evaluation: ablation and failure analysis | Partial | Some failure cases are visible in saved outputs. A controlled ablation study is still needed. |
| Examiner-facing app and evidence inspection | Present / verify locally | Streamlit application and evidence retrieval are included. Run it locally and test upload, query, evidence display and unseen questions. |

## Existing measured retrieval results

Saved 50-query, top-5 comparison:

| Strategy | Source retrieval | Correct source + page | MRR | Avg. retrieval time |
|---|---:|---:|---:|---:|
| BM25 | 92% | 72% | 0.8607 | 0.0790 s |
| Semantic | 94% | 56% | 0.8557 | 0.0117 s |
| Hybrid | 96% | 80% | 0.9033 | 0.0839 s |

Saved generation evaluation:
- 50 questions processed.
- Average token F1: 0.3339.
- Average response time: 21.19 seconds.
- Source-page retrieval rate: 64%.
- Token F1 is lexical overlap only; it does not prove factual correctness.
- The evaluation file itself records a source retrieval rate of 0.0 while source-page retrieval is 0.64; explain or correct this metric inconsistency before presenting results.

## Critical known issues to disclose / fix

1. A previous test of a multi-part model-and-dataset question did not decompose the question (`multi_step_used=False`).
2. Some answers included claims not fully supported by the retrieved passages. Citation formatting and claim-level grounding need further validation.
3. At least one paper's title/abstract content appears internally inconsistent (the brain-tumour-titled paper contains autonomous-driving segmentation discussion). This can mislead retrieval and answer generation.
4. The current corpus/database has 11 PDF records. DOCX and TXT extraction support should be demonstrated separately.
5. The optional Qwen 3B verification call has timed out in prior testing.

Do not state that all A–G requirements are complete until the missing/partial items above have been implemented and evaluated.


## Sprint additions (code added; training/benchmark execution still required)

- **Transformer tasks:** `train_transformers.py` now defines task-specific DistilBERT fine-tuning pipelines for NER, sentence similarity, and NLI. Training examples are weakly/synthetically labelled because no human-annotated labels are included. Run all three training commands and retain the generated `training_metadata.json` and model folders before claiming fine-tuning was executed.
- **Multi-step retrieval:** deterministic decomposition for common model+dataset, model+performance, and comparison patterns is now used before the LLM fallback. The Streamlit app retrieves subquestions separately, merges unique passages, and displays the plan. Test at least 5 compound queries.
- **Contradiction analysis:** `src/evidence_auditor.py` identifies candidate numerical metric conflicts and labels differing years / low-overlap scope as not automatically contradictory. It is a heuristic candidate detector, not a trained contradiction model.
- **Self-evaluation:** the app now runs a separate, non-LLM lexical/numeric claim audit and marks unsupported claims for review/abstention. This is independent of the generator, but not a semantic entailment model; manual checking remains necessary.
- **Resource ablation:** `resource_experiments.py` compares BM25, semantic and hybrid retrieval at k=3/5/8 on the same evaluation questions and corpus. Run it and include its generated JSON/CSV outputs in the report. It supplements, but does not replace, model-size/chunk-size/context-length experiments.
