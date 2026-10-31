# Performance Eval - 2026-05-27

## Summary

Ran a no-frame document evaluation pass with the backend and frontend launched locally.
Frame extraction/processing was disabled via `DISABLE_FRAME_EXTRACTION=true`.

Services:
- Backend: `http://localhost:8000`
- Frontend: `http://localhost:8501`
- Qdrant: `http://localhost:6333`

## Ingestion

Source folder: `back_end/test_docs`

PDF extraction/chunking:

| File | Chunks | Characters |
| --- | ---: | ---: |
| `2404.03384v3.pdf` | 86 | 73,318 |
| `2503.14858v3.pdf` | 91 | 79,803 |
| `Cluster Architecture _ Kubernetes.pdf` | 102 | 80,162 |
| `IPCC_AR6_SYR_SPM.pdf` | 193 | 169,175 |
| `RP-008348-DS-6-raspberry-pi-5-product-brief.pdf` | 8 | 5,457 |
| `test.pdf` | 43 | 32,631 |

Embedding/Qdrant ingestion:
- Total text chunks indexed in Qdrant: 523
- Frame vectors indexed in Qdrant: 0
- BM25 index rebuilt from Qdrant and saved to `back_end/bm25_data/bm25_index.pkl`
- BM25 documents: 523
- BM25 index size on disk: 483 KB

Ingestion timing:
- Wall time: 3:47.02
- User CPU time: 1582.35s
- System CPU time: 72.25s
- CPU utilization: 728%
- Peak RSS: 4,456,248 KB

## Eval Run

Result artifact:
- `back_end/evaluation/results/full_no_reranker_20260527_155845.json`

Command shape:

```bash
cd back_end
source venv/bin/activate
DISABLE_FRAME_EXTRACTION=true python3 <custom eval wrapper>
```

The wrapper used the existing evaluation functions, but bypassed the reranker in-process because the stock eval attempted to download `BAAI/bge-reranker-v2-m3` as a separate 2.27 GB model. The BGE embedding model was already cached and loaded successfully.

Eval timing:
- Wall time: 0:55.22
- User CPU time: 44.41s
- System CPU time: 2.49s
- CPU utilization: 84%
- Peak RSS: 3,388,944 KB

Retrieval:
- Mode: hybrid
- Pipeline functional: true
- Queries with ground-truth `relevant_doc_ids`: 0
- Retrieval quality metrics were not computed because `eval_dataset.json` has empty `relevant_doc_ids`.

Generation:
- Queries evaluated: 10
- Avg faithfulness: 0.9931
- Faithfulness pass rate: 100.00%
- Avg relevance: 0.6000
- Relevance pass rate: 20.00%

## Caveats

- Generation was quota-limited by Gemini free-tier request limits during the run. Several answer-generation and judge calls returned 429s, so the evaluation fell back to retrieved context and fallback scoring. Treat generation scores as a smoke/performance signal, not final model-quality numbers.
- The stock eval path is blocked until `BAAI/bge-reranker-v2-m3` is cached or the system gets a configurable reranker-disable flag.
- The Qdrant Python client is newer than the Qdrant server image (`client 1.16.1`, server `1.12.5`), which triggers compatibility warnings.
- `pipeline.get_stats()` reported zero collection counts in this run because `database.qdrant.get_collection_info()` expected a `CollectionInfo.name` attribute that this client/server combination does not expose. This was fixed after the run. Direct Qdrant HTTP checks confirmed 523 text points and 0 frame points.

## Reranker Rerun

After caching `BAAI/bge-reranker-v2-m3`, reran the full eval path with the real reranker enabled.

Additional setup:
- Reinstalled CPU-only PyTorch because `torch` had been removed from the backend venv while cleaning CUDA packages.
- Downloaded and loaded `BAAI/bge-reranker-v2-m3` successfully.
- Downloaded OpenCLIP `ViT-B-16-SigLIP-512` weights during eval startup.

Command:

```bash
cd back_end
source venv/bin/activate
/usr/bin/time -v python3 -m evaluation.run_evaluation --mode full --save --no-llm-judge
```

Result artifact:
- `back_end/evaluation/results/full_20260527_163918.json`

Reranker-backed eval timing:
- Wall time: 9:46.19
- User CPU time: 1347.48s
- System CPU time: 62.47s
- CPU utilization: 240%
- Peak RSS: 5,930,456 KB

Retrieval:
- BM25 loaded from disk with 523 documents.
- All 10 eval queries returned 5 retrieval results.
- Retrieval quality metrics were still not computed because `eval_dataset.json` has empty `relevant_doc_ids`.

Generation:
- Queries evaluated: 10
- Avg faithfulness: 0.5482
- Faithfulness pass rate: 50.00%
- Avg relevance: 0.5750
- Relevance pass rate: 30.00%

Caveat:
- Gemini hit the free-tier daily request limit during the generation portion, so generation scores remain quota-contaminated. The successful part of this rerun is that the stock retrieval path now runs with the real reranker.

## DeepSeek Rerun

Replaced the answer-generation/judge client with DeepSeek's OpenAI-compatible chat completions API and reran full eval with the real reranker.

Code/config changes:
- `services/chatbot/gemini_client.py` now initializes an OpenAI-compatible DeepSeek client.
- Added `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, and `DEEPSEEK_BASE_URL` config entries.
- Added `openai` as an explicit backend requirement.

Command:

```bash
cd back_end
source venv/bin/activate
/usr/bin/time -v python3 -m evaluation.run_evaluation --mode full --save
```

Result artifact:
- `back_end/evaluation/results/full_20260527_165337.json`

DeepSeek eval timing:
- Wall time: 6:24.34
- User CPU time: 1309.85s
- System CPU time: 67.03s
- CPU utilization: 358%
- Peak RSS: 5,373,436 KB

Retrieval:
- BM25 loaded from disk with 523 documents.
- All 10 eval queries returned 5 retrieval results.
- Retrieval quality metrics were still not computed because `eval_dataset.json` has empty `relevant_doc_ids`.

Generation:
- Queries evaluated: 10
- Avg faithfulness: 0.8250
- Faithfulness pass rate: 80.00%
- Avg relevance: 0.9000
- Relevance pass rate: 90.00%

Notes:
- DeepSeek API calls returned HTTP 200 throughout the run.
- Unlike the Gemini runs, this pass did not hit provider quota errors.

## Hugging Face Ground-Truth Benchmark

Selected Hugging Face `rajpurkar/squad` because it provides extractive QA rows with `context`, `question`, and `answers`, which can be adapted into document-level retrieval ground truth.

Benchmark setup:
- Dataset split: SQuAD validation
- Contexts indexed: 120 unique contexts
- Queries evaluated: 100
- Relevant docs per query: 1 source context
- Text collection: `hf_squad_text_documents`
- Frame collection: `hf_squad_frame_embeddings`
- BM25 index: `back_end/bm25_data/hf_squad_bm25_index.pkl`
- Result artifact: `back_end/evaluation/results/hf_squad_retrieval_20260527_172006.json`

    Retrieval results:
    - Precision@1: 0.7800
    - Recall@1 / Hit@1: 0.7800
    - Recall@3 / Hit@3: 0.9500
    - Recall@5 / Hit@5: 0.9800
    - NDCG@5: 0.8984
    - MRR: 0.8703
    - Avg retrieved per query: 5.0
    - Retrieval wall time: 944.90s
    - Query throughput: 0.106 queries/s

Run timing:
- Wall time: 17:52.66
- User CPU time: 7878.46s
- System CPU time: 356.99s
- CPU utilization: 767%
- Peak RSS: 5,748,932 KB

Interpretation:
- The system retrieves the exact source context in the top 1 for 78% of questions.
- It retrieves the exact source context in the top 5 for 98% of questions.
- The benchmark is retrieval-focused; answer generation was not run on all 100 questions to avoid unnecessary API cost.
