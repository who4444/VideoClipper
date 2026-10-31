# WhoLM Interview Preparation — Technical Questions

## Architecture & System Design

1. Walk me through what happens from the moment a user submits a question to when they see an answer, including every service boundary and data transformation. Where are the latency bottlenecks?

2. You chose hybrid retrieval (dense + BM25) over pure dense. When does BM25 meaningfully improve results, and when does it add noise? How did you measure that?

3. Your query is encoded with both BGE-M3 (1024-dim) and CLIP's text encoder (768-dim) to search separate collections. Why not use a single unified embedding space? What's the failure mode of that design choice?

4. You do per-collection min-max score normalization before fusion. Why is that necessary? What happens if you skip it? When does min-max normalization break down?

5. You keep BM25 as an in-process index with pickle persistence rather than using a separate search engine. At what scale does this become a problem? What would you swap to?

## Multimodal RAG

6. Frames are currently stored with CLIP embeddings and timestamp metadata; captioning is not implemented. How would you add captions without making stale captions a permanent failure mode?

7. Your frame dedup uses perceptual hashing with a Hamming distance threshold. What's the risk if the threshold is too aggressive vs. too loose? How did you pick the value of 5?

8. A user asks "what color was the car at 2:30?" The transcript says "vehicle" but the frame clearly shows a red car. Does your system answer correctly? Walk through why or why not.

## Evaluation & LLM-as-Judge

9. Your LLM judge evaluates faithfulness (groundedness in context) and relevance using the same DeepSeek model that generates answers. Why is this a problem for evaluation validity, and what specific mitigations would you add?

10. You structured the judge output as `SCORE / VERDICT / REASONING`. How often does the REASONING contradict the SCORE? If you don't check for that, what silently breaks?

11. Your eval dataset has empty `relevant_doc_ids`. How would you design a ground-truth annotation process for a multimodal RAG system where "relevance" of a retrieved frame or transcript chunk is inherently subjective?

12. Faithfulness and relevance are both 0-1 continuous scores. When would both be high but the answer is still bad? What metric are you missing?

## Infrastructure & Operations

13. Your rate limiter is in-process (in-memory dict, no Redis). You explicitly run `--workers 1`. What happens under load with a single worker? What's your scaling plan — horizontal, vertical, or refactor?

14. You chose pgvector for conversation memory embeddings rather than storing them in Qdrant alongside the content vectors. Why split them? What's the retrieval latency difference?

15. Content processing runs in FastAPI `BackgroundTasks`. What happens if the server crashes mid-processing? How does the auto-recovery work, and what edge cases does it miss?

16. You have a dirty-flag batch mechanism for BM25 (pending >= 50 triggers rebuild). What happens if 49 documents are pending, the server restarts, and the pending list is lost because it's only in memory?

## Security & Robustness

17. Admin endpoints return HTTP 501 when `ADMIN_API_KEY` is empty. Is that better or worse than returning 401? Why?

18. Your error handling sanitizes tracebacks from API responses — but does it for all 13 endpoints? Where in the middleware stack does that sanitization happen, and what escapes it?

19. The CORS origins are configurable via env var. What's the security implication of setting it to `*` in production?

20. Supabase presigned URLs for upload — what's the worst-case attack if an upload URL leaks? Does your processing pipeline validate file types before passing them to FFmpeg or document parsers?

## Design Trade-offs & Future

21. Your hybrid weights default to 0.5/0.5 (BM25/dense). Is that optimal? How would you tune them automatically without overfitting to a small eval set?

22. You use a cross-encoder reranker (BGE-Reranker-v2-M3). What's the latency cost per query? At what throughput does the reranker become the bottleneck, and what would you replace it with?

23. If frame captions are added at ingestion time, how would you version them or trigger re-captioning?

24. You support video and documents. If I asked you to add audio-only files (podcasts), what in your pipeline is reusable and what needs to change?

25. The entire system uses DeepSeek for both generation and evaluation. What breaks if you swap to a different model family tomorrow? Where are the provider-specific coupling points?
