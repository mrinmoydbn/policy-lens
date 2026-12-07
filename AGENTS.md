# Engineering guardrails

- Use Python 3.11 or later and Windows-safe paths with `pathlib.Path`.
- Keep application code in `src/policy_lens/` with separate schema, ingestion, embedding, indexing, and retrieval modules.
- Use strict Pydantic v2 schemas for chunks and retrieval traces. Keep page numbers one-based and preserve source metadata.
- Keep indexing and retrieval deterministic. Break score ties using chunk IDs, use one-based ranks in reciprocal rank fusion, and keep measured timing out of ranking decisions.
- Keep pytest offline. Use synthetic PDFs, deterministic embeddings, and a fake or lightweight reranker. Never call live Gemini APIs or download FastEmbed or FlashRank weights during pytest.
- Keep the README in sync with the install instructions, CLI behavior, and retrieval defaults.
- Milestone 1 covers ingestion and retrieval. FastAPI and Streamlit are later milestones.
