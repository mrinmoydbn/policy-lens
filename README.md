# policy-lens

policy-lens indexes Indian health insurance policy PDFs and answers questions with citations. Milestone 3 adds a Streamlit audit workspace for policy management, verified clause citations, retrieval comparison, and SQLite query history and telemetry.

## Windows setup

From the repository root in PowerShell, use 64-bit Python 3.11 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\pytest.exe -v
```

The dependency install uses wheels for third-party packages. Tests generate their own PDFs and use local or stub models. Streamlit smoke tests run in process with a stub API. The suite runs offline without a browser, a Gemini key, or model downloads.

## Run the API

Copy `.env.example` to `.env` if you need a local configuration file. Set `GEMINI_API_KEY` and optionally `GEMINI_MODEL` to generate answers. Start the backend from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m uvicorn policy_lens.api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the API. FastEmbed and FlashRank are the defaults. With this configuration, ingestion and retrieval use zero Gemini API quota. Gemini receives the question and the final retrieved excerpts only when there is evidence to generate an answer. The first use of each local model can download its weights. Set `EMBEDDING_PROVIDER=gemini` to explicitly use Gemini for embeddings, or `EMBEDDING_PROVIDER=hashing` for deterministic local embeddings.

| Method and route | Behavior |
| --- | --- |
| `GET /health` | Report the configured generator model, embedding provider, and indexed policy count. |
| `GET /policies` | List registered policies. |
| `POST /policies/ingest` | Upload a searchable PDF in the multipart `file` field, up to 20 MiB. A matching upload reuses the registered index. |
| `DELETE /policies/{doc_id}` | Remove the PDF, index, and policy registry entry. Existing audits remain in history. |
| `POST /query` | Accept `doc_id`, `question`, optional `retrieval_mode` (default `hybrid_rerank`), and optional `top_k` (default 5, maximum 20). Return the verified audit and its `X-Query-Id`. |
| `GET /history?limit=20` | Read recent reports and telemetry, newest first. |
| `DELETE /history/{query_id}` | Remove a stored audit report. |

For example, upload a policy with `curl.exe` from another PowerShell window and use the returned `doc_id` in a query through Swagger.

```powershell
curl.exe -F "file=@data/policies/hdfc_optima_secure.pdf" http://127.0.0.1:8000/policies/ingest
```

The verifier checks each chunk ID against the final retrieval results and checks its quote as a contiguous excerpt after case and whitespace normalization. It takes page and clause metadata from the indexed chunk, drops unsupported citations, and abstains when no citation can be verified. Quote verification establishes that the cited text exists. Review that text to judge whether it supports the model's interpretation.

The API stores reports and telemetry in `storage/policy_lens.db` and the uploaded PDF and index in `storage/policies/<doc_id>/`. Set `POLICY_LENS_STORAGE` to use another storage root. Run one server worker per storage root. Prices are estimates based on the generator's per-model pricing map, configurable through `GeminiAnswerGenerator(pricing=...)`. Unpriced models report zero estimated cost.

## Run the Streamlit audit workspace

Keep FastAPI running in the first PowerShell window. From the repository root in a second window, run the following command and open [the audit workspace](http://127.0.0.1:8501).

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\src\policy_lens\ui.py --server.address 127.0.0.1 --server.port 8501
```

Streamlit connects to `http://127.0.0.1:8000` by default. Set `$env:POLICY_LENS_API_URL` in the Streamlit window before launching if FastAPI uses a different address. Configure `GEMINI_API_KEY` on the API side for answer generation.

- Upload a searchable PDF up to 20 MiB or select an indexed policy from the sidebar. Review its page, chunk, and table counts there.
- Choose a sample question or enter your own. New audits default to `hybrid_rerank` and five results. The sidebar also offers `hybrid_rrf`, `vector_only`, and `bm25_only`, with a result limit of 1 to 20.
- Expand a verified citation to inspect the surrounding indexed text. In **Retrieval Breakdown**, compare scores and ranks across the stages used by the selected mode. Include the full candidate pool to see clauses that fell outside the final results.
- In **Query Telemetry & History**, inspect timing, token usage, and estimated cost. Select a history row to reopen its saved report, including citations and retrieval details. Opening history uses the stored result and works after its policy is deleted.

## Query a policy from the CLI

This command runs all four modes with local FastEmbed embeddings. On first use, FastEmbed downloads `BAAI/bge-small-en-v1.5` to `storage/fastembed/` and FlashRank downloads TinyBERT to `storage/flashrank/`. Embedding inference runs on the CPU and uses zero Gemini API quota.

```powershell
.\.venv\Scripts\python.exe .\scripts\ingest_and_query.py .\data\policies\hdfc_optima_secure.pdf "Excl 01" --top-k 3
```

Use hashing and the lexical reranker for a smoke run that works without any downloaded weights. This query targets the cataract limit table in the supplied New India Mediclaim policy.

```powershell
.\.venv\Scripts\python.exe .\scripts\ingest_and_query.py .\data\policies\new_india_mediclaim.pdf "cataract limit 80000" --embedding hashing --reranker lexical --top-k 2
```

Set `FASTEMBED_MODEL` in `.env` to select another FastEmbed model. The `--embedding` flag overrides `EMBEDDING_PROVIDER`, which defaults to `fastembed`. To opt into Gemini, set `GEMINI_API_KEY` in `.env` and pass `--embedding gemini`. Gemini receives passages and queries, paces embedding items at 80 per minute per provider instance, and honors structured retry delays.

## Index and retrieval

- PyMuPDF extracts text. pdfplumber converts detected grid tables to intact Markdown chunks. Long text clauses split at 1,600 characters with 15% overlap to leave room in BGE's 512-token window. Token counts vary with the text, and intact tables can exceed the model window. Ingestion needs a searchable text layer and uses layout heuristics for headings, margins, and table detection.
- The CLI reuses indexes under `storage/indexes/<configuration>/<doc_id>/index.npz` based on PDF contents, embedding provider and model, and ingestion settings. Pass `--rebuild` to replace a cached index or `--storage` to select another root. Loading rebuilds BM25 from the stored chunks and restores the vectors without re-embedding passages. A query still needs its own vector.
- `bm25_only` searches insurance tokens, including exclusion codes and amounts. `vector_only` uses cosine similarity. `hybrid_rrf` fuses the two lists with one-based ranks and `k=60`. `hybrid_rerank` scores the fused candidates with FlashRank or the lexical fallback. Use `--candidate-k` to change the depth of the trace and reranking pool.
- The offline tests use controlled dense vectors to demonstrate complementary retrieval and check score math, stable ties, persistence, and PDF metadata. Those fixtures measure pipeline behavior on known examples.
