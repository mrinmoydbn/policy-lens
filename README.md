# policy-lens

policy-lens indexes Indian health insurance policy PDFs and answers questions with verified citations. The Streamlit workspace manages policies, displays audit results, and exposes retrieval scores and SQLite query history. Milestone 4 benchmarks all four retrieval modes on 30 questions drawn from the four supplied policies.

## Architecture

```mermaid
flowchart LR
    PDF["Policy PDF"] --> Ingest["PyMuPDF text and pdfplumber tables"]
    Ingest --> Sparse["BM25"]
    Ingest --> Dense["FastEmbed cosine search"]
    Sparse --> Fuse["Reciprocal rank fusion"]
    Dense --> Fuse
    Fuse --> Rank["FlashRank reranking"]
    Rank --> Generate["Gemini structured answer"]
    Generate --> Verify["Python citation verifier"]
    Verify --> History["SQLite audit and telemetry"]
    History --> API["FastAPI"]
    API --> UI["Streamlit"]
```

The default API audit uses the full path shown. The retrieval settings can return either individual ranking or stop at reciprocal rank fusion before supplying evidence for generation.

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

From the repository root, run the following command and open the [audit workspace](http://127.0.0.1:8501). Streamlit reuses a healthy FastAPI service at `http://127.0.0.1:8000` or starts one in the same process. Set `$env:POLICY_LENS_API_URL` to connect to a backend at a different address.

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\src\policy_lens\ui.py --server.address 127.0.0.1 --server.port 8501
```

Standalone mode indexes the four committed PDFs on first startup and reuses them under `storage/streamlit/` (or `<POLICY_LENS_STORAGE>/streamlit/`). It uses hashing embeddings and a lexical reranker, with no model downloads. The shared library is read-only and custom audits stay in the current Streamlit session.

- Click a **Demo Policy Question** to audit New India Mediclaim using BM25 and the citation verifier. The three questions show a sub-limit, a multi-clause deduction rule, and an abstention for personal claim status. Demo answers use zero Gemini tokens.
- For a custom question in standalone mode, configure `GEMINI_API_KEY` in your local `.env` or submit a password-field key with **Run live audit**. Saving a server key enables live custom answers for everyone who can access the app. The sidebar key is used for one request and clears on submission.
- Run FastAPI separately for PDF uploads, deletion, and saved history. Upload a searchable PDF up to 20 MiB or select an indexed policy from the sidebar. Configure `GEMINI_API_KEY` on that backend for live answers.
- Custom audits default to `hybrid_rerank` and five results. The sidebar also offers `hybrid_rrf`, `vector_only`, and `bm25_only`, with a result limit of 1 to 20.
- Expand a verified citation to inspect the surrounding indexed text. In **Retrieval Breakdown**, compare scores and ranks across the stages used by the selected mode. Include the full candidate pool to see clauses that fell outside the final results.
- In **Query Telemetry & History**, inspect timing, token usage, and estimated cost. Select a history row to reopen its saved report, including citations and retrieval details. Opening history uses the stored result and works after its policy is deleted.

### Deploy to Streamlit Community Cloud

Set **Main file path** to `src/policy_lens/ui.py` and select **Python 3.12** in Advanced settings. Leave Secrets empty for the public demo. Community Cloud uses the root `requirements.txt`, which installs the project and its dependencies from `pyproject.toml`. The app uses Python's built-in SQLite and requires no additional Debian packages.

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

## Evaluation benchmark

Run the benchmark from the repository root in PowerShell. The retrieval run uses the local BGE small model and FlashRank TinyBERT with five final results, a 20-chunk candidate pool, and RRF `k=60`. The first run may fetch model weights. It uses zero Gemini calls and writes [the benchmark report](eval/results.md).

```powershell
.\.venv\Scripts\python.exe eval/run_eval.py --retrieval-only
```

All modes process the same 30 questions. Hit Rate, Recall, and MRR average over the 25 answerable questions. A hit requires a labeled PDF page, the indexed clause when available, and an evidence anchor. Recall measures the fraction of distinct labeled evidence targets per question. MRR measures the first relevant rank. The five unanswerable questions contribute to mean retrieval latency and to QA abstention scoring. Times are from one warm local run and include scoring and ranking by the retriever. Ingestion, model warm-up, and benchmark reporting are outside that measurement.

| Mode | Scored / run | Hit Rate@5 | Recall@5 | MRR@5 | Avg retrieval (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_only` | 25 / 30 | 76.0% | 67.3% | 0.601 | 2.75 |
| `vector_only` | 25 / 30 | 88.0% | 80.0% | 0.673 | 13.55 |
| `hybrid_rrf` | 25 / 30 | 84.0% | 79.3% | 0.738 | 16.20 |
| `hybrid_rerank` | 25 / 30 | 80.0% | 73.3% | 0.730 | 100.32 |

Use the dry run to exercise the complete benchmark offline with hashing, lexical reranking, the mock generator, and the real citation verifier. The mock always abstains, so this run checks metric wiring.

```powershell
.\.venv\Scripts\python.exe eval/run_eval.py --dry-run --output .\storage\eval-dry-run.md
```

For live QA, set `GEMINI_API_KEY` in `.env` or the PowerShell environment. The QA run uses only the hybrid-reranked evidence for generation. It waits between Gemini requests and retries HTTP 429 with bounded attempts, honoring structured retry delays. Adjust the pacing to your project quota. Pass `--output` to keep the QA report alongside the retrieval snapshot.

```powershell
.\.venv\Scripts\python.exe eval/run_eval.py --with-qa --delay 5.0
```

Verdict and abstention accuracy compare exact labels. The citation rate measures the proportion of proposed quotes that pass verification. The report also shows estimated cost per 1,000 queries using configured model prices. Cost and timing measurements come from successfully completed runs.

### Failure Analysis & Engineering Trade-offs

- **Missing evidence across a page break.** New India Mediclaim `nm-04` missed in all four modes. The Excl 02 introduction on PDF page 15 ranks highly, while the cataract list item and its 24-month heading are on page 16. Linking neighboring chunks from the same clause would make both pieces available for retrieval.
- **Compound queries dilute lexical matches.** In `nm-07`, BM25 found the standard cataract clause and ranked ICU definitions above the page 9 table containing the two daily caps. Vector-only retrieved all three targets. Decomposing compound questions would give each requirement its own candidate list.
- **Fusion and reranking change which evidence survives.** Vector-only led on Hit Rate@5 and Recall@5, while RRF led on MRR@5. FlashRank added CPU work and reduced top-five recall on this dataset. Trace inspection can distinguish failures in candidate selection from changes introduced by the reranker.
- **Table chunks preserve row and column relationships.** Page 10 in the Star PDF contains separate tables with the same sum-insured rows. Keeping the headers beside the values preserves which cap belongs to each treatment. Large grids put pressure on the models' input windows, and row-level indexing with repeated headers is an alternative to test.
- **Local embeddings reserve quota for QA.** FastEmbed's local inference removes embedding requests and their network round trips from the default pipeline. Gemini still generates the structured answer from retrieved passages. Python verifies the returned quote and supplies its indexed metadata. Quote verification establishes text provenance. Verdict correctness and coverage of every requested detail require separate evaluation.
