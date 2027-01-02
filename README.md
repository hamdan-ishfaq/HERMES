# Hermes — Corrective RAG Research Assistant

> Questions over PDFs, web pages and YouTube transcripts. Hybrid dense + BM25 retrieval with Reciprocal Rank Fusion and cross-encoder reranking, then a check on the evidence: a LangGraph step grades the passages and, when they are weak, says the documents do not contain the answer.

![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![LangGraph](https://img.shields.io/badge/LangGraph-FF4F00?style=for-the-badge)
![Qdrant](https://img.shields.io/badge/Qdrant-1A1A1A?style=for-the-badge)
![Redis](https://img.shields.io/badge/redis-%23DD0031.svg?style=for-the-badge&logo=redis&logoColor=white)

---

## At a glance

- **What:** ask questions over your own PDFs, web pages and YouTube transcripts; answers cite the page, URL or video timestamp they came from.
- **Measured:** corrective against plain RAG on 300 held-out public questions. The score gate cuts wrong answers compared with no gate; the search-again retry did not help, so it is off by default, and most on-topic questions the documents cannot answer still get through. [Results and limits](#corrective-rag).
- **Stack:** FastAPI, LangGraph, Qdrant (dense + BM25 hybrid search with RRF), cross-encoder reranking, Redis semantic cache, Postgres, React, RAGAS.
- **Run it:** `docker compose up -d postgres redis qdrant`, have an Ollama server running, then follow [Setup](#setup).
- **Limits:** corrective retrieval is a filter on weak evidence, not a hallucination check. The older 20-question RAGAS set was written for this repo. Not a production deployment.

---

## What it does

- **Ingest** PDFs, web pages, and YouTube transcripts into a hybrid vector store.
- **Ask** natural-language questions and get answers grounded in the ingested sources, with citation cards that link back to the page, URL, or video timestamp.
- **Retrieve** with hybrid dense + sparse search, fuse with RRF, and rerank with a cross-encoder before any LLM call.
- **Grade** the passages before generating; refuse when they are weak. Searching again with new wording is optional.
- **Cache** semantically similar opening questions to skip the pipeline on repeats.
- **Track** answer quality with RAGAS (faithfulness, answer relevancy, context precision/recall).
- **Multi-turn memory:** last N turns in Postgres feed a query-rewrite step so follow-ups retrieve with prior entities (not long-term user profiles). Disable with `HERMES_MULTI_TURN=0`.
- **Named tools + traces:** retrieval always calls `hybrid_search`; API/UI return `tool_trace`, including each grade, rewrite and refusal.
- **Workspace-scoped KB:** ingest stamps `user_id` on Qdrant payloads; query filters by the JWT user. Re-ingest after upgrading from pre-ACL collections.
- **Real token streaming:** `POST /api/research/stream` emits SSE token events (JSON `POST /api/research` still available).
- **MCP:** `hermes_search` over streamable HTTP with a bearer token, or `hermes_search` / `hermes_research` over stdio.
---

## Architecture

```mermaid
flowchart TD
    UI[React Frontend] -->|JWT + query| API[FastAPI Router]
    API --> Cache{cache_check<br>semantic cache}

    Cache -->|hit ≥ 0.95| Return[Return cached answer<br>bypass retrieval + generation]
    Return --> UI

    Cache -->|miss| Supervisor[supervisor<br>classify complexity]
    Supervisor --> Rewrite[query_rewrite<br>resolve follow-ups]
    Rewrite --> Research[retrieve]

    subgraph Retrieval
        Research --> Embed[nomic-embed-text dense<br>+ BM25 sparse]
        Embed --> Qdrant[(Qdrant)]
        Qdrant -->|dense + sparse prefetch| RRF[RRF fusion]
        RRF --> Rerank[Cross-encoder rerank<br>ms-marco-MiniLM-L-6-v2]
        Rerank --> Parent[Parent-context expansion]
    end

    Parent --> Grade{grade<br>good enough?}
    Grade -->|weak, retry left| Retry[rewrite_retry<br>new wording, optional] --> Research
    Grade -->|still weak| Refuse[refuse<br>not in the documents] --> UI
    Grade -->|good| Draft[research_agent<br>draft answer + citations]
    Draft -->|simple| UI
    Draft -->|multi-hop / synthesis| Synthesis[synthesis_agent]
    Synthesis --> UI
```

The LangGraph pipeline is: `START → cache_check → [END on hit | supervisor → query_rewrite → retrieve → grade → (rewrite_retry → retrieve)* → refuse | research_agent → (synthesis_agent) → END]`. The supervisor classifies query complexity; multi-hop and synthesis queries get a second pass.

---

## Core components

### Hybrid retrieval (`backend/src/rag/retriever.py`)
- **Dense** embeddings via `nomic-embed-text` (Ollama) capture semantic meaning.
- **Sparse** BM25 vectors via `fastembed` capture exact lexical / keyword matches. Documents are stored with term-frequency weights, queries are embedded with `query_embed`, and Qdrant applies IDF (`Modifier.IDF`), so a rare word counts for more than a common one.
- Qdrant runs both as prefetches and fuses them with **Reciprocal Rank Fusion (RRF)**.
- **Parent-child chunking** (`chunker.py`): small child chunks are indexed for precise retrieval, but the larger parent chunk is returned to the LLM for context. Parent text is persisted in the Qdrant payload so expansion works across processes and restarts.

### Upgrading an index made before the IDF modifier

An existing `hermes_docs` collection does not have the modifier. HERMES checks this on first use and stops with an error that names the command, instead of searching without IDF. Run it once:

```bash
cd backend && uv run python -m src.rag.upgrade_sparse_index
```

It changes a collection setting only: no re-ingest, no re-embedding. With embedded Qdrant (`QDRANT_PATH`), stop the API first. Qdrant 1.10 or newer is needed for the modifier.

### Cross-encoder reranking (`backend/src/rag/reranker.py`)
Vector similarity scores candidates independently. The `ms-marco-MiniLM-L-6-v2` cross-encoder rescores the query against each candidate jointly, and passages below `MIN_RERANK_SCORE` (default `0.0`) are dropped before the prompt is built (the best one is kept for the grader).

### Semantic cache (`backend/src/rag/cache.py`)
A Redis-backed cache embeds each query and compares against stored queries by cosine similarity (threshold `0.95`). On a hit, `cache_check` (the first graph node) returns the stored answer and **bypasses retrieval and generation** — an honest latency optimization, not a bypass of "the entire pipeline" before classification.

When the cache is used, and when it is not:

- Only the first question of a conversation reads or writes it. A later turn such as "tell me more" depends on what came before, so it always runs the pipeline.
- Each user has a separate cache. It is dropped when that user adds a document, including an answer still being written at that moment.
- Every entry expires 24 hours after it was written.

### LangGraph agents (`backend/src/agents/`)
- `cache_check.py` — semantic cache gate (entry node).
- `supervisor.py` — classifies complexity (simple / multi-hop / synthesis).
- `query_rewrite.py` — expands follow-ups using prior turns before retrieval.
- `corrective.py` — the graders and the retry rewrite.
- `research.py` — the retrieve, grade, rewrite_retry and refuse nodes, then the draft answer + citations.
- `synthesis.py` — refines multi-hop / cross-document answers.
- `stream_research.py` — real token SSE event generator.

### FastAPI + JWT (`backend/src/`)
- `POST /api/auth/register`, `POST /api/auth/login` — JWT auth.
- `POST /api/research` — JSON Q&A (Bearer token required).
- `POST /api/research/stream` — SSE token stream (same auth/body).
- `POST /api/ingest/pdf`, `/api/ingest/url`, `/api/ingest/youtube` — ingestion (stamps `user_id`).
- `GET /api/eval/dashboard`, `POST /api/eval/run` — RAGAS reporting.

### MCP (`backend/src/mcp/server.py`)
```bash
cd backend && uv run python -m src.mcp.server          # stdio, e.g. for MCP Inspector
cd backend && uv run python -m src.mcp.server --http   # streamable HTTP, see below
```
`hermes_search(query, limit=3)` runs the same retrieve and grade loop and returns JSON under 2,000 characters:

```json
{"status": "ok", "results": [{"text": "...", "source": "...", "location": "page 3", "score": 5.1}]}
```

`status` is `insufficient_evidence`, with no results, when the passages stay weak. Over stdio, `hermes_research` is also available, and `HERMES_MCP_USER_ID` limits both tools to one user's documents (unset, they read every user's, so keep stdio local).

### Connect to NEXUS

NEXUS (a support inbox project) can use HERMES as a read-only document search. Both run on their own; the link is off until configured.

1. Start HERMES with a token and the id of the user whose documents NEXUS may read. To find the id:
   `docker compose exec postgres psql -U hermes -d hermes_db -c "select id, email from users"`

```bash
cd backend
export HERMES_MCP_TOKEN=$(openssl rand -hex 32)
export HERMES_MCP_USER_ID=1
uv run python -m src.mcp.server --http     # http://127.0.0.1:8765/mcp
```

2. Add the server to the NEXUS `MCP_SERVERS` setting:

```json
[{"business_id": "<nexus business id>", "name": "HERMES", "url": "http://127.0.0.1:8765/mcp",
  "token": "<the token>", "read": ["hermes_search"]}]
```

The HTTP server exposes only `hermes_search`, refuses to start without a token (16+ characters) and a user id, and returns 401 without the token. It listens on localhost. If NEXUS runs in a container, set `HERMES_MCP_HOST` and add the host name it uses to `HERMES_MCP_ALLOWED_HOSTS`. It speaks plain HTTP: put a TLS proxy in front for anything beyond one machine. It handles one search at a time.

---

## Corrective RAG

After reranking, the graph asks whether the best passage is good enough (`backend/src/agents/corrective.py`):

1. **Grade** with the cross-encoder score the reranker already produced (no extra model call). Below `-2.0` is weak.
2. **Retry**, off by default (`HERMES_MAX_RETRIES=1` or `2` turns it on): a small LLM rewords the question, HERMES searches again, and new passages are scored against the original question, so a rewrite that drifts cannot pass.
3. **Refuse** if weak: "The documents do not contain the answer to this question." No LLM call, no web search.

Every step appears in `tool_trace` in the API and under "Retrieval steps" in the UI. `HERMES_CORRECTIVE=0` runs plain RAG with the same code. `HERMES_LLM_GRADER=1` also asks the small LLM about unclear scores. Settings are in `backend/.env.example`.

The thresholds are calibrated for the default `ms-marco-MiniLM-L-6-v2` reranker. `bge-reranker-v2-m3` scores on another scale: calibrate again before using it.

### Results

300 held-out questions from SQuAD 2.0 and HotpotQA over 1,576 passages: 190 answerable, 110 not. A further 150 were used to choose the settings. Default `nomic-embed-text`, `ms-marco-MiniLM-L-6-v2` and top 3 passages; `llama3.2:3b` for rewrites, grading and answers. 95% Wilson intervals in brackets.

**Plain** below means hybrid search, rerank and the passage score filter (`MIN_RERANK_SCORE`, with a floor at -2.0 below which nothing is kept). **No filter** is textbook RAG without that filter; it was added after the first held-out run to show what the filter does.

| Retrieval and refusal, n=300 | No filter | Plain | Corrective + 1 retry | Corrective + LLM grader + 1 retry |
|---|---|---|---|---|
| All gold passages found and passed on (n=190) | 89.5% (84-93) | 83.2% (77-88) | 83.2% (77-88) | 61.1% (54-68) |
| Wrong refusals (n=190) | 0.0% (0-2) | 1.1% (0-4) | 1.1% (0-4) | 33.2% (27-40) |
| Correct refusals, off-topic (n=40) | 0.0% (0-9) | 97.5% (87-100) | 97.5% (87-100) | 100% (91-100) |
| Correct refusals, on-topic but not answered by the text (n=70) | 0.0% (0-5) | 12.9% (7-23) | 12.9% (7-23) | 67.1% (56-77) |
| Extra LLM calls per question | 0 | 0 | 0.17 | 1.57 |
| Retrieval seconds, mean / 95th percentile | 1.02 / 1.26 | 0.99 / 1.24 | 1.20 / 2.42 | 1.81 / 2.87 |

| Generated answers, sample of 120 | No filter | Plain | Corrective + 1 retry | Corrective + LLM grader + 1 retry |
|---|---|---|---|---|
| Answerable: correct (n=72) | 83.3% (73-90) | 76.4% (65-85) | 76.4% (65-85) | 55.6% (44-66) |
| Unanswerable: refused (n=48) | 37.5% (25-52) | 70.8% (57-82) | 70.8% (57-82) | 81.2% (68-90) |
| Wrong answers, all (n=120) | 33.3% (26-42) | 22.5% (16-31) | 22.5% (16-31) | 12.5% (8-20) |
| Seconds per question, mean | 2.3 | 1.8 | 2.2 | 2.4 |

What this shows:

- **The score gate is what helps.** Against no filter, wrong answers fall by 10.8 points (paired 95% interval 3.3 to 19.2), at a possible cost in correct answers (6.9 points, interval 0 to 15.3).
- **The retry did not help.** With one retry allowed, it searched again for 49 held-out questions (and 27 tuning questions) and not one passed the grade afterwards. Its answers are identical to plain, which gates on the same score. It added latency and model calls for no gain, so the default is now no retry. That default was chosen from these held-out results, and the no-retry mode was not run as its own column: since no retry changed a decision, its answers would match the "1 retry" column.
- **The score grader misses on-topic unanswerable questions.** A passage on the right subject scores high whether or not it states the answer.
- **The LLM grader is a trade, not a win, so it is off.** It catches most of those questions and gives the fewest wrong answers, but with a 3B model it wrongly refuses a third of answerable questions, including 31 of 50 multi-part ones.
- **Multi-part questions are the weak spot.** The score filter drops the second passage often: all gold passages arrive for 48% of them with it and 62% without. The grader also looks only at the best score, so it cannot see that half is missing.

Limits: "correct" is a string match against reference answers, not a judge. The sources are Wikipedia paragraphs, not your documents. Timings are from one shared 12-thread laptop. The measurement uses one small model. Method, raw per-question results and the commands to repeat it are in [`backend/eval/crag/`](backend/eval/crag/README.md); full tables in [`results.md`](backend/eval/crag/results.md).

**BM25 with IDF, measured afterwards.** The tables above were made before the sparse index had the IDF modifier. Repeated with it on the same 300 held-out questions, the app's retrieval barely moved: all gold passages were found for 159 of 190 answerable questions instead of 158 (paired interval 0 to +1.6 points), and multi-part stayed at 24 of 50. Keyword search on its own did improve (gold passages in its top 3: 135 to 145 of 190), but the dense half and the reranker already recovered almost all of those. So this is a correctness fix, not a measured quality gain. Details in [`results_idf.md`](backend/eval/crag/results_idf.md).

A check of the finished answer against its evidence (the Self-RAG idea) is not implemented.

---

## Evaluation (RAGAS)

Answer quality was also measured with RAGAS over a golden Q&A set written for this repo's own test knowledge base, so treat the scores as a smoke test. This run predates corrective retrieval and used BGE-m3 with `bge-reranker-v2-m3`, not the defaults above. Latest run (`backend/eval_report.json`, `clean_slate_winning` config, 20 questions, judge: Gemini 2.5 Flash Lite through OpenRouter):

| Metric | Score |
|---|---|
| Faithfulness | 1.00 |
| Answer relevancy | 0.87 |
| Context precision | 0.83 |
| Context recall | 1.00 |

Run an evaluation:

```bash
# via API (background job; only users listed in EVAL_ADMIN_EMAILS)
curl -X POST localhost:8000/api/eval/run -H "Authorization: Bearer <token>"

# or directly
cd backend && uv run python -m src.evaluation.ragas_eval
```

If `EVAL_ADMIN_EMAILS` is unset, nobody can start a run through the API. Register the admin account before listing its address, because anyone can register an address that is still free.

The evaluation builds and queries its own Qdrant collection, `hermes_eval`, and does not use the answer cache, so users' documents and cached answers are left alone.

### Upgrading an existing install

- Run `python -m src.rag.upgrade_sparse_index` once (see [the IDF modifier](#upgrading-an-index-made-before-the-idf-modifier)); HERMES stops with an error until you do.
- To run evaluations through the API, set `EVAL_ADMIN_EMAILS` in `backend/.env`.
- PDFs uploaded before this change are still cited under a temporary name such as `tmpab12cd.pdf`. There is no delete route and uploading again adds a second copy, so to fix old citations, delete the `hermes_docs` collection and upload the documents again.
- An evaluation run by an older version left its chunks in `hermes_docs` under the user id `eval`. No real user can see them.
- Answers cached by an older version are never read again and expire within 24 hours.

RAGAS is not part of CI (it depends on a running Ollama judge and takes several minutes). CI runs ruff and the mocked unit tests, with no model or paid key; an integration test exercises the real retriever locally.

---

## Setup

### 1. Start infrastructure

```bash
docker compose up -d postgres redis qdrant
# optional: run a local LLM/embedding server too
# docker compose --profile local up -d
```

You also need an Ollama server reachable at `OLLAMA_API_BASE` serving `nomic-embed-text` (embeddings) and `llama3.1:8b` / `llama3.2:3b` (generation).

### 2. Configure environment

```bash
cp backend/.env.example backend/.env
# edit values as needed (SECRET_KEY is required in production)
```

### 3. Backend

```bash
cd backend
uv sync
uv run uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Frontend

```bash
cd frontend
npm install
npm run dev
```

---

## Tests

| Suite | Command | Requires |
|---|---|---|
| Unit (CI) | `cd backend && uv run pytest -m "not integration"` | Postgres (+ Redis optional) |
| Integration | `cd backend && uv run pytest -m integration` | Qdrant + Ollama + Redis |
| RAGAS | `cd backend && uv run python -m src.evaluation.ragas_eval` | Full stack + judge model |

```bash
cd backend
uv run pytest -m "not integration"      # unit tests (mocked, used in CI)
uv run pytest -m integration            # real Qdrant + Ollama + Redis required
```

---

## Project structure

```text
hermes/
├── backend/
│   ├── src/
│   │   ├── agents/
│   │   │   ├── cache_check.py   # semantic cache gate (entry node)
│   │   │   ├── supervisor.py    # complexity classification + routing
│   │   │   ├── query_rewrite.py # multi-turn retrieval rewrite
│   │   │   ├── research.py      # retrieve/grade/retry nodes + draft
│   │   │   ├── corrective.py    # graders and retry rewrite
│   │   │   ├── synthesis.py     # multi-hop / cross-doc refinement
│   │   │   ├── stream_research.py
│   │   │   └── graph.py         # LangGraph wiring
│   │   ├── tools/               # hybrid_search, fetch_parent, web_fetch
│   │   ├── mcp/                 # MCP server (stdio and HTTP)
│   │   ├── rag/
│   │   │   ├── factory.py       # shared retriever singleton
│   │   │   ├── retriever.py     # Qdrant hybrid search + RRF + ACL filter
│   │   │   ├── reranker.py      # cross-encoder reranking
│   │   │   ├── chunker.py       # parent-child chunking
│   │   │   └── cache.py         # Redis semantic cache
│   │   ├── ingestion/           # pdf / url / youtube loaders
│   │   ├── routers/             # FastAPI endpoints
│   │   ├── evaluation/          # RAGAS eval + golden dataset
│   │   ├── auth.py              # JWT auth
│   │   └── main.py             # FastAPI app (entrypoint: src.main:app)
│   ├── eval/crag/               # plain vs corrective data, runner, results
│   └── tests/
├── frontend/                    # React + Vite UI
└── docker-compose.yml
```

---

## Scope

Corrective retrieval is the agentic part of this project: the graph decides, from what it retrieved, whether to answer or refuse (or search again, if that is turned on). It does not plan tool use beyond that. Intentionally **not** included: a Self-RAG check of the answer against its evidence, web search fallback, long-term user profiles, RBAC/SSO/SCIM, and competing with enterprise legal platforms. Workspace-scoped KB filtering is not a full RBAC platform.
