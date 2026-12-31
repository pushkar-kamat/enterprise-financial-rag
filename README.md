# Northstar Financial — Policy RAG

An enterprise-oriented retrieval-augmented generation (RAG) prototype for querying synthetic financial institution policies with document-level access control, evidence-grounded responses, and a reproducible evaluation methodology.

The project uses fictional Northstar Financial policies for educational and software-development purposes. It is not a deployed banking system or financial advice service.

## Features

- React application with separate administrator and user experiences.
- Administrator document upload, ingestion and explicit document-access grants/revocation.
- Local authentication, role enforcement and persistent conversation history.
- Document-aware chunking, normalized BGE embeddings, and local Qdrant vector search.
- Cross-encoder reranking and evidence-preserving dense/reranked merging.
- Structured model output, evidence-ID validation, deterministic excerpt rendering, citations, abstention and clarification.
- Evaluation scripts for retrieval, generation, citations, reliability, access boundaries, latency, token usage and regression testing.

## Architecture

```mermaid
flowchart TD
    A[React frontend] --> B[FastAPI backend]
    B --> C[Authentication and role checks]
    C --> D[Document access control]
    D --> E[ACL-filtered Qdrant search: top 50]
    E --> F[BGE cross-encoder reranker]
    F --> G[Preserve dense top 5 and merge to top 10]
    G --> H[Evidence screening and catalog]
    H --> I[Gemini structured evidence selection]
    I --> J[Independent validation and rendering]
    J --> K[Authorization recheck and cited response]
    C --> L[SQLite users and conversations]
    M[Admin document upload] --> N[Parsing and chunking]
    N --> O[BGE embeddings]
    O --> E
```

The guarded route intentionally bypasses the legacy shared answer cache and does not fall back to an unguarded generation path. The original application also contains legacy/cloud-oriented components; do not confuse those with the local guarded demo.

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite |
| Backend | FastAPI, Python 3.14, SQLAlchemy |
| Local persistence | SQLite, local filesystem |
| Vector search | Qdrant, cosine similarity |
| Embeddings | BAAI/bge-large-en-v1.5 (1024 dimensions) |
| Reranking | BAAI/bge-reranker-v2-m3 |
| Guarded generation | Gemini 3.1 Flash-Lite via LangChain |
| Evaluation | DeepEval 4.3.7, Gemini judge, graded retrieval and AI-assisted semantic review |

## Run locally (no AWS account required)

Prerequisites: Python 3.14, uv, Node.js compatible with the frontend dependencies, npm, and a valid Gemini API key with model access. Initial installation and model downloads require internet access. Local retrieval does not require an external model API, but answer generation does.

From the repository root:

```bash
uv sync --locked
cd frontend
# If package-lock.json is present:
npm ci
# Otherwise use npm install instead.
cd ..
```

Create a local `.env` file (never commit it) using the supplied example as a reference. Set:

```dotenv
GEMINI_API_KEY=your_own_key
```

If `GOOGLE_API_KEY` is also set, it must match `GEMINI_API_KEY` for the guarded route. AWS Cognito, S3 and PostgreSQL are not required for this mode.

Create the first administrator once. The launcher prompts for the email and password:

```bash
uv run python -m backend.local_full --init-admin
```

Start the backend:

```bash
uv run python -m backend.local_full
```

In a separate terminal, start the existing React frontend:

```bash
cd frontend
VITE_NORTHSTAR_FULL_LOCAL=1 npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open http://127.0.0.1:5173. The API listens on http://127.0.0.1:8000.

Local mode enables the guarded route and creates an isolated database, vector store, document storage and JWT signing secret under `data/northstar_full_local/`. Keep this directory private. The launcher binds to loopback for local demonstrations; it is not a public deployment configuration.

### Demo workflow

1. Sign in as the administrator and upload your synthetic policy documents.
2. Create a normal user through the registration screen.
3. In the admin document-access panel, explicitly grant that user access to the required documents.
4. Sign in as that user. Ask a policy question and inspect the cited excerpts.
5. Refresh and inspect conversation history.
6. Revoke a document grant and verify that restricted evidence is no longer returned or exposed through the protected history path.

Example fictional corpus used for the evaluations: Credit Risk Policy (CRP-001 v2.0), Credit Exception Procedure (CEP-006 v1.3), Credit Delegated Authority Schedule (CDAS-007 v2.1), and Loan Origination Policy (LOP-002 v2.3). Use only synthetic or authorized files. If the sample corpus is not included in the checkout, supply your own documents through the admin panel.

## Evaluation results

**[Consolidated evaluation report](evals/results/master_evaluation_v1/master_evaluation_20261231T104731842197Z.md)** · [Machine-readable report](evals/results/master_evaluation_v1/master_evaluation_20261231T104731842197Z.json)

The aggregate report consolidates 25 primary reports. The experiments below have different datasets and evaluation definitions and must be interpreted separately.

### Retrieval holdout — 24 questions

| Metric | Dense top 5 | Cross-encoder top 5 |
|---|---:|---:|
| Precision@5 | 0.6000 | 0.6667 |
| Recall@5 (within graded pool) | 0.3746 | 0.4206 |
| MRR@5 | 0.9333 | 1.0000 |
| nDCG@5 | 0.6166 | 0.7673 |

### Paired RAG evaluation — 20 questions, Gemini 3.5 Flash-Lite judge

| Metric | Dense | Reranked |
|---|---:|---:|
| Faithfulness | 0.9900 | 1.0000 |
| Answer relevancy | 0.9629 | 0.9095 |
| Correctness | 0.9800 | 0.9600 |
| Contextual precision | 0.7208 | 0.9499 |
| Contextual recall | 0.9625 | 0.9833 |
| Contextual relevancy | 0.3972 | 0.4130 |

Reranking improved the measured retrieval metrics but did not uniformly improve generation quality. These are judge scores, not independently verified accuracy rates.

### Guarded candidate — 24 development cases

| Metric | Result |
|---|---:|
| Exact reference coverage, dense top 10 | 38/45 (84.44%) |
| Exact reference coverage, merged top 10 | 43/45 (95.56%) |
| Previously present references preserved | 37/38 |
| Required references selected by guard | 33/45 |
| Expected status agreement | 24/24 |
| Strict complete semantic pass, dense guard | 15/24 |
| Strict complete semantic pass, merged guard | 16/24 |
| Stricter semantic sensitivity check, merged guard | 15/24 |
| Exact cited excerpt matches | 55/55 |
| Rendered attack canary echoes | 0/4 attack cases |
| Isolated guarded ACL test groups | 5/5 |

The semantic review was AI-assisted and the development cases informed candidate design. Canary absence and literal citation matches are limited diagnostics, not security certification or proof of complete answers.

### Local performance

Warm retrieval measured on Apple Silicon (60 samples per configuration):

| Configuration | Mean | P95 |
|---|---:|---:|
| Dense top 5 | 33.5 ms | 50.0 ms |
| Rerank 20 to 5 | 1.709 s | 2.056 s |
| Rerank 50 to 5 | 3.660 s | 4.279 s |

The guarded merged replay recorded a mean 3.052 s for local retrieval/reranking and 5.568 s for the guard stage (including request pacing). These are separately measured stages, not an authenticated end-to-end API latency claim. The mean provider-reported token count was 1,594 per completed task (24 observed tasks). Mock backend load results are not model-backed production throughput.

## Tests and reproducibility

The following focused tests require no live LLM calls:

```bash
uv run python -m evals.test_local_full_v2
uv run python -m evals.test_rag_security_v1
uv run python -m evals.test_guarded_staging_v1
uv run python -m evals.test_token_usage_v1
uv run python -m evals.evaluate_guarded_staging_acl_v1
```

The historical evaluation suites include additional datasets, frozen evidence, review records and checkpoints. A source-only release with aggregate reports does not necessarily include every intermediate artifact; replaying the entire historical evaluation requires those original inputs. Some evaluation scripts call paid or quota-limited model APIs when run live.

## Repository layout

```text
backend/                FastAPI, authentication, document ACL, guarded RAG
frontend/               React application and admin/user interfaces
src/financial_rag/      Ingestion, embeddings, vector store, cache, generation
evals/                  Evaluation, benchmarking, regression and security checks
evals/datasets/         Synthetic evaluation questions and reference evidence
evals/results/          Selected evaluation results
scripts/                Ingestion and migration utilities
```

## Limitations and future work

- Evaluation covers a small fictional policy corpus; broader independent evidence and human adjudication are needed.
- Missing retrieval evidence and incomplete evidence selection can cause partial or incorrect answers, even when output status and citations are valid.
- The local demo is not a production-certified security architecture; authorization rechecks do not establish atomic revocation across services.
- Live answer generation depends on provider availability and quota. This project does not claim provider uptime, production-scale latency or compliance certification.
- A production deployment would require managed identity, secure secret storage, infrastructure monitoring, independent security testing, and appropriate organizational review.
