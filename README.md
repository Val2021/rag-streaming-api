# RAG Streaming API

FastAPI-based chatbot API using **Retrieval-Augmented Generation (RAG)**, **Qdrant**, **Prefect**, **MLflow AI Gateway**, and **Server-Sent Events (SSE)** for streaming responses.

The application retrieves relevant chunks from a vector database, uses them as context, and generates grounded answers with the selected LLM.

---

## Architecture overview

```mermaid
flowchart TD
    subgraph OFF["OFFLINE — Prefect ingestion pipeline"]
        direction TB
        PDF[PDF documents] --> CH[Docling + HybridChunker]
        CH --> EMB["MLflow AI Gateway / Cohere embeddings"]
        EMB --> UP[Batch upsert]
    end

    DB[(Qdrant — vectors + metadata)]
    UP --> DB

    subgraph ON["ONLINE — FastAPI RAG pipeline"]
        direction TB
        Q[User question] --> API[FastAPI]
        API --> QE["MLflow AI Gateway / Cohere query embedding"]
        QE --> RET[Similarity search]
        RET --> CTX[Top-K chunks + context]
        CTX --> GEN["MLflow AI Gateway / Gemini generation"]
        GEN --> SSE[SSE streaming response]
    end

    RET -->|Query vector| DB
    DB -->|Matching chunks| RET

    classDef offline fill:#e8eefb,stroke:#5276b5,color:#172b4d
    classDef online fill:#e5f5eb,stroke:#40845c,color:#173b29
    classDef storage fill:#fce8eb,stroke:#bc5368,color:#602132
    class PDF,CH,EMB,UP offline
    class Q,API,QE,RET,CTX,GEN,SSE online
    class DB storage
```

The offline pipeline indexes documents independently of API requests. The online pipeline retrieves the indexed content and generates streaming answers. Both use MLflow AI Gateway for model calls and share the Qdrant collection. Prefect is not required to serve API requests after ingestion.

---

## Run locally

### 1. Prerequisites and installation

- Python 3.14 and [uv](https://docs.astral.sh/uv/)
- A Qdrant instance (for example, [Qdrant Cloud](https://cloud.qdrant.io/))
- A Cohere API key for embeddings and a Google Gemini API key for generation
- Local access to Prefect and MLflow AI Gateway

```bash
git clone https://github.com/Val2021/rag-streaming-api.git
cd rag-streaming-api
uv python install 3.14
uv sync --frozen
cp .env.example .env
```

Run the following commands from the repository root. Keep each long-running service in a separate terminal.

### 2. Start and configure MLflow AI Gateway

In a separate terminal, start MLflow. An isolated environment can be used for the gateway and its LiteLLM provider integration:

```bash
uvx --from 'mlflow==3.18.0' --with litellm mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

Open [MLflow UI](http://localhost:5000). In the AI Gateway section, configure the provider credentials and create these endpoints:

| Endpoint name | Provider | Model |
| --- | --- | --- |
| `rag-embeddings` | Cohere | `embed-v4.0` |
| `rag-chat` | Google Gemini | A Gemini Flash-Lite model available to your account |

Use your own provider API keys in the gateway. The application uses the endpoint names rather than provider credentials directly. The embedding endpoint must return 1536-dimensional vectors. Keep MLflow running during ingestion and API requests.

### 3. Configure Qdrant and the application

Create a Qdrant Cloud cluster (or use an existing instance), obtain its URL and API key, and update `.env`. The following is an example for a dedicated lab collection:

```dotenv
QDRANT_URL=https://your-cluster-url
QDRANT_API_KEY=your-qdrant-api-key
COLLECTION_NAME=mental_health_knowledge_base_prefect
EMBEDDING_URL=http://localhost:5000/gateway/rag-embeddings/mlflow/invocations
EMBEDDING_MODEL=cohere/embed-v4.0
EMBEDDING_DIMENSION=1536
LLM_BASE_URL=http://localhost:5000/gateway/mlflow/v1
LLM_API_KEY=unused
LLM_DEFAULT_MODEL=rag-chat
RETRIEVAL_TOP_K=5
```

`LLM_API_KEY=unused` is a placeholder for the OpenAI-compatible client when the local gateway does not require authentication. Do not commit `.env`, provider credentials, MLflow databases or local checkpoint files.

Place your source PDFs in `data/`. The ingestion pipeline processes PDF files from this directory. Use documents you are authorized to send to the configured model providers.

### 4. Start Prefect locally

Create a local profile once and configure it to use the local server:

```bash
uv run prefect profile create local
uv run prefect profile use local
uv run prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
```

If the profile already exists, skip the creation command. Start the server in its own terminal:

```bash
uv run prefect -p local server start
```

Open [Prefect UI](http://localhost:4200). No Prefect Cloud account is required for this local setup.

### 5. Validate ingestion prerequisites (optional)

From another terminal, verify the embedding endpoint:

```bash
uv run python -m scripts.test_embedding
```

Expected vector dimension: `1536`.

Inspect document processing without generating embeddings or uploading points:

```bash
uv run python -m scripts.ingest --dry-run
```

The dry run displays sample chunks and appears in Prefect as a flow run. Only the document-processing task is executed.

The collection is automatically prepared by the full ingestion flow. To prepare it separately, run:

```bash
uv run python -m scripts.create_collection
```

An existing collection is preserved, not deleted. Use a collection compatible with the configured embedding dimension and cosine distance.

### 6. Run the ingestion pipeline

Choose one of the following execution methods. Do not run both against the same collection concurrently.

#### Option A — Command line

```bash
uv run python -m scripts.ingest
```

The flow is registered in the local Prefect server and can be monitored in its UI.

#### Option B — Prefect UI deployment

In a separate terminal, register and serve the ingestion deployment:

```bash
uv run python -m workflows.serve_ingestion
```

Keep this process running. In [Prefect UI](http://localhost:4200):

1. Open **Deployments** and select `rag-ingestion-local` (under the `rag-ingestion` flow).
2. Select **Run** and set `dry_run` to `false` and `start` to `0`.
3. Submit the run for immediate execution.
4. Open the flow run to inspect its graph, task states, duration and logs.

No separate worker or work pool is needed for this served deployment.

The full flow validates the embedding gateway, ensures the Qdrant collection exists, processes PDFs, generates embeddings in batches of 32 and upserts the resulting points into Qdrant. Progress is saved after successful batches. See [Ingestion and checkpoint recovery](#ingestion-and-checkpoint-recovery).

### 7. Observe and verify ingestion

- **Prefect:** [http://localhost:4200](http://localhost:4200) — open the `rag-ingestion` flow run to inspect task states and logs (`validate-embedding-api`, `ensure-collection`, `process-documents`, `generate-embeddings`, `upsert-qdrant`).
- **MLflow:** [http://localhost:5000](http://localhost:5000) — inspect AI Gateway endpoint logs/traces for model requests, errors, latency and token usage where available. These are gateway-level traces, not a complete trace of every RAG stage.
- **Qdrant:** [Qdrant Cloud](https://cloud.qdrant.io/) — open your cluster and collection to inspect points, vectors and metadata. In the Qdrant console, obtain the exact count (replace the collection name if necessary):

```http
POST collections/mental_health_knowledge_base_prefect/points/count
{
  "exact": true
}
```

Compare the count with the number of chunks reported by Prefect for a fresh collection. The expected count depends on your PDFs.

Validate retrieval:

```bash
uv run python -m scripts.test_retrieval
```

### 8. Start and test the API

Keep MLflow and Qdrant available. Prefect is not required for serving API requests after ingestion.

```bash
uv run uvicorn app.main:app --reload --port 8000
```

Open [Swagger UI](http://localhost:8000/docs) or [ReDoc](http://localhost:8000/redoc). In Swagger, use **Try it out** to test `/health`, `/chat/models`, `/search` and `/chat/stream`. Select `rag-chat` when a generation model is requested. Use the request schemas displayed by Swagger.

For incremental SSE output, use the streaming test in a terminal:

```bash
uv run python -m scripts.test_stream
```

### Local interfaces

| Service | URL | Purpose |
| --- | --- | --- |
| Prefect | [http://localhost:4200](http://localhost:4200) | Ingestion orchestration and monitoring |
| MLflow | [http://localhost:5000](http://localhost:5000) | AI Gateway configuration and model-call observability |
| FastAPI / Swagger | [http://localhost:8000/docs](http://localhost:8000/docs) | Interactive API testing |
| ReDoc | [http://localhost:8000/redoc](http://localhost:8000/redoc) | API reference |
| Qdrant Cloud | [https://cloud.qdrant.io/](https://cloud.qdrant.io/) | Vector storage inspection |

---

## Architecture

### Ingestion flow

```mermaid
flowchart TD
    A[Validate MLflow embedding endpoint] --> B[Ensure Qdrant collection]
    B --> C[Process PDFs with Docling and HybridChunker]
    C --> D[Generate embeddings via MLflow AI Gateway / Cohere]
    D --> E[Upsert points into Qdrant]
    E --> F[Save checkpoint]
    F -->|Next batch| D
    F -->|All batches complete| G[Clear checkpoint]
```

Prefect orchestrates this offline flow and records task execution and logs.

### Runtime RAG flow

```mermaid
flowchart TD
    A[User question] --> B[FastAPI]
    B --> C[MLflow AI Gateway / Cohere query embedding]
    C --> D[Qdrant similarity search]
    D --> E[Top-K chunks and context construction]
    E --> F[MLflow AI Gateway / Gemini generation]
    F --> G[SSE streaming response]
```

Retrieval happens before generation. The LLM receives only the chunks selected by the retriever.

---

## Project structure

```text
.
├── app
│   ├── api
│   │   ├── chat.py
│   │   └── search.py
│   ├── core
│   │   └── settings.py
│   ├── models
│   │   ├── api.py
│   │   └── document.py
│   ├── rag
│   │   ├── embedder.py
│   │   ├── ingestion.py
│   │   ├── prompts.py
│   │   └── retriever.py
│   ├── services
│   │   └── llm_service.py
│   └── main.py
├── data
├── scripts
│   ├── create_collection.py
│   ├── ingest.py
│   ├── test_embedding.py
│   ├── test_retrieval.py
│   └── test_stream.py
├── workflows
│   ├── first_flow.py
│   └── serve_ingestion.py
├── tests
├── Dockerfile
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## API endpoints

### `GET /health`

Checks whether the FastAPI application is running.

### `GET /chat/models`

Returns the available generation models and the default model.

### `POST /search`

Runs only the retrieval stage.

It embeds the user query, searches Qdrant, and returns the most relevant chunks with their metadata and similarity scores.

### `POST /chat/stream`

Runs the complete RAG flow.

The endpoint:

1. retrieves the most relevant chunks from Qdrant;
2. builds the context;
3. sends the context and query to the selected LLM;
4. streams the generated response using SSE.

The stream contains:

```text
sources
text_delta
...
final
done
```

`text_delta` contains the incremental response and `final` contains the complete concatenated answer.

---

## Technical decisions

### Docling

Docling is used to process the PDF documents while preserving document structure such as headings, sections, and text blocks.

OCR is disabled because the source PDFs contain digitally extractable text.

---

### HybridChunker

The ingestion pipeline uses Docling's `HybridChunker`.

The goal is to combine document structure with a token-size constraint instead of splitting text only by fixed character positions.

The configuration also uses:

```python
merge_peers=True
```

which allows compatible neighboring fragments to be merged when they still fit inside the configured token limit.

---

### Chunk size

The chunking configuration uses:

```python
tokenizer_model = "sentence-transformers/all-MiniLM-L6-v2"
max_tokens = 500
```

The tokenizer is used only to measure chunk size.

It does not generate the embeddings stored in Qdrant.

The actual embeddings are generated using:

```text
cohere/embed-v4.0
```

A maximum of 500 tokens was chosen as a balance between preserving useful local context and avoiding chunks that are too large and introduce retrieval noise.

---

### MiniLM tokenizer

`sentence-transformers/all-MiniLM-L6-v2` is used only as the tokenizer consumed by `HybridChunker`.

Its role is:

```text
text
→ tokenization
→ chunk-size control
```

Embedding generation is handled separately:

```text
text
→ cohere/embed-v4.0
→ vector
```

---

### Qdrant

Qdrant is used as the vector database because the main retrieval operation is semantic vector search.

It provides:

- vector similarity search;
- cosine similarity;
- metadata payloads;
- Top-K retrieval;
- Python client support.

The collection is configured with:

```text
Vector dimension: 1536
Distance: Cosine
```

The similarity score returned by Qdrant is used to rank retrieved chunks.

It represents similarity between the query embedding and the stored chunk embedding, not the quality of the final generated answer.

---

### Top-K retrieval

The default retrieval configuration is:

```text
Top-K = 5
```

This provides multiple relevant candidates to the LLM while keeping the context focused.

The API accepts values between 1 and 10.

---

### Temperature

The generation temperature is:

```text
0.2
```

The application is designed for grounded question answering instead of creative generation.

A low temperature helps produce more consistent answers that remain focused on the retrieved context.

---

### Portuguese prompt

The RAG prompt is written in Portuguese because both the source documents and the expected user queries are primarily in Portuguese.

The selected LLM is multilingual, so an English prompt could also work with Portuguese documents and questions. However, Portuguese was chosen to keep the instructions aligned with the language of the knowledge base and the expected user input, reducing unnecessary language switching and helping maintain more consistent responses.

The prompt instructs the model to:

- answer only using the provided context;
- avoid unsupported information;
- state when the available context is insufficient.

OpenAI documents that its models can understand and generate text in multiple languages and that prompts can be submitted in different languages:
[OpenAI — How can I use the OpenAI API with text in different languages?](https://help.openai.com/en/articles/6742369-how-can-i-use-the-openai-api-with-text-in-different-languages)

---

### Prefect orchestration

Prefect orchestrates ingestion independently of the online API. The local deployment uses `ingest.serve()` and exposes flow runs, task states, logs and execution durations in the Prefect UI.

### MLflow AI Gateway

MLflow centralizes access to the embedding and generation providers. Embeddings use an asynchronous `httpx` client with the endpoint-specific invocation URL. Generation uses `AsyncOpenAI` with the gateway's OpenAI-compatible chat API and supports streaming. Provider credentials are configured in the gateway rather than embedded in application code.

Gateway logs provide visibility into model calls. End-to-end RAG tracing and quality evaluation are separate future improvements.

---

### Server-Sent Events

SSE is used because the generation flow is mainly one-way:

```text
server
↓
client
```

This allows the API to send the response progressively while the model is still generating it.

---

## Ingestion and checkpoint recovery

Embeddings are generated in batches of 32 chunks. Each point uses a deterministic UUID5 derived from the source filename and chunk ID. Reprocessing the same logical chunks updates existing points instead of creating new IDs.

After a successful upsert, the next chunk index is saved in a collection-specific checkpoint:

```text
.ingest_checkpoint_<collection_name>.json
```

Embedding or upsert failures, including HTTP 429 responses, save the current batch position and fail the flow. To resume, run the same command again:

```bash
uv run python -m scripts.ingest
```

Alternatively, submit the Prefect deployment again with `dry_run=false` and `start=0`. The default start value loads the saved checkpoint. A positive `--start` explicitly selects a chunk offset.

The collection is preserved on subsequent runs, and the checkpoint is removed after successful completion. Document processing runs again on resume, so the source PDFs, chunking configuration and ordering must remain unchanged. The checkpoint is local to the execution environment; do not delete the collection while relying on a saved checkpoint.

---

## Testing

Embedding integration:

```bash
uv run python -m scripts.test_embedding
```

Retrieval:

```bash
uv run python -m scripts.test_retrieval
```

Streaming:

```bash
uv run python -m scripts.test_stream
```

---

## Possible improvements

### Ingestion robustness and evaluation

Future improvements include validating existing collection schemas, detecting changes to source documents before resuming, removing stale chunks after document updates, and adding end-to-end RAG tracing and quality evaluation with MLflow.

---

### Hybrid retrieval

The current retrieval implementation uses dense semantic search.

A future version could combine dense retrieval with sparse lexical retrieval and fuse the rankings using Reciprocal Rank Fusion.

---

### Reranking

A reranking stage could be added after the initial retrieval:

```text
Qdrant candidates
↓
reranker
↓
best context
↓
LLM
```

A Cross-Encoder could be used to improve the ordering of candidates before generation.

---

### Async Qdrant client

The embedding and generation integrations are asynchronous, while the current Qdrant integration uses the synchronous client.

For higher concurrency, the retrieval layer could use Qdrant's asynchronous client.

---

### Dependency separation

Document ingestion requires heavier dependencies such as Docling.

Since the runtime API does not process PDFs during normal requests, ingestion dependencies and API runtime dependencies could be separated.

---

### Authentication and rate limiting

A production version should protect model-backed endpoints with authentication and application-level rate limiting.

---

## AI-assisted development

AI was used as a supporting tool during development, mainly for:

- discussing architecture and implementation alternatives;
- reviewing code structure and design decisions;
- debugging integration and deployment issues;
- improving technical documentation.

All suggestions were reviewed and adapted before being incorporated into the project.

The project has been exercised through local ingestion, embedding and streaming tests. The updated setup instructions should also be validated from a clean environment.
