# Gemma Edge App

Gemma 4 E4B (4.5B effective params, Q4_K_M quantization) running entirely on CPU via [Databricks Apps](https://docs.databricks.com/en/dev-tools/databricks-apps/index.html), with **tiered escalation through AI Gateway** for complex queries. Simple requests stay local (free, fast); complex ones route to a governed Model Serving endpoint under Unity Catalog permissions, per-user rate limits, and guardrails.

## Features

- **Tiered routing** — Gemma classifies every query and routes it to itself (local) or to a Databricks Model Serving endpoint (escalate) via AI Gateway.
- **OBO (On-Behalf-Of) auth** — escalation calls carry the end user's OAuth token (`X-Forwarded-Access-Token`) so Unity Catalog governance, AI Gateway rate limits, PII guardrails, and inference-table audit logging apply **per user**, not per-app-service-principal.
- **Thinking mode on both tiers** — Gemma uses its native thinking; Claude uses extended thinking. Server normalizes Claude's reasoning stream into Gemma's `<|channel>thought` framing so the frontend parser handles both.
- **Streaming chat UI** with React frontend and FastAPI backend.
- **Stream resumption** — transparent reconnection when the Databricks Apps 120s proxy timeout is hit (up to 3 retries ≈ 6 min generation).
- **MLflow tracing** — every request traces the classifier decision, routing dispatch, user email, tier, depth, and model.
- **Configurable inference** — temperature, top-p, top-k, repeat penalty, system prompt, max tokens. UI also exposes Routing (Auto / Local only / Always escalate) and Depth (Auto / Off / On) overrides.

## Architecture

```
Browser
  │
  └── POST /api/v1/chat/completions  (SSE)
         │
         ├── OBO dependency: extract X-Forwarded-Access-Token, X-Forwarded-Email
         │
         ├── Classifier: Gemma with grammar-constrained JSON
         │     → { "tier": "local"|"escalate", "depth": "quick"|"deep", "reason": "..." }
         │
         └── Dispatch:
               ├── local + quick   → llama-cpp-python (Gemma 4 E4B, Q4_K_M from UC Volume)
               ├── local + deep    → llama-cpp-python with enable_thinking=True
               ├── escalate + quick→ OpenAI SDK → $DATABRICKS_HOST/serving-endpoints
               │                       (api_key = user OBO token)
               │                       AI Gateway applies: rate limits, guardrails, usage tracking
               └── escalate + deep → same as above with extra_body={"thinking": {...}}
                                       server normalizes reasoning stream to Gemma's framing
```

The Gemma weights are downloaded from a UC Volume on startup and memory-mapped from `/tmp`. Local inference runs on CPU with 4 threads. Escalated inference runs on Databricks-hosted GPU infrastructure through Model Serving, reached via the OpenAI-compatible `/serving-endpoints` base URL. SSE streaming delivers tokens to the browser in real-time regardless of tier.

### Why OBO Matters

When escalated queries are made with the app's service principal token, AI Gateway can only attribute usage, rate limits, and guardrails to the app as a whole. With OBO (the pattern this app uses), every escalation carries the end user's token, so:

- **Unity Catalog permissions** — the user must have `CAN QUERY` on the serving endpoint; the app SP doesn't need it.
- **Per-user rate limits** — AI Gateway enforces limits per user (configurable via `AiGatewayRateLimitKey.USER`).
- **Per-user cost attribution** — system tables and inference tables log the actual user identity.
- **Per-user guardrails** — PII detection, safety filters, and topic allowlists scope to the user's request.
- **Auditability** — inference tables show which user asked what, regulator-ready.

### Stream Resumption

Databricks Apps enforce a hard 120-second HTTP connection timeout. For long thinking-mode responses, the app implements a stream cache + resumption pattern (inspired by the `e2e-chatbot-app-next` template):

1. Backend caches all SSE chunks in memory (5-min TTL).
2. Client receives a `stream_id` at the start of each stream (named SSE event).
3. Client also receives a `routing` event with `{tier, depth, model, reason}` — shown as a badge on the message.
4. When the proxy kills the connection, the client transparently reconnects via `GET /api/v1/chat/stream/{stream_id}` with a cursor header.
5. Server replays missed chunks and continues forwarding live tokens.
6. Up to 3 resume attempts (~360s total generation capacity).

## Prerequisites

- A Databricks workspace with Unity Catalog enabled
- A UC Volume to store the model weights (~3 GB for Q4_K_M)
- A Databricks Model Serving endpoint for escalation (default: `databricks-claude-sonnet-4-6`)
- Databricks CLI configured and authenticated
- Node.js 18+ and Python 3.11+

## Setup

### 1. Clone and configure

```bash
git clone https://github.com/<your-org-or-user>/gemma-edge-app.git
cd gemma-edge-app
cp .env.example .env
```

Edit `.env` with your workspace-specific values, then update these files:

- **`databricks.yml`** — set `host` and `profile` to your workspace
- **`app.yaml`** — set `MODEL_VOLUME_PATH`, `MLFLOW_EXPERIMENT_NAME`, `MLFLOW_ARTIFACT_LOCATION`, and `SERVING_ENDPOINT` with your values

### 2. Download the model to a UC Volume

Create a UC Volume and run the download script on a Databricks cluster:

```sql
CREATE VOLUME IF NOT EXISTS <catalog>.<schema>.model_weights;
```

Then import and run the download notebook:

```bash
databricks workspace import scripts/download_model_to_volume.py \
  /Workspace/Users/<your-email>/gemma-edge/scripts/download_model_to_volume.py \
  --overwrite --language PYTHON
```

Edit `VOLUME_PATH` in the script to match your catalog/schema, then run it on a cluster. This downloads the ~3 GB GGUF from HuggingFace into your volume.

### 3. (Optional) Create MLflow artifacts volume

If your Databricks Apps environment has egress restrictions that block `storage.cloud.databricks.com`, create a UC Volume for MLflow trace artifacts:

```sql
CREATE VOLUME IF NOT EXISTS <catalog>.<schema>.mlflow_traces;
```

Grant the app's service principal access:

```bash
# Find the app service principal after first deploy
databricks apps get <app-name>

# Grant volume permissions
databricks grants update volume <catalog>.<schema>.mlflow_traces \
  --json '{"changes": [{"principal": "<service-principal-application-id>", "add": ["READ_VOLUME", "WRITE_VOLUME"]}]}'
```

Set `MLFLOW_ARTIFACT_LOCATION` in `app.yaml` to `dbfs:/Volumes/<catalog>/<schema>/mlflow_traces`.

### 4. Configure the escalation endpoint (AI Gateway)

The app calls `SERVING_ENDPOINT` (default `databricks-claude-sonnet-4-6`) for escalated queries. Any Foundation Model API endpoint works out of the box — no API keys needed, billing through Databricks.

**Grant users (not just the app SP) `CAN QUERY` on the endpoint.** Because the app uses OBO auth, each user's own identity hits the endpoint:

```bash
databricks serving-endpoints update-permissions databricks-claude-sonnet-4-6 \
  --json '{"access_control_list": [{"user_name": "alice@corp.com", "permission_level": "CAN_QUERY"}]}'
```

**Recommended AI Gateway configuration** (turn these on in the UI under the endpoint's AI Gateway tab, or via the REST API):

- **Usage tracking** — logs to UC system tables (`system.serving.endpoint_usage`), so you can attribute cost per user.
- **Rate limits** — set per-user QPM/TPM caps. With OBO, limits are enforced per *end user*, not per app SP.
- **Guardrails** — enable PII detection (block on input) and safety filter for audit compliance.
- **Inference tables** — write full request/response payloads to a UC table for regulator-ready audit trails.

### 5. Build the frontend

```bash
cd ui
npm install
npm run build
cd ..
```

### 6. Create and deploy the app

```bash
# Create the app (first time only)
databricks apps create gemma-edge --description "Gemma 4 E4B on CPU"

# Upload and deploy
databricks workspace import-dir . /Workspace/Users/<your-email>/gemma-edge-app \
  --overwrite \
  --exclude-dir .databricks,.venv,node_modules,.git,__pycache__

databricks apps deploy gemma-edge \
  --source-code-path /Workspace/Users/<your-email>/gemma-edge-app
```

First deploy takes a few minutes to install dependencies and download the model. Subsequent deploys are faster (~10s).

### 7. Local development

```bash
uv venv && source .venv/bin/activate
uv sync

# Point at your workspace so escalation fallback auth works (OBO headers aren't
# injected outside a deployed App — the gateway module falls back to SP auth).
export DATABRICKS_CONFIG_PROFILE=DEFAULT
export DATABRICKS_HOST=https://<your-workspace>.cloud.databricks.com
export SERVING_ENDPOINT=databricks-claude-sonnet-4-6

# Run backend (from project root)
uvicorn gemma_edge.app:app --host 0.0.0.0 --port 8000

# Run frontend dev server (separate terminal)
cd ui && npm run dev
```

The Vite dev server proxies `/api` requests to the backend at `localhost:8000`. In local dev the OBO token header is absent, so escalation calls use your Databricks profile / PAT. When deployed, the App gateway injects `X-Forwarded-Access-Token` on every request and that user token is used instead.

## Project Structure

```
gemma-edge-app/
├── app.yaml                  # Databricks App runtime config (command, env vars)
├── databricks.yml            # Databricks bundle config (workspace, targets)
├── pyproject.toml            # Python dependencies
├── gemma_edge/
│   ├── app.py                # FastAPI entrypoint, lifespan, MLflow config
│   ├── model.py              # Model loading from UC Volume, llama-cpp config
│   ├── stream_cache.py       # In-memory SSE chunk cache for stream resumption
│   ├── obo.py                # OBO auth dependency — extracts user token / email
│   ├── classifier.py         # Grammar-constrained routing classifier (Gemma)
│   ├── gateway.py            # OpenAI-compatible streaming to AI Gateway w/ OBO
│   └── routers/
│       └── chat.py           # Tiered dispatcher: classifier → local or gateway
├── scripts/
│   └── download_model_to_volume.py  # Notebook to download GGUF to UC Volume
└── ui/
    ├── src/
    │   ├── components/
    │   │   ├── ChatPage.tsx   # Main chat with stream resumption logic
    │   │   ├── ChatInput.tsx  # Input with stop button
    │   │   ├── MessageBubble.tsx  # Message display with thinking block
    │   │   └── SettingsPanel.tsx  # Inference settings sidebar
    │   └── ...
    └── ...
```

## API

### `POST /api/v1/chat/completions`

OpenAI-compatible chat completions endpoint. Supports `stream: true` for SSE streaming and two routing fields:

- `routing_mode`: `"auto"` (default) | `"local_only"` | `"always_escalate"` — override the classifier's tier choice.
- `depth_mode`: `"auto"` (default) | `"off"` | `"on"` — override the classifier's depth choice (thinking mode).

When streaming, the server emits two named events before regular chunks:

- `event: stream_id\ndata: {"stream_id": "..."}` — for resume coordination.
- `event: routing\ndata: {"tier", "depth", "reason", "model", "source"}` — for UI badge.

### `GET /api/v1/chat/stream/{stream_id}`

Stream resumption endpoint. Pass `X-Stream-Cursor: <n>` header to resume from chunk `n`. Returns cached + live SSE chunks.

### `GET /api/v1/models`

Lists both the local Gemma model and the configured AI Gateway serving endpoint.

### `GET /health`

Health check.

## Key Implementation Notes

- **OBO auth extraction**: `X-Forwarded-Access-Token` and `X-Forwarded-Email` are extracted per request via `gemma_edge.obo.get_user_auth`. When absent (local dev), the gateway module falls back to `WorkspaceClient()` default auth so the app is still runnable.

- **Grammar-constrained classifier**: `classifier.py` uses `LlamaGrammar.from_json_schema` to force valid JSON output with `tier ∈ {local, escalate}` and `depth ∈ {quick, deep}`. Runs at temperature 0.1 with max 128 tokens — typical latency 1-2s.

- **Claude thinking normalization**: Claude's extended thinking arrives as `delta.reasoning_content` in the OpenAI-compatible stream. The gateway module wraps the first reasoning token with `<|channel>thought\n` and emits `<channel|>` at the thinking→content transition, so the existing frontend thinking parser works unchanged for both tiers.

- **Thinking mode tokenization**: `llama-cpp-python`'s `create_chat_completion()` doesn't expose the template's `enable_thinking` variable. We use `Jinja2ChatFormatter` to render the prompt with `enable_thinking=True`, then tokenize with `special=True` to correctly encode `<|think|>` as a special token. Passing the string directly to `create_completion()` would tokenize with `special=False`, breaking thinking mode.

- **Duplicate BOS prevention**: The chat template renders `<bos>`, and `model.tokenize(special=True)` defaults to `add_bos=True`. We pass `add_bos=False` to avoid a duplicate BOS token that degrades response quality.

- **Thinking output format**: Both tiers wrap thinking content in `<|channel>thought\n...<channel|>` delimiters inline in the stream. Backend and frontend parse these to separate thinking from the visible response.
