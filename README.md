# Aura

Aura is a self-hosted Python LLM inference backend that serves **quantized Qwen2.5-1.5B-Instruct** over low-latency REST APIs to a live browser client.

It is built with **FastAPI**, uses **structured prompting** and **server-side conversation context management**, and returns **schema-checked API responses**. The backend is designed to run on cloud GPUs and be exposed reliably through a **Cloudflare Tunnel**.

![Aura](https://img.shields.io/badge/model-Qwen2.5--1.5B--Instruct-7A5C44) ![FastAPI](https://img.shields.io/badge/backend-FastAPI-1F7A64) ![Python](https://img.shields.io/badge/python-3.11+-3776AB)

## What it does

- **Quantized LLM inference** — loads `Qwen/Qwen2.5-1.5B-Instruct` with 4-bit NF4 quantization (bitsandbytes) for efficient GPU inference.
- **Low-latency REST API** — FastAPI endpoints for chat completions with validated request/response schemas.
- **Structured prompting** — a dedicated prompting layer that normalizes system/user/assistant turns and applies a consistent system prompt.
- **Conversation context management** — server-side session memory with turn limits and TTL, so multi-turn chats stay coherent.
- **Live browser client** — a polished web UI (`frontend/`) that connects to the backend, streams responses over SSE, and manages chat sessions.
- **Cloudflare Tunnel ready** — includes a Docker Compose profile and example `cloudflared` config for secure public exposure without opening inbound ports.

## Project structure

```text
Aura/
├── backend/
│   ├── app/
│   │   ├── main.py            # FastAPI app, CORS, error handling, startup
│   │   ├── config.py          # Pydantic settings (model, quantization, limits)
│   │   ├── models.py          # Schema-checked request/response models
│   │   ├── inference.py       # Quantized model loading + generation (4-bit NF4)
│   │   ├── prompting.py       # Structured prompt normalization/template rendering
│   │   ├── conversation.py    # Session-based conversation context store
│   │   └── routers/
│   │       ├── chat.py        # /api/v1/chat, /api/v1/chat/stream, session reset
│   │       └── health.py      # /health
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/
│   ├── index.html             # Live browser chat client
│   ├── styles.css
│   └── app.js
├── cloudflared/
│   └── config.yml.example     # Cloudflare Tunnel example config
├── scripts/
│   ├── run_dev.sh
│   └── smoke_test.py
├── docker-compose.yml
├── vercel.json                # Demo deployment (frontend + demo-mode API)
└── README.md
```

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health/status (model loaded, device, quantization, demo mode) |
| `POST` | `/api/v1/chat` | Generate a chat completion (schema-checked JSON response) |
| `POST` | `/api/v1/chat/stream` | Stream a chat completion over SSE (`meta`, `token`, `done` events) |
| `POST` | `/api/v1/session/reset` | Clear server-side conversation context for a session |

### Example request

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "demo-1",
    "messages": [
      {"role": "user", "content": "Explain quantized inference in one paragraph."}
    ],
    "max_new_tokens": 256,
    "temperature": 0.7
  }'
```

### Example response (shape)

```json
{
  "id": "aura-...",
  "object": "chat.completion",
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "created": 1760000000,
  "message": { "role": "assistant", "content": "..." },
  "usage": { "prompt_tokens": 42, "completion_tokens": 96, "total_tokens": 138 },
  "session_id": "demo-1",
  "finish_reason": "stop"
}
```

## Run locally (GPU)

### 1) Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

cp .env.example .env
# edit .env if needed (MODEL_ID, QUANTIZATION, etc.)

python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The backend loads `Qwen/Qwen2.5-1.5B-Instruct` and applies 4-bit NF4 quantization by default (`QUANTIZATION=4bit`).

### 2) Frontend

Serve the `frontend/` folder (any static server works). Example:

```bash
cd frontend
python -m http.server 3000
```

Open `http://localhost:3000`, set the backend URL to `http://localhost:8000`, and chat.

> Tip: you can also open the backend root (`http://localhost:8000/`) — the FastAPI app serves the frontend automatically when the `frontend/` directory is present.

## Run locally without a GPU (demo mode)

Demo mode runs the full API (validation, prompting, session management, SSE streaming) but skips model loading and returns mock responses. Useful for UI development.

```bash
cd backend
pip install -r requirements.txt
AURA_DEMO_MODE=true python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Docker (GPU)

```bash
# from repo root
docker compose up --build
```

This starts the FastAPI backend on port `8000` with GPU access (`nvidia` runtime) and persists the Hugging Face model cache in a Docker volume.

## Cloudflare Tunnel deployment

1. Run the backend on your GPU machine (Docker or directly).
2. Create a Cloudflare Tunnel:
   ```bash
   cloudflared tunnel create aura
   ```
3. Configure the tunnel using `cloudflared/config.yml.example` as a template.
4. Run the tunnel:
   ```bash
   cloudflared tunnel run aura
   ```
   Or use the Docker Compose profile (set `TUNNEL_TOKEN`):
   ```bash
   TUNNEL_TOKEN=... docker compose --profile tunnel up --build
   ```

This exposes the backend over HTTPS without opening inbound firewall ports.

## Configuration

Key environment variables (see `backend/.env.example`):

| Variable | Default | Description |
|---|---|---|
| `MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face model id |
| `QUANTIZATION` | `4bit` | `4bit` (NF4), `8bit`, or `none` |
| `DEVICE` | `auto` | `auto`, `cuda`, `cpu` |
| `MAX_HISTORY_TURNS` | `20` | Conversation turns kept per session |
| `SESSION_TTL_SECONDS` | `21600` | Session expiry (seconds) |
| `CORS_ORIGINS` | `*` | Allowed CORS origins (comma-separated) |
| `AURA_DEMO_MODE` | `false` | Skip model load and return mock responses |

## Notes

- The Vercel deployment in this repo runs the API in **demo mode** (no GPU) so the browser client has a live public URL. For real inference, deploy the backend on a GPU machine using the Docker/GPU instructions above and point the frontend at it.
- The inference layer is intentionally modular: swap `backend/app/inference.py` to use a different model or runtime (vLLM, llama.cpp, etc.) without changing the API contract.

## License

MIT
