# AI Research Assistant

An agentic research assistant that turns a natural-language research prompt into a structured, source-backed report. The backend is built with **FastAPI** and **LangGraph**, uses **Tavily** for web search, and supports multiple LLM providers with automatic fallback.

## Live demo

Try the deployed application: [AI Research Assistant](https://ai-research-assistant-one-red.vercel.app/)

## What it does

1. Accepts a research prompt through the FastAPI research endpoint.
2. Plans search queries with the query-planning agent.
3. Retrieves web results using Tavily.
4. Cleans and deduplicates results.
5. Synthesizes source-backed findings with an LLM.
6. Validates findings with Pydantic models and requires each accepted finding to include at least one source.
7. Checks result quality and can retry the research plan within a bounded retry limit.
8. Builds a structured research report and streams pipeline progress to the client using Server-Sent Events (SSE).

> **Implementation note:** The graph's `analyze` node is currently a pass-through placeholder. The remaining documented plan, search, process, summarize, validate, quality-check, and report stages are wired into the research graph. Actual provider calls require valid API keys in the local environment.

## Technology stack

- **Backend API:** Python, FastAPI, Uvicorn
- **Agent orchestration:** LangGraph
- **Web search:** Tavily
- **LLM providers:** Google Gemini, NVIDIA NIM, Groq
- **Validation and settings:** Pydantic, pydantic-settings
- **HTTP client:** HTTPX

## Architecture

```text
Client
  |
  | POST /api/research
  v
FastAPI (Server-Sent Events)
  |
  v
LangGraph research workflow
  |
  +--> analyze       (placeholder pass-through)
  +--> plan          (QueryPlanner / LLM)
  +--> search        (TavilySearchService)
  +--> process       (clean + deduplicate results)
  +--> summarize     (source-backed findings / LLM)
  +--> validate      (Pydantic + source requirement)
  +--> quality_check (bounded retry decision)
  +--> report        (ResearchReport generation)
  |
  v
SSE progress events + final_report event
```

### LLM provider fallback

The LLM manager tries providers in this order for each independent request:

1. Google Gemini (primary)
2. NVIDIA NIM (fallback 1)
3. Groq (fallback 2)

Provider errors are normalized into application-level error types. A fallback used for one request does not change the primary provider for the next request.

## API

### Health check

```http
GET /api/health
```

### Run research

```http
POST /api/research
Content-Type: application/json
```

Example request:

```json
{
  "prompt": "Research recent developments in retrieval-augmented generation"
}
```

The endpoint responds as an SSE stream. It emits `progress` events as graph nodes complete, followed by a `final_report` event containing the report (when generated) and any collected errors. An `error` event is emitted if an unexpected pipeline exception occurs.

The request also supports optional per-request `custom_api_keys` for Gemini, NVIDIA, and Groq. These overrides are used for that request only and are not persisted server-side. Tavily uses the application's configured key.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/pragin6132/ai-research-assistant.git
cd ai-research-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows PowerShell
.\\venv\\Scripts\\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example file:

```bash
# macOS / Linux
cp .env.example .env

# Windows PowerShell
Copy-Item .env.example .env
```

Add your own API credentials to the local `.env` file. The application configuration includes:

- `GEMINI_API_KEY`
- `NVIDIA_API_KEY`
- `GROQ_API_KEY`
- `TAVILY_API_KEY`

Keep real credentials private. Never commit your `.env` file or paste API keys into issues or pull requests.

### 5. Start the backend

```bash
cd backend
uvicorn main:app --reload
```

The API runs locally at `http://127.0.0.1:8000`.

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health endpoint: `http://127.0.0.1:8000/api/health`

## Configuration

The example environment file also contains settings for:

- Tavily maximum result count and search depth
- LLM temperature
- Model names for Gemini, NVIDIA, and Groq
- Optional Pixazo image-generation configuration

Use the names and defaults in `.env.example` as the source of truth for your local setup.

## Project structure

```text
ai-research-assistant/
├── backend/
│   ├── app/
│   │   ├── agents/       # Query planning, summarization, report generation
│   │   ├── api/          # Health, research, and image API routes
│   │   ├── core/         # Settings and shared configuration
│   │   ├── graph/        # LangGraph workflow and research state
│   │   ├── schemas/      # Pydantic data models
│   │   └── services/     # Tavily and LLM provider integrations
│   └── main.py           # FastAPI application entry point
├── frontend/             # Frontend project files
├── tests/                # Automated tests
├── .env.example          # Environment variable template
├── requirements.txt
└── README.md
```

## Security

- Store credentials only in your local environment.
- Do not commit `.env` or real API keys.
- Per-request LLM key overrides are not persisted by the backend.
- Custom LLM key values are redacted from pipeline error messages before they are logged or returned.

## Project status

The backend research workflow is implemented with a pass-through `analyze` node. The project includes FastAPI endpoints, LangGraph orchestration, Tavily search integration, LLM provider fallback, structured finding validation, bounded quality retries, report generation, and SSE progress streaming. Refer to the repository code and tests for the current implementation details.
