# NaviSmart AI – Automated Opportunity Search (LangGraph UI)

NaviSmart AI is an interactive, visual workflow that turns a natural-language query (e.g., “funding opportunities in Kenya for agritech startups”) into structured parameters, queries external sources (Tavily, Perplexity, etc.), filters/cleans/ranks results, and displays them as interactive cards in the LangGraph UI.

The LangGraph UI lets you:
- Inspect inputs/outputs at every node
- Re-run the workflow with modified parameters
- Click result cards for full details and source links
- Extend/modify nodes visually and through code

---

## Why LangGraph UI
LangGraph provides a robust graph-first abstraction for multi-step AI workflows. The LangGraph UI (aka “Studio”) makes the workflow tangible and debuggable:
- Visual graph: see nodes and edges, with step-by-step execution
- Introspection: inspect state as it flows through nodes
- Interactivity: tweak parameters and re-run
- Extensibility: add/replace nodes to incorporate new APIs or logic

---

## Features
- Natural language → structured fields (location, sector, typeOfOpportunity, budget)
- External retrieval:
  - Tavily Search API (fast web results)
  - Perplexity API (LLM-backed opportunity extraction; optional)
- Normalization and cleaning to a common Opportunity schema
- Ranking based on signal matching (query terms, location, sector, type, budget)
- Result cards with title, description, location, sector, budget, score, and source link

---

## Project Structure
```
.
├─ backend/
│  └─ app.py                 # FastAPI backend to run the workflow via REST
├─ src/
│  ├─ models.py              # Pydantic models (Opportunity, QueryParams, etc.)
│  ├─ utils/
│  │  └─ clean_rank.py       # Cleaning, normalization, and ranking utilities
│  ├─ retrievers/
│  │  ├─ base.py             # Retriever interface
│  │  ├─ tavily.py           # Tavily retriever
│  │  └─ perplexity.py       # Perplexity (optional) retriever
│  └─ workflows/
│     ├─ graph.py            # LangGraph workflow definition (exported as `graph`)
│     └─ navi_smart_opportunity_workflow.langgraph.json # Importable workflow manifest
├─ .env.example              # API key placeholders
├─ requirements.txt          # Python dependencies
└─ README.md
```

---

## Prerequisites
- Python 3.10+
- API keys (optional but recommended):
  - TAVILY_API_KEY
  - PERPLEXITY_API_KEY (optional)

Copy .env.example to .env and fill in your keys.

---

## Installation
1) Create and activate a virtual environment
- macOS/Linux
```
python3 -m venv .venv
source ./.venv/bin/activate
```
- Windows (PowerShell)
```
python -m venv .venv
./.venv/Scripts/Activate.ps1
```

2) Install dependencies
```
pip install -r requirements.txt
```

3) Set environment variables
- Create a .env file from .env.example and populate your keys

---

## Running the LangGraph UI (Studio)
There are two ways to open the graph in the UI:

A) Auto-detection (simplest)
```
langgraph dev
```
- The tool will scan for exported graphs. This project exports a variable named `graph` in `src/workflows/graph.py`.
- When the UI opens, choose/run the `NaviSmart Opportunity Search` graph.

B) Explicit path
```
langgraph dev --config src/workflows/navi_smart_opportunity_workflow.langgraph.json
```
- This tells LangGraph UI exactly which module:variable to load.

The UI will open in your browser. You can:
- Enter a natural-language query in the graph input
- Inspect node inputs/outputs during execution
- Re-run with modified parameters

---

## Running the REST API (optional)
Run the FastAPI server if you want programmatic access:
```
uvicorn backend.app:app --reload --port 8000
```
- POST /api/search accepts a body with `query` and optional `filters`
- Returns normalized and ranked opportunities

---

## How to Use the Workflow in the UI
1) Launch the UI: `langgraph dev` (or the explicit module command above)
2) Select the `NaviSmart Opportunity Search` graph
3) Provide an input like:
```
{
  "query": "funding opportunities in Kenya for agritech startups",
  "params": { "max_results": 20 }
}
```
4) Run the graph. Inspect each node’s input/output. The final state contains `results` and `cards` (the latter formatted for the UI).

---

## Example Queries
- “funding opportunities in Kenya for agritech startups”
- “grants for women-led SMEs in East Africa under $50k”
- “incubators and accelerators for fintech in Lagos”

### Sample Output (truncated)
```
{
  "results": [
    {
      "title": "Kenya Agritech Seed Fund 2025",
      "description": "Seed funding program for early-stage agritech startups in Kenya...",
      "url": "https://example.org/kenya-agritech-seed-fund",
      "location": "Kenya",
      "sector": "Agritech",
      "typeOfOpportunity": "Grant",
      "budget": 50000,
      "score": 0.87,
      "source": "tavily"
    }
  ],
  "cards": [
    {
      "title": "Kenya Agritech Seed Fund 2025",
      "subtitle": "Grant • Kenya • Budget: 50000",
      "description": "Seed funding program for early-stage agritech startups in Kenya...",
      "url": "https://example.org/kenya-agritech-seed-fund",
      "source": "tavily",
      "score": 0.87
    }
  ]
}
```

---

## Extending the Workflow (add a new API)
1) Create a new retriever in `src/retrievers/` implementing `BaseRetriever` (see `base.py`)
2) Normalize to the `Opportunity` model
3) Register it in `src/workflows/graph.py` where retrievers are assembled
4) Optionally add a dedicated node (e.g., `call_my_api`) and connect it in the graph
5) Re-run `langgraph dev` and test in the UI

---

## Environment Variables (.env)
See `.env.example` for all variables. Key variables:
- TAVILY_API_KEY: required for Tavily results
- PERPLEXITY_API_KEY: optional; enables Perplexity-based extraction

---

## Notes on Ranking
The ranker considers:
- Text relevance to the query
- Location match (country/region keywords)
- Sector/industry keywords
- Opportunity type (grant, accelerator, incubator, tender, job, etc.)
- Budget proximity if present

Weights and heuristics are adjustable in `src/utils/clean_rank.py`.

---

## Testing & Validation
- Use the UI to visually validate each step’s state
- Try multiple queries and vary parameters
- Confirm sources and links are valid and clickable in the final output

---

## License
MIT
