from __future__ import annotations

import os
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from src.models import SearchInput, SearchOutput, Opportunity
from src.workflows.graph import graph

load_dotenv()

app = FastAPI(title="NaviSmart Opportunity Search API")


class HealthResponse(BaseModel):
    status: str


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/api/search", response_model=SearchOutput)
async def search(payload: SearchInput) -> SearchOutput:
    if not payload or not payload.query:
        raise HTTPException(status_code=400, detail="Missing query")

    initial_state: Dict[str, Any] = {
        "query": payload.query,
        "params": payload.params or None,
    }

    # Run the graph
    final_state = graph.invoke(initial_state)

    results = [Opportunity(**r) if not isinstance(r, Opportunity) else r for r in final_state.get("results", [])]
    cards = final_state.get("cards", [])

    return SearchOutput(results=results, cards=cards)
