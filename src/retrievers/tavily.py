from __future__ import annotations

import os
from typing import List

import httpx
from tenacity import retry, stop_after_attempt, wait_random_exponential

from src.models import Opportunity, QueryParams
from src.retrievers.base import BaseRetriever


TAVILY_API_URL = "https://api.tavily.com/search"


class TavilyRetriever(BaseRetriever):
    name = "tavily"

    def __init__(self, api_key: str | None = None, timeout: float = 20.0):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.api_key)

    @retry(wait=wait_random_exponential(min=1, max=10), stop=stop_after_attempt(3))
    def search(self, query: str, params: QueryParams | None = None, *, max_results: int = 20) -> List[Opportunity]:
        if not self.is_configured():
            return []

        payload = {
            "api_key": self.api_key,
            "query": self._build_query(query, params),
            "search_depth": "advanced",
            "include_answer": False,
            "max_results": max(1, min(max_results, 25)),
        }

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(TAVILY_API_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()

        results = []
        for item in data.get("results", [])[:max_results]:
            title = item.get("title") or item.get("url") or "Untitled"
            content = item.get("content") or item.get("snippet") or ""
            url = item.get("url")
            if not url:
                continue
            results.append(
                Opportunity(
                    title=title,
                    description=content.strip(),
                    url=url,  # type: ignore[arg-type]
                    location=params.location if params else None,
                    sector=params.sector if params else None,
                    typeOfOpportunity=params.typeOfOpportunity if params else None,
                    budget=params.budget if params else None,
                    source=self.name,
                )
            )
        return results

    def _build_query(self, query: str, params: QueryParams | None) -> str:
        parts = [query]
        if params:
            if params.location:
                parts.append(f"location:{params.location}")
            if params.sector:
                parts.append(f"sector:{params.sector}")
            if params.typeOfOpportunity:
                parts.append(f"type:{params.typeOfOpportunity}")
            if params.budget is not None:
                parts.append(f"budget<={int(params.budget)}")
        return " ".join(parts)
