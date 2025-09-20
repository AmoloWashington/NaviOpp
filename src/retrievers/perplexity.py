from __future__ import annotations

import os
import json
from typing import List

import httpx
from tenacity import retry, stop_after_attempt, wait_random_exponential

from src.models import Opportunity, QueryParams
from src.retrievers.base import BaseRetriever


PERPLEXITY_API_URL = "https://api.perplexity.ai/chat/completions"


SYSTEM_PROMPT = (
    "You extract opportunities from the web. Return a pure JSON object with a key 'opportunities' "
    "whose value is an array of items with fields: title, description, url, location, sector, typeOfOpportunity, budget. "
    "Use null when unknown. Do not include any non-JSON output."
)


class PerplexityRetriever(BaseRetriever):
    name = "perplexity"

    def __init__(self, api_key: str | None = None, timeout: float = 30.0, model: str = "llama-3.1-sonar-large-128k-online"):
        self.api_key = api_key or os.getenv("PERPLEXITY_API_KEY")
        self.timeout = timeout
        self.model = model

    def is_configured(self) -> bool:
        return bool(self.api_key)

    @retry(wait=wait_random_exponential(min=1, max=10), stop=stop_after_attempt(2))
    def search(self, query: str, params: QueryParams | None = None, *, max_results: int = 20) -> List[Opportunity]:
        if not self.is_configured():
            return []

        user_query = self._build_query(query, params)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_query},
            ],
            "temperature": 0.1,
        }

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(PERPLEXITY_API_URL, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()

        content = data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return []

        results = []
        for item in (parsed.get("opportunities") or [])[:max_results]:
            title = item.get("title") or "Untitled"
            desc = (item.get("description") or "").strip()
            url = item.get("url")
            if not url:
                continue
            results.append(
                Opportunity(
                    title=title,
                    description=desc,
                    url=url,  # type: ignore[arg-type]
                    location=item.get("location"),
                    sector=item.get("sector"),
                    typeOfOpportunity=item.get("typeOfOpportunity"),
                    budget=item.get("budget"),
                    source=self.name,
                )
            )
        return results

    def _build_query(self, query: str, params: QueryParams | None) -> str:
        details = []
        if params:
            if params.location:
                details.append(f"Location: {params.location}")
            if params.sector:
                details.append(f"Sector: {params.sector}")
            if params.typeOfOpportunity:
                details.append(f"Type: {params.typeOfOpportunity}")
            if params.budget is not None:
                details.append(f"Budget: {params.budget}")
        suffix = "\n" + "\n".join(details) if details else ""
        return f"Find recent, concrete opportunities matching this query and return JSON only: {query}{suffix}"
