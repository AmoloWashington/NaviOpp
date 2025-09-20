from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, HttpUrl, Field


class QueryParams(BaseModel):
    location: Optional[str] = None
    sector: Optional[str] = None
    typeOfOpportunity: Optional[str] = None  # e.g., grant, accelerator, incubator, tender, job
    budget: Optional[float] = None
    max_results: int = Field(default=20, ge=1, le=100)


class SearchInput(BaseModel):
    query: str
    params: Optional[QueryParams] = None


class Opportunity(BaseModel):
    title: str
    description: str
    url: HttpUrl
    location: Optional[str] = None
    sector: Optional[str] = None
    typeOfOpportunity: Optional[str] = None
    budget: Optional[float] = None
    score: Optional[float] = None
    source: Optional[str] = None


class SearchOutput(BaseModel):
    results: List[Opportunity]
    cards: List[dict]
