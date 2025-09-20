from __future__ import annotations

import math
import re
from typing import Iterable, List

from bs4 import BeautifulSoup

from src.models import Opportunity, QueryParams


_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def keyword_overlap_score(text: str, keywords: Iterable[str]) -> float:
    if not text:
        return 0.0
    text_tokens = set(w.lower() for w in _WORD_RE.findall(text))
    kw_tokens = set(w.lower() for kw in keywords for w in _WORD_RE.findall(kw))
    if not kw_tokens:
        return 0.0
    overlap = len(text_tokens & kw_tokens)
    return overlap / math.sqrt(len(text_tokens) + 1)


def rank_opportunities(items: List[Opportunity], query: str, params: QueryParams | None) -> List[Opportunity]:
    q_keywords = [query]
    if params:
        if params.location:
            q_keywords.append(params.location)
        if params.sector:
            q_keywords.append(params.sector)
        if params.typeOfOpportunity:
            q_keywords.append(params.typeOfOpportunity)
        if params.budget is not None:
            q_keywords.append(str(int(params.budget)))

    ranked: List[Opportunity] = []
    for it in items:
        text = f"{it.title} {it.description} {it.location or ''} {it.sector or ''} {it.typeOfOpportunity or ''}"
        text = clean_text(text)
        score = 0.0
        score += 1.5 * keyword_overlap_score(text, q_keywords)

        # Heuristics
        if params and params.location and (params.location.lower() in text.lower()):
            score += 0.4
        if params and params.sector and (params.sector.lower() in text.lower()):
            score += 0.3
        if params and params.typeOfOpportunity and (params.typeOfOpportunity.lower() in text.lower()):
            score += 0.3
        if params and params.budget is not None and it.budget is not None:
            delta = abs(it.budget - params.budget)
            # closer is better; within 20% add small boost
            if params.budget > 0:
                if delta / params.budget <= 0.2:
                    score += 0.2

        it.score = round(score, 4)
        ranked.append(it)

    ranked.sort(key=lambda x: (x.score or 0), reverse=True)
    return ranked


def to_cards(items: List[Opportunity]) -> List[dict]:
    cards = []
    for it in items:
        subtitle_parts = []
        if it.typeOfOpportunity:
            subtitle_parts.append(it.typeOfOpportunity)
        if it.location:
            subtitle_parts.append(it.location)
        if it.budget is not None:
            subtitle_parts.append(f"Budget: {int(it.budget)}")
        subtitle = " • ".join(subtitle_parts) if subtitle_parts else None
        cards.append(
            {
                "title": it.title,
                "subtitle": subtitle,
                "description": (it.description or "").strip(),
                "url": str(it.url),
                "source": it.source,
                "score": it.score,
            }
        )
    return cards
