from __future__ import annotations

import json
import os
import re
from typing import Dict, TypedDict, Optional, List, Annotated

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage, HumanMessage, AIMessage, SystemMessage

from src.models import QueryParams, Opportunity
from src.retrievers.tavily import TavilyRetriever
from src.retrievers.perplexity import PerplexityRetriever
from src.utils.clean_rank import rank_opportunities, to_cards
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=False)


class OpportunityState(TypedDict, total=False):
    query: str
    params: QueryParams
    raw_results: List[Opportunity]
    results: List[Opportunity]
    cards: List[dict]
    warnings: List[str]


def parse_input(state: OpportunityState) -> OpportunityState:
    query = state.get("query", "").strip()
    params = state.get("params") or QueryParams()

    text = query.lower()

    loc_match = re.search(r"\bin\s+([a-zA-Z][a-zA-Z\s\-]+)", text)
    if loc_match and not params.location:
        params.location = loc_match.group(1).strip().title()

    sectors = [
        "agritech", "agriculture", "fintech", "healthtech", "edtech",
        "climate", "energy", "cleantech", "logistics", "ai", "ml",
        "manufacturing", "retail", "sme", "startup",
    ]
    for s in sectors:
        if s in text and not params.sector:
            params.sector = s.title()
            break

    types = [
        "grant", "grants", "accelerator", "incubator", "funding", "investment",
        "tender", "opportunity", "scholarship", "fellowship", "job", "competition",
    ]
    for t in types:
        if t in text and not params.typeOfOpportunity:
            params.typeOfOpportunity = ("Grant" if "grant" in t else t.title())
            break

    budget_match = re.search(r"\$?\b(\d{2,6})(?:k)?\b", text)
    if budget_match and params.budget is None:
        try:
            val = float(budget_match.group(1))
            if re.search(r"\bk\b", text):
                val *= 1000
            params.budget = val
        except ValueError:
            pass

    state["params"] = params
    return state


def retrieve(state: OpportunityState) -> OpportunityState:
    params = state.get("params") or QueryParams()
    query = state.get("query", "")
    warnings: List[str] = state.get("warnings", [])

    retrievers = []
    tav = TavilyRetriever()
    if tav.is_configured():
        retrievers.append(tav)
    else:
        warnings.append("Tavily is not configured; set TAVILY_API_KEY for best results.")

    px = PerplexityRetriever()
    if px.is_configured():
        retrievers.append(px)
    else:
        warnings.append("Perplexity is not configured; set PERPLEXITY_API_KEY to enable it (optional). Using OpenAI for interpretation if available.")

    raw: List[Opportunity] = []
    for r in retrievers:
        try:
            raw.extend(r.search(query, params, max_results=params.max_results))
        except Exception as e:
            warnings.append(f"Retriever {r.name} failed: {e}")

    state["raw_results"] = raw
    state["warnings"] = warnings
    return state


def normalize_and_rank(state: OpportunityState) -> OpportunityState:
    params = state.get("params") or QueryParams()
    query = state.get("query", "")
    raw = state.get("raw_results") or []

    ranked = rank_opportunities(raw, query, params)
    state["results"] = ranked
    state["cards"] = to_cards(ranked)
    return state


# Build the structured workflow graph (kept for Studio "Graph" mode)
_builder = StateGraph(OpportunityState)
_builder.add_node("parse_input", parse_input)
_builder.add_node("retrieve", retrieve)
_builder.add_node("normalize_and_rank", normalize_and_rank)

_builder.add_edge(START, "parse_input")
_builder.add_edge("parse_input", "retrieve")
_builder.add_edge("retrieve", "normalize_and_rank")
_builder.add_edge("normalize_and_rank", END)

graph = _builder.compile()
setattr(graph, "name", "NaviSmart Opportunity Search")
setattr(graph, "description", "Natural language to structured opportunity search with retrieval and ranking.")


# -------- Agent with memory for multi-turn chat (Studio "Chat" tab) ---------
class ChatState(TypedDict, total=False):
    messages: Annotated[List[AnyMessage], add_messages]
    params: QueryParams
    women_led_only: bool
    raw_results: List[Opportunity]
    results: List[Opportunity]
    cards: List[dict]
    warnings: List[str]
    route: str
    need_clarification: bool


def _msg_role(m) -> Optional[str]:
    try:
        if isinstance(m, dict):
            return m.get("role")
        if isinstance(m, HumanMessage):
            return "user"
        if isinstance(m, AIMessage):
            return "assistant"
        if isinstance(m, SystemMessage):
            return "system"
        t = getattr(m, "type", None)
        if t == "human":
            return "user"
        if t == "ai":
            return "assistant"
        if t == "system":
            return "system"
    except Exception:
        return None
    return None


def _msg_content(m) -> str:
    if isinstance(m, dict):
        return str(m.get("content", ""))
    c = getattr(m, "content", "")
    return c if isinstance(c, str) else str(c)


def _last_user_text(messages: List) -> str:
    for m in reversed(messages or []):
        if _msg_role(m) == "user":
            return _msg_content(m)
    return ""


def _merge_params(existing: QueryParams | None, updates: Dict) -> QueryParams:
    p = (existing or QueryParams()).model_copy()
    for k in ["location", "sector", "typeOfOpportunity", "budget", "max_results"]:
        if k in updates and updates[k] is not None:
            setattr(p, k, updates[k])
    return p


def _interpret_with_openai(user_text: str) -> Dict:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {}
    try:
        from openai import OpenAI
    except Exception:
        return {}
    client = OpenAI(api_key=api_key)
    sys = (
        "You extract filters for opportunity search. Return JSON with keys: "
        "location (string|null), sector (string|null), typeOfOpportunity (string|null), "
        "budget (number|null), women_led_only (bool|null), max_results (number|null). "
        "Budget is numeric USD; interpret '50k' as 50000."
    )
    msgs = [
        {"role": "system", "content": sys},
        {"role": "user", "content": user_text},
    ]
    try:
        resp = client.chat.completions.create(
            model="gpt-4.1",
            messages=msgs,
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = resp.choices[0].message.content or "{}"
        return json.loads(content)
    except Exception:
        return {}


def agent_plan(state: ChatState) -> ChatState:
    last_user = _last_user_text(state.get("messages", []))

    # Simple intent detection for greetings/smalltalk
    text = last_user.strip().lower()
    greetings = ["hi", "hello", "hey", "good morning", "good evening", "good afternoon"]
    if any(text == g or text.startswith(g + " ") for g in greetings) or len(text.split()) < 2:
        return {
            "route": "smalltalk",
            "need_clarification": True,
            "messages": [SystemMessage(content="Say what opportunities you want and I’ll search. For example: 'Find agritech grants in Kenya under 50k'.")],
        }

    extracted = _interpret_with_openai(last_user)
    # Heuristic fallback enrich
    tmp: OpportunityState = {"query": last_user, "params": state.get("params") or QueryParams()}
    tmp = parse_input(tmp)

    merged = _merge_params(tmp.get("params"), extracted)
    women_led_only = bool(extracted.get("women_led_only") or False)

    domain_keywords = ["grant", "fund", "opportunit", "accelerator", "incubator", "tender", "scholar", "fellowship", "program"]
    need_clarification = not any(k in text for k in domain_keywords)

    out: ChatState = {
        "params": merged,
        "women_led_only": women_led_only,
        "route": "run",
        "need_clarification": need_clarification,
        "messages": [SystemMessage(content="Parameters updated. Running search with current conversation context.")],
    }
    return out


def agent_run_workflow(state: ChatState) -> ChatState:
    # Build sub-state for existing workflow
    last_user = _last_user_text(state.get("messages", []))

    wf_state: OpportunityState = {
        "query": last_user,
        "params": state.get("params") or QueryParams(),
        "warnings": state.get("warnings", []),
    }
    wf_state = parse_input(wf_state)
    wf_state = retrieve(wf_state)
    wf_state = normalize_and_rank(wf_state)

    results = wf_state.get("results", [])
    if state.get("women_led_only"):
        filtered: List[Opportunity] = []
        for it in results:
            text = f"{it.title} {it.description}"
            tl = text.lower()
            if any(k in tl for k in ["women", "woman", "female", "women-led", "women owned", "women-owned"]):
                filtered.append(it)
        results = filtered

    cards = to_cards(results)
    out = ChatState(
        results=results,
        cards=cards,
        warnings=wf_state.get("warnings", []),
        messages=[AIMessage(content=json.dumps({
            "summary": f"Found {len(results)} opportunities.",
            "top": cards[:5],
        }, ensure_ascii=False))],
    )
    return out


def agent_reply(state: ChatState) -> ChatState:
    if state.get("route") == "smalltalk":
        prompt = "Tell me what kind of opportunities to find (e.g., 'climate grants in Lagos under 20k')."
        return {"messages": [AIMessage(content=prompt)]}
    # Provide a natural-language response summarizing results
    top = state.get("cards", [])[:3]
    lines = []
    for c in top:
        subtitle = f" — {c['subtitle']}" if c.get("subtitle") else ""
        lines.append(f"• {c['title']}{subtitle} → {c['url']}")
    text = "Here are matching opportunities:\n" + ("\n".join(lines) if lines else "No results matched your filters.")
    return {"messages": [AIMessage(content=text)]}


# Agent graph assembly
_a = StateGraph(ChatState)
_a.add_node("plan", agent_plan)
_a.add_node("run", agent_run_workflow)
_a.add_node("smalltalk", lambda s: s)  # pass-through for greetings/clarification
_a.add_node("reply", agent_reply)

_a.add_edge(START, "plan")

# Conditional route: run workflow vs smalltalk
from typing import Literal

def _route(state: ChatState) -> Literal["run", "smalltalk"]:
    return "run" if state.get("route") == "run" else "smalltalk"

_a.add_conditional_edges("plan", _route, {"run": "run", "smalltalk": "smalltalk"})

_a.add_edge("run", "reply")
_a.add_edge("smalltalk", "reply")
_a.add_edge("reply", END)

agent_graph = _a.compile()
setattr(agent_graph, "name", "NaviSmart Agent Chat")
setattr(agent_graph, "description", "Multi-turn agent that orchestrates the NaviSmart workflow with memory.")
