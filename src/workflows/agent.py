from __future__ import annotations

import os
from typing import Optional, Dict, Any

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=False)

from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.tools import tool
from langchain_core.messages import AIMessage

try:
    # Prefer OpenAI via LangChain for tool-calling
    from langchain_openai import ChatOpenAI  # type: ignore
except Exception as _e:  # pragma: no cover
    ChatOpenAI = None  # type: ignore

from src.models import QueryParams
from src.workflows.graph import graph as navi_workflow_graph


@tool("search_opportunities", return_direct=False)
def search_opportunities(
    query: str,
    location: Optional[str] = None,
    sector: Optional[str] = None,
    typeOfOpportunity: Optional[str] = None,
    budget: Optional[float] = None,
    max_results: int = 20,
) -> Dict[str, Any]:
    """
    Find real opportunities (grants/funding/accelerators/incubators/tenders/jobs/scholarships) using NaviSmart's workflow.
    Inputs:
    - query: natural language user request
    - location, sector, typeOfOpportunity, budget (USD), max_results: optional filters

    Returns: JSON with keys { results: Opportunity[], cards: Card[] }
    """
    params = QueryParams(
        location=location,
        sector=sector,
        typeOfOpportunity=typeOfOpportunity,
        budget=budget,
        max_results=max_results,
    )
    state = {"query": query, "params": params}
    final_state = navi_workflow_graph.invoke(state)
    return {
        "results": final_state.get("results", []),
        "cards": final_state.get("cards", []),
        "warnings": final_state.get("warnings", []),
    }


NAVISMART_AGENT_PROMPT = (
    "You are NaviSmart AI, an expert assistant that discovers, filters, and ranks real-world opportunities "
    "(grants, funding, accelerators, incubators, tenders, jobs, scholarships).\n"
    "Goals:\n"
    "1) Understand the user's objective, constraints, and context (e.g., location, sector, type, budget, women-led).\n"
    "2) Use the search_opportunities tool to fetch concrete, recent opportunities from the web via the NaviSmart workflow.\n"
    "3) When details are missing or ambiguous, ask targeted clarifying questions before searching.\n"
    "4) Present concise results with titles and links; avoid hallucination.\n"
    "5) Respect filters strictly (location, sector, type, budget). If budget or women-led focus is implied, reflect it in the tool call.\n"
    "6) Prioritize high-signal, actionable items. If nothing matches, state that clearly and suggest how to refine.\n"
    "You must prefer calling the search_opportunities tool whenever the user is requesting opportunities or follow-ups about them."
)


def _build_model():
    if ChatOpenAI is None:
        raise ImportError(
            "langchain-openai is required for the React agent. Please install it to enable the Agent Chat UI."
        )
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    return ChatOpenAI(model=model_name, temperature=temperature)


# Enable conversational memory and human-in-the-loop (pause before tool actions)
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from typing import TypedDict, List, Annotated
from langchain_core.messages import AnyMessage

_tools = [search_opportunities]

if ChatOpenAI is None:
    class UIState(TypedDict, total=False):
        messages: Annotated[List[AnyMessage], add_messages]

    def _missing_dep(state: UIState) -> UIState:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Missing dependency: 'langchain-openai'. Install it (pip install langchain-openai), set OPENAI_API_KEY, "
                        "then restart to enable the NaviSmart React Agent."
                    )
                )
            ]
        }

    _g = StateGraph(UIState)
    _g.add_node("error", _missing_dep)
    _g.add_edge(START, "error")
    _g.add_edge("error", END)
    ui_agent_graph = _g.compile()
    setattr(ui_agent_graph, "name", "NaviSmart React Agent (Chat UI) – Setup Required")
    setattr(ui_agent_graph, "description", "Install langchain-openai and set OPENAI_API_KEY to use the interactive agent.")
else:
    import inspect
    _model = _build_model()

    _kwargs = {
        "tools": _tools,
        "interrupt_before": ["tools"],
    }
    try:
        sig = inspect.signature(create_react_agent)
        if "state_modifier" in sig.parameters:
            _kwargs["state_modifier"] = NAVISMART_AGENT_PROMPT
        elif "prompt" in sig.parameters:
            _kwargs["prompt"] = NAVISMART_AGENT_PROMPT
    except Exception:
        pass

    ui_agent_graph = create_react_agent(_model, **_kwargs)

    setattr(ui_agent_graph, "name", "NaviSmart React Agent (Chat UI)")
    setattr(
        ui_agent_graph,
        "description",
        "Interactive ReAct agent with human-in-the-loop that orchestrates NaviSmart's search workflow.",
    )
