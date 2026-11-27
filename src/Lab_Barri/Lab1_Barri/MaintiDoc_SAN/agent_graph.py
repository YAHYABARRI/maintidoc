"""Orchestration LangGraph contrôlée de MaintiDoc."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any, Literal, TypedDict

from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph

from mcp_tools import call_mcp_tool, record_trace
from qdrant_store import upsert_image_index, upsert_text_index
from retrieval import hybrid_search, select_evidence, validate_citations

MAX_SEARCH_ATTEMPTS = 2
MAX_GRAPH_STEPS = 16


class MaintiDocState(TypedDict, total=False):
    question: str
    visual_query: str
    equipment_id: str
    document: str
    digest: str
    text_records: list[dict]
    table_records: list[dict]
    image_records: list[dict]
    ocr_records: list[dict]
    max_images: int
    top_pages: int
    model_name: str
    num_ctx: int
    num_predict: int
    run_generation: bool
    search_attempts: int
    max_search_attempts: int
    analysis: dict
    text_hits: list[dict]
    image_hits: list[dict]
    merged: list[dict]
    evidence: list[dict]
    selected_images: list[dict]
    evidence_sufficient: bool
    message: str
    raw_response: str
    response: dict
    accepted_citations: list[dict]
    rejected_citations: list[Any]
    status: str
    error: str
    mcp_history: dict
    mcp_open_tickets: dict
    mcp_trace: list[dict]
    ticket_action: Literal["prepare", "create"]
    ticket_request: dict
    ticket_approval: bool
    ticket_result: dict
    ticket_status: str


def analyze_question(state: MaintiDocState) -> dict:
    question = state.get("question", "").strip()
    if len(question) < 12 or len(question.split()) < 3:
        return {
            "analysis": {"ambiguous": True},
            "status": "needs_clarification",
            "message": "Précisez le composant, le voyant ou le symptôme recherché.",
        }
    return {"analysis": {"ambiguous": False, "normalized_question": question}}


def index_evidence(state: MaintiDocState) -> dict:
    try:
        records = [
            *state.get("text_records", []),
            *state.get("table_records", []),
            *state.get("ocr_records", []),
        ]
        upsert_text_index(state["document"], state["digest"], records)
        upsert_image_index(
            state["document"], state["digest"], state.get("image_records", [])
        )
        return {"status": "index_ready"}
    except Exception as exc:
        return {"status": "error", "error": f"Erreur Qdrant : {type(exc).__name__}: {exc}"}


def consult_mcp(state: MaintiDocState) -> dict:
    equipment_id = state.get("equipment_id", "").strip()
    if not equipment_id:
        return {"status": "mcp_skipped", "mcp_trace": []}
    results, traces = {}, []
    for tool_name in ("get_equipment_history", "get_open_tickets"):
        arguments = {"equipment_id": equipment_id}
        try:
            call = call_mcp_tool(tool_name, arguments)
            trace = call["trace"]
            record_trace(trace)
            traces.append(trace)
            if not call["is_error"] and call.get("structured_content"):
                results[tool_name] = call["structured_content"]
        except Exception as exc:
            traces.append(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "tool": tool_name,
                    "arguments": arguments,
                    "is_error": True,
                    "result": {"error": f"{type(exc).__name__}: {exc}"},
                }
            )
    return {
        "status": "mcp_consulted",
        "mcp_history": results.get("get_equipment_history", {}),
        "mcp_open_tickets": results.get("get_open_tickets", {}),
        "mcp_trace": traces,
    }


def search_evidence(state: MaintiDocState) -> dict:
    attempt = state.get("search_attempts", 0) + 1
    scale = 1 if attempt == 1 else 2
    try:
        text_hits, image_hits, merged = hybrid_search(
            state["question"],
            state.get("visual_query", ""),
            state["document"],
            state["digest"],
            text_candidate_k=24 * scale,
            image_candidate_k=12 * scale,
        )
        merged = merged[: state.get("top_pages", 3)]
        evidence, images = select_evidence(
            merged,
            state.get("text_records", []),
            state.get("table_records", []),
            state.get("image_records", []),
            state.get("ocr_records", []),
            max_images=state.get("max_images", 1),
        )
        return {
            "search_attempts": attempt,
            "text_hits": text_hits,
            "image_hits": image_hits,
            "merged": merged,
            "evidence": evidence,
            "selected_images": images,
            "status": "searched",
        }
    except Exception as exc:
        return {
            "search_attempts": attempt,
            "status": "error",
            "error": f"Erreur recherche : {type(exc).__name__}: {exc}",
        }


def check_evidence(state: MaintiDocState) -> dict:
    enough = bool(state.get("evidence")) and bool(
        state.get("text_hits") or state.get("image_hits")
    )
    return {
        "evidence_sufficient": enough,
        "status": "evidence_ready" if enough else "evidence_insufficient",
        "message": "Les preuves disponibles ne suffisent pas." if not enough else "",
    }


def clarify_question(state: MaintiDocState) -> dict:
    return {
        "status": "needs_clarification",
        "message": state.get("message") or "Reformulez la question ou ajoutez un manuel.",
    }


def prepare_ticket(state: MaintiDocState) -> dict:
    request = dict(state.get("ticket_request", {}))
    required = ("equipment_id", "title", "description", "priority", "idempotency_key")
    missing = [key for key in required if not str(request.get(key, "")).strip()]
    if missing or request.get("priority") not in {"low", "medium", "high", "critical"}:
        return {"status": "error", "error": f"Ticket invalide : {missing}"}
    return {
        "status": "ticket_pending_approval",
        "ticket_status": "pending_approval",
        "ticket_result": {**request, "approval_required": True, "demo": True},
    }


def create_ticket_action(state: MaintiDocState) -> dict:
    request = dict(state.get("ticket_request", {}))
    if state.get("ticket_approval") is not True:
        return {"status": "ticket_cancelled", "ticket_status": "cancelled"}
    call = call_mcp_tool("create_ticket", request)
    record_trace({**call["trace"], "approval": "approved"})
    if call["is_error"] or not call.get("structured_content"):
        return {"status": "error", "ticket_status": "error"}
    result = call["structured_content"]
    return {
        "status": "ticket_created",
        "ticket_status": "created" if result.get("created") else "duplicate",
        "ticket_result": result,
    }


def call_vlm(state: MaintiDocState) -> str:
    from ollama import Client

    evidence = state.get("evidence", [])
    allowed = [{"id": item["id"], "page": item["page"]} for item in evidence]
    content = "\n\n".join(
        f'[{item["id"]} | page {item["page"]} | {item["type"]}]\n{item["content"]}'
        for item in evidence
    )
    result = Client(host="http://127.0.0.1:11434", timeout=240).chat(
        model=state.get("model_name", "qwen3.8:27b"),
        messages=[
            {
                "role": "system",
                "content": "Réponds uniquement en JSON à partir des preuves; n’invente aucune citation.",
            },
            {
                "role": "user",
                "content": f'Question: {state["question"]}\nPREUVES:\n{content}\nIDs: {json.dumps(allowed)}',
            },
        ],
        format="json",
        options={"temperature": 0, "num_ctx": state.get("num_ctx", 4096)},
        keep_alive="0s",
    )
    return result.message.content


def generate_answer(state: MaintiDocState) -> dict:
    try:
        return {"raw_response": call_vlm(state), "status": "generated"}
    except Exception as exc:
        return {"status": "error", "error": f"Erreur Ollama : {type(exc).__name__}: {exc}"}


def validate_answer(state: MaintiDocState) -> dict:
    try:
        response = json.loads(state.get("raw_response", ""))
    except json.JSONDecodeError:
        return {"status": "citation_error", "message": "JSON invalide"}
    accepted, rejected = validate_citations(response, state.get("evidence", []))
    return {
        "status": "citation_error" if rejected else response.get("status", "answered"),
        "response": response,
        "accepted_citations": accepted,
        "rejected_citations": rejected,
    }


def finish(state: MaintiDocState) -> dict:
    return {}


def route_analysis(state) -> str:
    if state.get("ticket_action") == "prepare":
        return "prepare_ticket"
    if state.get("ticket_action") == "create":
        return "create_ticket"
    if state.get("status") == "needs_clarification":
        return "clarify"
    return "consult" if state.get("equipment_id", "").strip() else "index"


def route_error(state) -> str:
    return "finish" if state.get("status") == "error" else "next"


def route_check(state) -> str:
    if state.get("evidence_sufficient"):
        return "generate" if state.get("run_generation") else "finish"
    if state.get("search_attempts", 0) < state.get("max_search_attempts", 2):
        return "search"
    return "clarify"


@lru_cache(maxsize=1)
def build_workflow():
    graph = StateGraph(MaintiDocState)
    for name, function in {
        "analyze_question": analyze_question,
        "index_evidence": index_evidence,
        "consult_mcp": consult_mcp,
        "search_evidence": search_evidence,
        "check_evidence": check_evidence,
        "clarify_question": clarify_question,
        "prepare_ticket": prepare_ticket,
        "create_ticket": create_ticket_action,
        "generate_answer": generate_answer,
        "validate_answer": validate_answer,
        "finish": finish,
    }.items():
        graph.add_node(name, function)
    graph.add_edge(START, "analyze_question")
    graph.add_conditional_edges(
        "analyze_question",
        route_analysis,
        {
            "index": "index_evidence",
            "consult": "consult_mcp",
            "clarify": "clarify_question",
            "prepare_ticket": "prepare_ticket",
            "create_ticket": "create_ticket",
        },
    )
    graph.add_edge("consult_mcp", "index_evidence")
    graph.add_conditional_edges(
        "index_evidence", route_error, {"next": "search_evidence", "finish": "finish"}
    )
    graph.add_conditional_edges(
        "search_evidence", route_error, {"next": "check_evidence", "finish": "finish"}
    )
    graph.add_conditional_edges(
        "check_evidence",
        route_check,
        {
            "search": "search_evidence",
            "generate": "generate_answer",
            "finish": "finish",
            "clarify": "clarify_question",
        },
    )
    graph.add_conditional_edges(
        "generate_answer", route_error, {"next": "validate_answer", "finish": "finish"}
    )
    for name in ("clarify_question", "prepare_ticket", "create_ticket", "validate_answer"):
        graph.add_edge(name, "finish")
    graph.add_edge("finish", END)
    return graph.compile()


def run_workflow(initial_state: MaintiDocState) -> MaintiDocState:
    state = {
        "max_search_attempts": MAX_SEARCH_ATTEMPTS,
        "search_attempts": 0,
        "run_generation": False,
        **initial_state,
    }
    try:
        return build_workflow().invoke(
            state, config={"recursion_limit": MAX_GRAPH_STEPS}
        )
    except GraphRecursionError:
        return {**state, "status": "error", "error": "Limite du graphe atteinte"}
