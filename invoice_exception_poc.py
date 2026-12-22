import re
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


class InvoicePayload(BaseModel):
    case_id: str
    vendor: str
    po_qty: float = Field(gt=0)
    gr_qty: float = Field(ge=0)
    inv_qty: float = Field(ge=0)
    po_unit: float = Field(gt=0)
    inv_unit: float = Field(ge=0)
    duplicate_invoice: bool = False
    note: str = ""


class Verdict(BaseModel):
    action: Literal["APPROVE", "REJECT", "ASK_VENDOR"]
    confidence: float = Field(ge=0.0, le=1.0)
    source_id: str
    reason: str


EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
PHONE_RE = re.compile(r"\+?\d[\d\s()-]{7,}\d")


def scrub_pii(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = IBAN_RE.sub("[IBAN]", text)
    return PHONE_RE.sub("[PHONE]", text)

from typing import TypedDict


class Clause(TypedDict):
    id: str
    vendor: str
    text: str


CLAUSES: list[Clause] = [
    {
        "id": "CTR-ACME-01",
        "vendor": "ACME",
        "text": (
            "Vendor ACME contract clause: unit price variance up to 5% above the "
            "purchase order price is approved automatically (APPROVE) when billed "
            "quantity equals goods receipt quantity."
        ),
    },
    {
        "id": "CTR-ACME-02",
        "vendor": "ACME",
        "text": (
            "Vendor ACME contract clause: unit price variance above 5% must not be "
            "auto-approved; hold payment and request a credit note from the vendor "
            "(ASK_VENDOR)."
        ),
    },
    {
        "id": "SOP-AP-03",
        "vendor": "ALL",
        "text": (
            "Accounts payable SOP short-shipment rule: when billed invoice quantity "
            "is greater than warehouse goods receipt quantity, hold payment and ask "
            "the vendor for proof of delivery or a corrected invoice (ASK_VENDOR)."
        ),
    },
    {
        "id": "SOP-AP-04",
        "vendor": "ALL",
        "text": (
            "Accounts payable SOP duplicate rule: when duplicate_invoice is true, "
            "reject the invoice immediately (REJECT) and do not schedule payment."
        ),
    },
]


from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchAny, PointStruct, VectorParams
from rank_bm25 import BM25Okapi

COLLECTION_NAME = "ap_clauses"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RRF_K = 60

embedder = TextEmbedding(model_name=EMBED_MODEL)
clause_vectors = [vec.tolist() for vec in embedder.embed([c["text"] for c in CLAUSES])]

qdrant = QdrantClient(":memory:")
qdrant.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=len(clause_vectors[0]), distance=Distance.COSINE),
)
qdrant.upsert(
    collection_name=COLLECTION_NAME,
    points=[
        PointStruct(
            id=idx,
            vector=vec,
            payload={"id": clause["id"], "vendor": clause["vendor"], "text": clause["text"]},
        )
        for idx, (clause, vec) in enumerate(zip(CLAUSES, clause_vectors))
    ],
)

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())

bm25 = BM25Okapi([tokenize(c["text"]) for c in CLAUSES])
CLAUSES_BY_ID: dict[str, Clause] = {c["id"]: c for c in CLAUSES}

def hybrid_search(query: str, vendor: str, top_k: int = 2) -> list[Clause]:
    allowed_vendors = {vendor.upper(), "ALL"}

    # 1. Dense semantic ranking in Qdrant (vendor-scoped)
    query_vec = next(embedder.embed([query])).tolist()
    dense_hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        query_filter=Filter(
            must=[FieldCondition(key="vendor", match=MatchAny(any=list(allowed_vendors)))]
        ),
        limit=len(CLAUSES),
    ).points
    dense_ids = [hit.payload["id"] for hit in dense_hits if hit.payload]

    # 2. Sparse lexical ranking with BM25 (same vendor scope)
    scores = bm25.get_scores(tokenize(query))
    bm25_ids = [
        CLAUSES[idx]["id"]
        for idx in sorted(range(len(CLAUSES)), key=lambda i: scores[i], reverse=True)
        if CLAUSES[idx]["vendor"] in allowed_vendors
    ]

    # 3. Reciprocal Rank Fusion (RRF)
    fused: dict[str, float] = {}
    for rank, clause_id in enumerate(dense_ids, start=1):
        fused[clause_id] = fused.get(clause_id, 0.0) + 1.0 / (RRF_K + rank)
    for rank, clause_id in enumerate(bm25_ids, start=1):
        fused[clause_id] = fused.get(clause_id, 0.0) + 1.0 / (RRF_K + rank)

    ranked_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:top_k]
    return [CLAUSES_BY_ID[cid] for cid in ranked_ids]



import json

from langchain_groq import ChatGroq

class AgentState(TypedDict, total=False):
    invoice: dict
    price_pct: float
    qty_gap: float
    total_gap: float
    redacted_note: str
    clauses: list[Clause]
    verdict: dict
    final_action: str
    reviewer_note: str
    dispatch_result: dict

DECISION_SYSTEM_PROMPT = (
    "You are an accounts-payable three-way match exception agent. "
    "Use ONLY the computed match metrics, redacted invoice note, and retrieved clauses. "
    "Pick action from APPROVE, REJECT, or ASK_VENDOR, copy the exact clause id into source_id, "
    "set confidence between 0.0 and 1.0, and explain briefly in reason."
)

decision_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
).with_structured_output(Verdict)

def match_and_retrieve_node(state: AgentState) -> dict:
    inv = state["invoice"]
    po_qty = inv["po_qty"]
    gr_qty = inv["gr_qty"]
    inv_qty = inv["inv_qty"]
    po_unit = inv["po_unit"]
    inv_unit = inv["inv_unit"]

    price_pct = round(abs(inv_unit - po_unit) / po_unit * 100.0, 2)
    qty_gap = round(inv_qty - gr_qty, 2)
    total_gap = round((inv_qty * inv_unit) - (gr_qty * po_unit), 2)
    redacted_note = scrub_pii(inv.get("note", ""))

    query = (
        f"vendor {inv['vendor']} unit price variance {price_pct}% "
        f"qty gap {qty_gap} duplicate_invoice {inv.get('duplicate_invoice', False)} "
        f"{redacted_note}"
    )
    clauses = hybrid_search(query=query, vendor=inv["vendor"], top_k=2)

    return {
        "price_pct": price_pct,
        "qty_gap": qty_gap,
        "total_gap": total_gap,
        "redacted_note": redacted_note,
        "clauses": clauses,
    }

def recommend_action_node(state: AgentState) -> dict:
    inv = state["invoice"]
    prompt_payload = {
        "case_id": inv["case_id"],
        "vendor": inv["vendor"],
        "duplicate_invoice": inv.get("duplicate_invoice", False),
        "po_qty": inv["po_qty"],
        "gr_qty": inv["gr_qty"],
        "inv_qty": inv["inv_qty"],
        "po_unit": inv["po_unit"],
        "inv_unit": inv["inv_unit"],
        "price_pct": state["price_pct"],
        "qty_gap": state["qty_gap"],
        "total_gap": state["total_gap"],
        "redacted_note": state["redacted_note"],
        "retrieved_clauses": state["clauses"],
    }
    verdict: Verdict = decision_llm.invoke(
        [
            {"role": "system", "content": DECISION_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(prompt_payload)},
        ]
    )
    return {"verdict": verdict.model_dump()}


import os

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


def route_case(state: AgentState) -> str:
    verdict = state["verdict"]
    safe_conf = verdict["confidence"] >= 0.85
    safe_gap = state["price_pct"] <= 10.0 and abs(state["total_gap"]) <= 1000.0
    return "auto_finalize" if (safe_conf and safe_gap) else "human_review"


def auto_finalize_node(state: AgentState) -> dict:
    return {
        "final_action": state["verdict"]["action"],
        "reviewer_note": "Auto-approved by confidence and variance gateway",
    }


def human_review_node(state: AgentState) -> dict:
    decision = interrupt(
        {
            "case_id": state["invoice"]["case_id"],
            "price_pct": state["price_pct"],
            "qty_gap": state["qty_gap"],
            "total_gap": state["total_gap"],
            "redacted_note": state["redacted_note"],
            "retrieved_clauses": state["clauses"],
            "model_verdict": state["verdict"],
        }
    )
    return {
        "final_action": decision["action"],
        "reviewer_note": decision.get("note", "Reviewed by AP specialist"),
    }


def dispatch_uipath_node(state: AgentState) -> dict:
    queue_payload = {
        "itemData": {
            "Name": os.getenv("UIPATH_QUEUE_NAME", "InvoiceExceptions"),
            "SpecificContent": {
                "caseId": state["invoice"]["case_id"],
                "vendor": state["invoice"]["vendor"],
                "finalAction": state["final_action"],
                "sourceClause": state["verdict"]["source_id"],
                "pricePct": state["price_pct"],
                "totalGap": state["total_gap"],
                "reviewerNote": state["reviewer_note"],
            },
        }
    }

    orch_url = os.getenv("UIPATH_ORCHESTRATOR_URL")
    orch_token = os.getenv("UIPATH_TOKEN")
    if orch_url and orch_token:
        resp = httpx.post(
            f"{orch_url.rstrip('/')}/odata/Queues/UiPathODataSvc.AddQueueItem",
            headers={
                "Authorization": f"Bearer {orch_token}",
                "Content-Type": "application/json",
            },
            json=queue_payload,
            timeout=15.0,
        )
        resp.raise_for_status()
        return {"dispatch_result": {"mode": "live", "status_code": resp.status_code, "payload": queue_payload}}

    return {"dispatch_result": {"mode": "dry_run", "payload": queue_payload}}


builder = StateGraph(AgentState)
builder.add_node("match_and_retrieve", match_and_retrieve_node)
builder.add_node("recommend_action", recommend_action_node)
builder.add_node("auto_finalize", auto_finalize_node)
builder.add_node("human_review", human_review_node)
builder.add_node("dispatch_uipath", dispatch_uipath_node)

builder.add_edge(START, "match_and_retrieve")
builder.add_edge("match_and_retrieve", "recommend_action")
builder.add_conditional_edges(
    "recommend_action",
    route_case,
    {
        "auto_finalize": "auto_finalize",
        "human_review": "human_review",
    },
)
builder.add_edge("auto_finalize", "dispatch_uipath")
builder.add_edge("human_review", "dispatch_uipath")
builder.add_edge("dispatch_uipath", END)

graph = builder.compile(checkpointer=InMemorySaver())


from fastapi import FastAPI

app = FastAPI(title="Invoice Exception Handling Agent POC")


class ResumePayload(BaseModel):
    case_id: str
    action: Literal["APPROVE", "REJECT", "ASK_VENDOR"]
    note: str = "Approved by AP reviewer"


@app.post("/triage")
def triage_invoice(payload: InvoicePayload) -> dict:
    config = {"configurable": {"thread_id": payload.case_id}}
    result = graph.invoke({"invoice": payload.model_dump()}, config=config)

    if "__interrupt__" in result:
        return {
            "status": "PAUSED_FOR_HUMAN",
            "case_id": payload.case_id,
            "evidence": result["__interrupt__"][0].value,
        }

    return {
        "status": "DISPATCHED",
        "case_id": payload.case_id,
        "verdict": result["verdict"],
        "final_action": result["final_action"],
        "dispatch": result["dispatch_result"],
    }


@app.post("/resume")
def resume_invoice(payload: ResumePayload) -> dict:
    config = {"configurable": {"thread_id": payload.case_id}}
    result = graph.invoke(
        Command(resume={"action": payload.action, "note": payload.note}),
        config=config,
    )
    return {
        "status": "DISPATCHED",
        "case_id": payload.case_id,
        "final_action": result["final_action"],
        "reviewer_note": result["reviewer_note"],
        "dispatch": result["dispatch_result"],
    }