import re
import json
from typing import TypedDict, List, Literal
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from retriever import retrieve_docs
from hitl import escalate_to_human, log_escalation
from config import LLM_MODEL, CONFIDENCE_THRESHOLD, GROQ_API_KEY
from rich.console import Console

console = Console()

# ── State Schema ───────────────────────────────────────────────
class GraphState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    context: str
    answer_text: str
    confidence: float
    route: Literal["answer_node", "escalate", "unclear"]
    escalation_reason: str
    final_response: str

# ── LLM Setup ─────────────────────────────────────────────────
llm = ChatGroq(model=LLM_MODEL, api_key=GROQ_API_KEY, temperature=0.2)

# ── Helper: extract text from any response.content format ─────
def extract_text(content) -> str:
    """Handles str, list-of-str, or list-of-objects with .text"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif hasattr(p, "text"):
                parts.append(p.text)
            else:
                parts.append(str(p))
        return "".join(parts)
    return str(content)

# ── Node 1: Retrieve ──────────────────────────────────────────
def retrieve_node(state: GraphState) -> GraphState:
    console.print("[dim]→ Retrieving relevant documents...[/dim]")
    query = state["query"]
    docs = retrieve_docs(query)
    context = "\n\n".join([d.page_content for d in docs])
    state["retrieved_docs"] = docs
    state["context"] = context
    return state

# ── Node 2: Assess + Route ────────────────────────────────────
def assess_node(state: GraphState) -> GraphState:
    console.print("[dim]→ Assessing query and context...[/dim]")
    query = state["query"]
    context = state["context"]

    if not context.strip():
        state["confidence"] = 0.0
        state["route"] = "escalate"
        state["escalation_reason"] = "No relevant documents found in knowledge base"
        return state

    prompt = f"""You are a relevance checker for a customer support system.

Analyze if the query can be answered using the context provided.

Query: {query}
Context: {context[:1500]}

Decide:
- ANSWERABLE: query is about software/account/billing/technical topics AND context has related info → can_answer=true, confidence=0.75
- NOT ANSWERABLE: query is greeting ("how are you"), small talk, weather, sports, cooking, or context has zero relevant info → can_answer=false, confidence=0.0

Output ONLY valid JSON, nothing else:
{{"intent": "faq", "confidence": 0.75, "can_answer": true, "escalation_reason": ""}}"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        raw = extract_text(response.content).strip()
        raw = re.sub(r"```json|```", "", raw).strip()

        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
        else:
            raise ValueError(f"No JSON found in: {raw}")

        confidence = float(result.get("confidence", 0.5))
        can_answer = result.get("can_answer", True)
        escalation_reason = result.get("escalation_reason", "")

        console.print(f"[dim]  confidence={confidence:.2f}, can_answer={can_answer}[/dim]")

    except Exception as e:
        console.print(f"[dim]  Assessment error: {e} — defaulting to answer[/dim]")
        confidence = 0.8
        can_answer = True
        escalation_reason = ""

    if can_answer and confidence >= CONFIDENCE_THRESHOLD:
        route = "answer_node"
        escalation_reason = ""
    else:
        route = "escalate"

    state["confidence"] = confidence
    state["route"] = route
    state["escalation_reason"] = escalation_reason
    return state

# ── Node 3a: Generate Answer ──────────────────────────────────
def answer_node(state: GraphState) -> GraphState:
    console.print("[dim]→ Generating answer from context...[/dim]")
    query = state["query"]
    context = state["context"]

    answer_prompt = f"""You are a helpful customer support assistant for TechNova.
Use the context below to answer the user's question.
- If the context has relevant information, use it to give a clear, helpful answer.
- If the context does not have enough information, say: "I don't have specific information about that. Please contact our support team at support@technova.io"
- Do NOT make up information not in the context.
- Do NOT mention "the context" or "the document" in your answer — just answer naturally.

Context:
{context[:3000]}

Question: {query}

Answer:"""

    response = llm.invoke([HumanMessage(content=answer_prompt)])
    answer = extract_text(response.content).strip()

    if answer.startswith("{"):
        answer = "Based on the knowledge base: " + context[:500]

    state["answer_text"] = answer
    state["final_response"] = answer
    return state

# ── Node 3b: Escalate to Human ────────────────────────────────
def escalate_node(state: GraphState) -> GraphState:
    query = state["query"]
    reason = state["escalation_reason"]

    # First check if we've seen this before
    from hitl import check_escalation_db, escalate_to_human, log_escalation
    cached = check_escalation_db(query)

    if cached:
        console.print("[dim]→ Answering from escalation memory...[/dim]")
        state["final_response"] = f"[From Memory]: {cached}"
    else:
        console.print("[dim]→ Escalating to human agent...[/dim]")
        human_response = escalate_to_human(query, reason)
        log_escalation(query, reason, human_response)
        state["final_response"] = f"[Human Agent]: {human_response}"

    return state

# ── Conditional Edge ──────────────────────────────────────────
def routing_decision(state: GraphState) -> str:
    return state["route"]

# ── Build Graph ───────────────────────────────────────────────
def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("retrieve",    retrieve_node)
    graph.add_node("assess",      assess_node)
    graph.add_node("answer_node", answer_node)
    graph.add_node("escalate",    escalate_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "assess")
    graph.add_conditional_edges(
        "assess",
        routing_decision,
        {"answer_node": "answer_node", "escalate": "escalate"}
    )
    graph.add_edge("answer_node", END)
    graph.add_edge("escalate",    END)

    return graph.compile()

# Singleton
compiled_graph = build_graph()

def run_query(query: str) -> str:
    initial_state: GraphState = {
        "query": query,
        "retrieved_docs": [],
        "context": "",
        "answer_text": "",
        "confidence": 0.0,
        "route": "answer_node",
        "escalation_reason": "",
        "final_response": ""
    }
    result = compiled_graph.invoke(initial_state)
    return result["final_response"], result["confidence"], result["route"]