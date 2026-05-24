import json
import os
from datetime import datetime
from rich.console import Console
from rich.panel import Panel

console = Console()

ESCALATION_LOG = "./escalations.log"
ESCALATION_DB  = "./escalations_db.json"


def _load_escalation_db() -> list:
    if os.path.exists(ESCALATION_DB):
        try:
            with open(ESCALATION_DB, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _save_escalation_db(db: list):
    with open(ESCALATION_DB, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)


def check_escalation_db(query: str):
    """Returns saved human response if similar past escalation found, else None."""
    db = _load_escalation_db()
    if not db:
        return None

    query_words = set(query.lower().split())
    best_score = 0.0
    best_response = None

    for entry in db:
        past_words = set(entry["query"].lower().split())
        if not past_words:
            continue
        # Jaccard similarity
        score = len(query_words & past_words) / len(query_words | past_words)
        if score > best_score:
            best_score = score
            best_response = entry["human_response"]

    if best_score >= 0.5 and best_response:
        console.print(f"[dim]  Found in escalation memory (match={best_score:.0%})[/dim]")
        return best_response
    return None


def escalate_to_human(query: str, reason: str) -> str:
    console.print(Panel(
        f"[bold yellow]⚠ ESCALATION TRIGGERED[/bold yellow]\n"
        f"[dim]Reason:[/dim] {reason}\n"
        f"[dim]User Query:[/dim] {query}",
        title="Human-in-the-Loop",
        border_style="yellow"
    ))
    response = input("HUMAN AGENT: Please type your response below:\n>>> ").strip()
    return response if response else "Our support team will get back to you shortly."


def log_escalation(query: str, reason: str, human_response: str):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Plain text log
    with open(ESCALATION_LOG, "a", encoding="utf-8") as f:
        f.write(f"\n[{timestamp}]\nQuery: {query}\nReason: {reason}\nResponse: {human_response}\n" + "-"*60 + "\n")

    # Skip saving placeholder responses
    if human_response.strip().lower() in {"skip", "n/a", "", "our support team will get back to you shortly."}:
        return

    # Structured JSON db
    db = _load_escalation_db()
    for entry in db:
        if entry["query"].lower() == query.lower():
            entry["human_response"] = human_response
            entry["updated_at"] = timestamp
            _save_escalation_db(db)
            return

    db.append({"query": query, "reason": reason, "human_response": human_response,
                "created_at": timestamp, "updated_at": timestamp})
    _save_escalation_db(db)
    console.print(f"[dim]  Saved to escalation memory ({len(db)} entries total)[/dim]")