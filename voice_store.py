"""
Shared, thread-safe state for live voice calls.

Agent 5B (inside the LangGraph claims workflow, running on a worker thread)
registers a pending call and blocks until the patient decides. The patient's
decision arrives either from the Gemini Live voice session (the model calls the
`record_patient_decision` tool) or from the fallback YES/NO buttons.

This module has no imports from app.py, so both app.py and langgraph_workflow.py
can use it without a circular import.
"""

import threading
import time
from datetime import datetime
from typing import Dict, Any, Optional, List

_lock = threading.Lock()
_pending: Dict[str, Dict[str, Any]] = {}    # workflow_id -> call context
_decisions: Dict[str, Dict[str, Any]] = {}  # workflow_id -> {"decision", "notes", "source"}
_events: Dict[str, threading.Event] = {}


def register_call(workflow_id: str, context: Dict[str, Any]) -> None:
    """Called by Agent 5B when a claim is rejected and the patient must be called."""
    with _lock:
        _pending[workflow_id] = {
            **context,
            "workflow_id": workflow_id,
            "requested_at": datetime.now().isoformat(),
            "status": "RINGING",
        }
        _decisions.pop(workflow_id, None)
        _events[workflow_id] = threading.Event()


def get_call(workflow_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        call = _pending.get(workflow_id)
        return dict(call) if call else None


def list_pending(patient_id: Optional[str] = None) -> List[Dict[str, Any]]:
    with _lock:
        calls = [dict(c) for c in _pending.values() if c.get("status") in ("RINGING", "CONNECTED")]
    if patient_id:
        calls = [c for c in calls if not c.get("patient_id") or c.get("patient_id") == patient_id]
    return sorted(calls, key=lambda c: c.get("requested_at", ""), reverse=True)


def mark_connected(workflow_id: str) -> None:
    with _lock:
        if workflow_id in _pending:
            _pending[workflow_id]["status"] = "CONNECTED"


def set_decision(workflow_id: str, decision: str, notes: str = "", source: str = "voice") -> None:
    decision = (decision or "").upper()
    if decision not in ("YES", "NO"):
        raise ValueError("decision must be YES or NO")
    with _lock:
        _decisions[workflow_id] = {
            "decision": decision,
            "notes": notes,
            "source": source,
            "decided_at": datetime.now().isoformat(),
        }
        if workflow_id in _pending:
            _pending[workflow_id]["status"] = "DECIDED"
        evt = _events.get(workflow_id)
    if evt:
        evt.set()


def peek_decision(workflow_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        d = _decisions.get(workflow_id)
        return dict(d) if d else None


def wait_for_decision(workflow_id: str, timeout: float) -> Optional[Dict[str, Any]]:
    """Block (worker thread only) until the patient decides or timeout expires."""
    with _lock:
        evt = _events.get(workflow_id)
    if evt is None:
        return peek_decision(workflow_id)
    evt.wait(timeout=timeout)
    with _lock:
        decision = _decisions.get(workflow_id)
        if workflow_id in _pending and not decision:
            _pending[workflow_id]["status"] = "MISSED"
        _events.pop(workflow_id, None)
    return dict(decision) if decision else None


def pop_decision(workflow_id: str) -> Optional[str]:
    """Legacy poll API: return and clear the YES/NO decision string."""
    with _lock:
        d = _decisions.pop(workflow_id, None)
    return d["decision"] if d else None


def expire_old(max_age_seconds: int = 3600) -> None:
    cutoff = time.time() - max_age_seconds
    with _lock:
        for wid in list(_pending):
            try:
                ts = datetime.fromisoformat(_pending[wid]["requested_at"]).timestamp()
            except Exception:
                continue
            if ts < cutoff:
                _pending.pop(wid, None)
