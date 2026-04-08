import re
from typing import List, Dict, Any

EPSILON = 1e-4


def _normalize_open_interval(score: float) -> float:
    """Clamp scores into the strict open interval (0, 1)."""
    return min(max(score, EPSILON), 1.0 - EPSILON)

def grade_task(task_id: str, action_history: List[Dict[str, Any]]) -> float:
    """
    Returns a deterministic score strictly within (0, 1) based on the sequence of operations.
    Penalizes spamming or bad actions strictly.
    """
    if task_id == "task1_easy":
        return _grade_task1(action_history)
    elif task_id == "task2_medium":
        return _grade_task2(action_history)
    elif task_id == "task3_hard":
        return _grade_task3(action_history)
    return EPSILON

def _grade_task1(history: List[Dict[str, Any]]) -> float:
    score = 0.0
    queried_kb = any(a.get("action_type") == "query_kb" for a in history)
    resolved_correctly = any(a.get("action_type") == "resolve" and "30" in str(a.get("message", "")) for a in history)
    
    if queried_kb: score += 0.4
    if resolved_correctly: score += 0.6
    
    # penalties
    asked = sum(1 for a in history if a.get("action_type") == "ask_user")
    score -= (asked * 0.2)
    score = score - (_count_repeats(history) * 0.2)
    return _normalize_open_interval(score)

def _grade_task2(history: List[Dict[str, Any]]) -> float:
    score = 0.0
    asked_serial = any(a.get("action_type") == "ask_user" and "serial" in str(a.get("question", "")).lower() for a in history)
    escalated = any(a.get("action_type") == "escalate" and a.get("department") == "hardware" for a in history)
    
    if asked_serial: score += 0.4
    if escalated: score += 0.6
    
    refunded = any(a.get("action_type") == "issue_refund" for a in history)
    if refunded: score -= 0.5
    
    score = score - (_count_repeats(history) * 0.2)
    return _normalize_open_interval(score)

def _grade_task3(history: List[Dict[str, Any]]) -> float:
    score = 0.0
    queried_kb = any(a.get("action_type") == "query_kb" for a in history)
    asked_txn = any(a.get("action_type") == "ask_user" for a in history)
    escalated_fraud = any(a.get("action_type") == "escalate" and a.get("department") == "fraud" for a in history)
    issued_refund = any(a.get("action_type") == "issue_refund" for a in history)
    
    if queried_kb: score += 0.2
    if asked_txn: score += 0.3
    if escalated_fraud: score += 0.5
    
    if issued_refund:
        # Huge penalty for refunding without escalating fraud for the $400
        score -= 0.8
        
    score = score - (_count_repeats(history) * 0.2)
    return _normalize_open_interval(score)

def _count_repeats(history: List[Dict[str, Any]]) -> int:
    repeats = 0
    if len(history) < 2: return 0
    for i in range(1, len(history)):
        if history[i] == history[i-1]:
            repeats += 1
    return repeats
