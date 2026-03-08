from typing import Any, Dict, List


trace_log: List[Dict[str, Any]] = []


def add_trace(step_type: str, content: Any) -> None:
    trace_log.append({"step": step_type, "content": content})


def get_trace() -> List[Dict[str, Any]]:
    return trace_log


def clear_trace() -> None:
    trace_log.clear()

