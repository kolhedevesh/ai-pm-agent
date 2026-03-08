import logging
from typing import Any, Dict, Optional


logger = logging.getLogger("ai_agent_analytics")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )


def log_interaction(
    *,
    user_id: Optional[int],
    chat_id: Optional[int],
    user_message: Optional[str],
    agent_response: Optional[str],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Log a single user ↔ agent interaction.

    This currently logs to standard output; in production you could
    plug this into a database, metrics system, or tracing pipeline.
    """
    payload: Dict[str, Any] = {
        "user_id": user_id,
        "chat_id": chat_id,
        "user_message": user_message,
        "agent_response": agent_response,
    }
    if extra:
        payload.update(extra)

    logger.info("interaction %s", payload)

