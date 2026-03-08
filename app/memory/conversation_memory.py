from typing import Any, Dict, List


Message = Dict[str, str]


class ConversationMemory:
    """
    Simple in-memory conversation store keyed by user_id.

    Not suitable for multi-process or distributed setups, but sufficient
    for local development and small deployments.
    """

    def __init__(self) -> None:
        self._memory: Dict[int, List[Message]] = {}

    def get_history(self, user_id: int) -> List[Message]:
        return self._memory.get(user_id, [])

    def _append(self, user_id: int, message: Message) -> None:
        history = self._memory.setdefault(user_id, [])
        history.append(message)
        # Keep only the last 10 messages per user.
        if len(history) > 10:
            self._memory[user_id] = history[-10:]

    def add_user_message(self, user_id: int, text: str) -> None:
        self._append(user_id, {"role": "user", "content": text})

    def add_agent_message(self, user_id: int, text: str) -> None:
        self._append(user_id, {"role": "assistant", "content": text})


_MEMORY = ConversationMemory()


def get_history(user_id: int) -> List[Message]:
    return _MEMORY.get_history(user_id)


def add_user_message(user_id: int, text: str) -> None:
    _MEMORY.add_user_message(user_id, text)


def add_agent_message(user_id: int, text: str) -> None:
    _MEMORY.add_agent_message(user_id, text)

