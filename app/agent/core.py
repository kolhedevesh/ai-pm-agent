from typing import Optional

from app.llm.groq_client import GroqLLMClient, DEFAULT_MODEL
from app.agent.langgraph_agent import run_agent
from app.memory.conversation_memory import (
    get_history,
    add_user_message,
    add_agent_message,
)


class Agent:
    """
    Core agent orchestration.

    Today it forwards user messages to Groq using a single chat model.
    In the future this is where you would integrate LangGraph workflows,
    tools, memory, and RAG pipelines.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self._llm = GroqLLMClient(model_name=model_name)

    async def handle_message(self, *, user_id: int, text: str) -> str:
        """
        High-level entrypoint for processing a user message.
        """
        # Load short-term conversation history for this user.
        history = get_history(user_id)

        if history:
            history_lines = [
                f"{item['role']}: {item['content']}" for item in history
            ]
            context = "Conversation so far:\n" + "\n".join(history_lines) + "\n\n"
        else:
            context = ""

        enriched_query = f"{context}User: {text}"

        # Delegate routing and tool selection to the LangGraph-based agent.
        reply = run_agent(enriched_query)

        # Clean up any internal markers or tool tokens before sending to Telegram.
        for token in ["<|python_tag|>", "CloseOperation", "assistant", "assistant:"]:
            reply = reply.replace(token, "")
        reply = reply.strip()

        # Update conversation memory.
        add_user_message(user_id, text)
        add_agent_message(user_id, reply)

        return reply

