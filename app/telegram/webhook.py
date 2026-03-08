from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.agent.core import Agent
from app.analytics.logger import log_interaction


router = APIRouter()
agent = Agent()


class TelegramUser(BaseModel):
    id: int
    is_bot: Optional[bool] = None
    first_name: Optional[str] = None
    username: Optional[str] = None


class TelegramChat(BaseModel):
    id: int
    type: str


class TelegramMessage(BaseModel):
    message_id: int
    from_user: TelegramUser = Field(..., alias="from")
    chat: TelegramChat
    text: Optional[str] = None


class TelegramUpdate(BaseModel):
    update_id: int
    message: Optional[TelegramMessage] = None


@router.post("/webhook")
async def telegram_webhook(update: TelegramUpdate):
    """
    Telegram webhook entrypoint.

    Flow:
    1. Parse the incoming Telegram update
    2. Delegate to the agent module
    3. Return a Telegram-compatible response payload
    """
    if not update.message or not update.message.text:
        # Nothing to do (e.g., non-text updates)
        return {"ok": True, "result": "ignored"}

    message = update.message
    user = message.from_user

    if not user:
        raise HTTPException(status_code=400, detail="Missing user in message")

    reply_text = await agent.handle_message(user_id=user.id, text=message.text)

    log_interaction(
        user_id=user.id,
        chat_id=message.chat.id,
        user_message=message.text,
        agent_response=reply_text,
        extra={"update_id": update.update_id},
    )

    # Telegram allows returning a method call directly from the webhook.
    return {
        "method": "sendMessage",
        "chat_id": message.chat.id,
        "text": reply_text,
    }

