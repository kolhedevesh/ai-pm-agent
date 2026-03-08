import os

from dotenv import load_dotenv
from fastapi import FastAPI

from app.analytics.agent_trace import get_trace, clear_trace
from app.telegram.webhook import router as telegram_router


load_dotenv(dotenv_path=".env")


app = FastAPI(
    title="AI Agent Platform",
    description="Modular FastAPI backend for a Telegram-connected AI agent using Groq.",
)

app.include_router(telegram_router)


@app.get("/trace")
def view_trace():
    return get_trace()


@app.get("/trace/clear")
def clear():
    clear_trace()
    return {"status": "cleared"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=os.getenv("ENV", "development") == "development",
    )
