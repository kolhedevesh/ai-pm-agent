# AI PM Research Agent

An agentic research assistant that performs multi-page web research and delivers structured summaries via Telegram.

## Architecture Overview

Telegram Bot  
→ FastAPI Backend  
→ LangGraph Agent  
→ Tool System (Search + Webpage Reader)  
→ Multi-page Research  
→ Structured Response

## Features

- Multi-page web research
- Research planning before execution
- Web search and webpage extraction tools
- Structured responses (Key Points + Details)
- Telegram interface
- Trace debugging endpoint

## Project Structure

```text
ai-agent-platform
│
├── app
│   ├── agent
│   ├── analytics
│   ├── llm
│   ├── memory
│   ├── telegram
│   └── tools
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Local Setup

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies.
4. Add environment variables in `.env`.
5. Start the server.

```bash
git clone <your-repo-url>
cd ai-agent-platform
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload
```

## Environment Variables

Set the following values in `.env`:

- `GROQ_API_KEY`
- `TELEGRAM_BOT_TOKEN`
- `SERPAPI_KEY`

Optional runtime settings:

- `HOST`
- `PORT`
- `ENV`

## API Endpoints

- `POST /webhook` — Telegram webhook entrypoint
- `GET /trace` — View the latest agent reasoning trace
- `GET /trace/clear` — Clear the trace buffer

## Notes

- The agent is designed for structured, tool-assisted research workflows.
- The repository is prepared for local development and clean GitHub publishing as AI PM Agent v1.
