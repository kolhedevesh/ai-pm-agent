from dotenv import load_dotenv
import asyncio
import os

from groq import Groq

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"


class GroqLLMClient:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise RuntimeError("GROQ_API_KEY environment variable is not set.")

        self.client = Groq(api_key=api_key)
        self.model_name = model_name

    def generate_sync(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content or ""
        return content.strip()

    async def generate_response(self, prompt: str) -> str:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.generate_sync, prompt)


# Backwards-compatible alias for use in LangGraph-based agents.
GroqClient = GroqLLMClient
