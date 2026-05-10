import asyncio
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


class LLMProvider:
    def __init__(self, model: str, base_url: str, api_key_env_var: str, max_retries: int = 3):
        self.model = model
        self.max_retries = max_retries
        api_key = os.environ.get(api_key_env_var)
        if not api_key:
            raise ValueError(f"Environment variable {api_key_env_var} is not set")
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def ainvoke(self, prompt: str) -> dict | None:
        for attempt in range(self.max_retries):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    reasoning_effort="high",
                    extra_body={"thinking": {"type": "enabled"}},
                )
                message = response.choices[0].message
                reasoning = getattr(message, "reasoning_content", None) or ""
                content = message.content or ""
                return {
                    "reasoning": reasoning.strip(),
                    "content": content.strip(),
                }
            except Exception as e:
                print(f"Attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
        print(f"All {self.max_retries} attempts failed for prompt: {prompt[:80]}...")
        return None
