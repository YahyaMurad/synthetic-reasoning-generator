import asyncio

import pandas as pd

from llm_provider import LLMProvider
from synthetic_reasoning_generator import SyntheticReasoningGenerator, PromptCategory


async def main():
    df = pd.read_csv("data/train.csv")

    provider = LLMProvider(
        model="deepseek-v4-pro",
        base_url="https://api.deepseek.com",
        api_key_env_var="DEEPSEEK_API_KEY",
    )
    generator = SyntheticReasoningGenerator(
        llm_provider=provider,
        max_concurrency=10,
    )

    await generator.generate_synthetic_reasoning(
        df,
        prompt_column="prompt",
        answer_column="answer",
        categories=[
            PromptCategory.BIT_MANIPULATION,
            PromptCategory.EQUATION_NUMERIC,
            PromptCategory.EQUATION_SYMBOLIC,
            PromptCategory.CIPHER,
            PromptCategory.UNKNOWN,
        ],
    )


if __name__ == "__main__":
    asyncio.run(main())
