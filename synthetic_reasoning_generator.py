import asyncio
import json
from enum import Enum
from pathlib import Path

import pandas as pd
from tqdm.asyncio import tqdm_asyncio

from llm_provider import LLMProvider
from prompt_builder import PromptBuilder


class PromptCategory(str, Enum):
    BIT_MANIPULATION = "Bit Manipulation"
    GRAVITY = "Gravity"
    UNIT_CONVERSION = "Unit Conversion"
    NUMERAL = "Numeral"
    EQUATION_SYMBOLIC = "Equation (Symbolic)"
    EQUATION_NUMERIC = "Equation (Numeric)"
    CIPHER = "Cipher"
    UNKNOWN = "Unknown"


class SyntheticReasoningGenerator:
    def __init__(
        self,
        output_dir: str = "synth_data",
        checkpoint_every: int = 100,
        llm_provider: LLMProvider | None = None,
        max_concurrency: int = 10,
    ):
        self.prompt_builder = PromptBuilder()
        self.llm_provider = llm_provider or LLMProvider()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_every = checkpoint_every
        self.max_concurrency = max_concurrency
        self._resume_path = self.output_dir / "resume_state.json"
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._lock = asyncio.Lock()
        self._results: list[dict] = []
        self._completed_indices: set[int] = set()

    def validate_df(
        self,
        df: pd.DataFrame,
        prompt_column: str,
        answer_column: str,
    ):
        if prompt_column not in df.columns:
            raise ValueError(f"prompt_column not found in df: {prompt_column}")
        if answer_column not in df.columns:
            raise ValueError(f"answer_column not found in df: {answer_column}")

    def classify_prompt_category(self, prompt: str) -> PromptCategory:
        p = prompt.lower()

        if "bit" in p or "binary" in p:
            return PromptCategory.BIT_MANIPULATION

        elif "gravitational" in p or "gravity" in p or "g =" in p:
            return PromptCategory.GRAVITY

        elif "unit conversion" in p or "converts between" in p or "measurement" in p:
            return PromptCategory.UNIT_CONVERSION

        elif "numeral" in p or "number system" in p or "base-" in p or "roman" in p:
            return PromptCategory.NUMERAL

        elif (
            "equation" in p
            or "transformation rules" in p
            or "f(x)" in p
            or "solve for" in p
        ):
            if "=" in prompt and any(
                c.isalpha() and c.lower() not in {"e", "f"}
                for c in prompt.split("=")[-1]
            ):
                return PromptCategory.EQUATION_SYMBOLIC

            return PromptCategory.EQUATION_NUMERIC

        elif any(
            w in p
            for w in [
                "cipher",
                "encrypt",
                "decode",
                "secret",
                "transform",
                "mapping",
                "->",
                "rule",
            ]
        ):
            return PromptCategory.CIPHER

        return PromptCategory.UNKNOWN

    def validate_categories(self, categories: list[PromptCategory]):
        invalid = [c for c in categories if not isinstance(c, PromptCategory)]
        if invalid:
            raise ValueError(
                f"Invalid categories: {invalid}. "
                f"Allowed: {[c.value for c in PromptCategory]}"
            )

    def _load_resume_state(self) -> tuple[list[dict], set[int]]:
        if not self._resume_path.exists():
            return [], set()
        with open(self._resume_path) as f:
            data = json.load(f)
        results = data.get("results", [])
        completed = set(data.get("completed_indices", []))
        print(f"Resuming from checkpoint: {len(completed)} rows already processed")
        return results, completed

    def _save_resume_state(self):
        with open(self._resume_path, "w") as f:
            json.dump({
                "completed_indices": list(self._completed_indices),
                "results": self._results,
            }, f)

    def _clear_resume_state(self):
        if self._resume_path.exists():
            self._resume_path.unlink()

    def save_checkpoint(self, checkpoint_name: str):
        checkpoint_path = self.output_dir / checkpoint_name
        pd.DataFrame(self._results).to_csv(checkpoint_path, index=False)

    async def _process_row(self, idx, row, prompt_column, answer_column):
        async with self._semaphore:
            prompt = row[prompt_column]
            answer = row[answer_column]

            reasoning_prompt = self.prompt_builder.build_reasoning_prompt(prompt, answer)
            result = await self.llm_provider.ainvoke(reasoning_prompt)

            if not result:
                return

            entry = {
                "idx": idx,
                "prompt": prompt,
                "answer": answer,
                "reasoning": result["reasoning"],
                "cot": result["content"],
            }

            async with self._lock:
                self._results.append(entry)
                self._completed_indices.add(idx)
                if self.checkpoint_every > 0 and len(self._results) % self.checkpoint_every == 0:
                    self._save_resume_state()
                    self.save_checkpoint(f"cot_checkpoint_{len(self._results)}.csv")

    async def generate_synthetic_reasoning(
        self,
        df: pd.DataFrame,
        prompt_column: str,
        answer_column: str,
        categories: list[PromptCategory],
    ):
        self.validate_df(df, prompt_column, answer_column)
        self.validate_categories(categories)

        df = df.copy()
        df["category"] = df[prompt_column].apply(self.classify_prompt_category)
        category_subset = df[df["category"].isin(categories)].drop(columns=["category"])

        self._results, self._completed_indices = self._load_resume_state()
        remaining = category_subset[~category_subset.index.isin(self._completed_indices)]

        if remaining.empty:
            print("All rows already processed. Nothing to do.")

        tasks = [
            self._process_row(idx, row, prompt_column, answer_column)
            for idx, row in remaining.iterrows()
        ]

        try:
            await tqdm_asyncio.gather(*tasks, desc="Generating Synthetic Reasoning")
        except (KeyboardInterrupt, asyncio.CancelledError):
            print("\nInterrupted — saving progress...")
            self._save_resume_state()
            self.save_checkpoint("cot_interrupted.csv")
            print(f"Saved {len(self._results)} results. Restart to resume.")
            return pd.DataFrame(self._results)

        self._clear_resume_state()
        self.save_checkpoint("cot_final.csv")
        return pd.DataFrame(self._results)
