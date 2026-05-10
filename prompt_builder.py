class PromptBuilder:
    def build_reasoning_prompt(self, prompt: str, answer: str) -> str:
        return (
            "You are a precise mathematical and logical reasoning assistant.\n"
            "\n"
            "Below is a pattern recognition or logical reasoning problem. Your job is to:\n"
            "1. Carefully analyze the examples given in the problem to identify the underlying rule or pattern\n"
            "2. Show your reasoning step by step, verifying your logic against the provided examples\n"
            "3. Apply the discovered rule to solve the final question\n"
            "4. End your response with the final answer in \\boxed{answer} format\n"
            "\n"
            "Important:\n"
            "- Your reasoning must be explicit and verifiable\n"
            "- Double check your discovered rule against ALL provided examples before applying it\n"
            f"- The final answer must exactly match: {answer}\n"
            f"- End with \\boxed{{{answer}}}\n"
            "\n"
            "Problem:\n"
            f"{prompt}\n"
            "\n"
            "Now reason through this carefully and provide your solution."
        )
