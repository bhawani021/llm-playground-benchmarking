import ollama


class LLMClient:

    def __init__(self, model: str = "llama3.2:3b"):
        self.model = model

    def generate(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        response = ollama.generate(
            model=self.model,
            prompt=prompt
        )

        return response.response
