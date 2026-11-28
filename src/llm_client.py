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

    def chat(self,
             prompt: str,
             system_prompt: str = "",
             examples: list[tuple[str, str]] | None = None
             ) -> str:

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        messages = []

        if system_prompt.strip():
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        for question, answer in examples or []:
            messages.append({
                "role": "user",
                "content": question
            })

            messages.append({
                "role": "assistant",
                "content": answer,
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        response = ollama.chat(
            model=self.model,
            messages=messages
        )

        return response.message.content
