import ollama

from src.inference_config import InferenceConfig


class LLMClient:

    def __init__(self, model: str = "llama3.2:3b"):
        self.model = model

    def generate(
            self,
            prompt: str,
            config: InferenceConfig | None = None
    ) -> str:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        request = {
            "model": self.model,
            "prompt": prompt
        }

        if config is not None:
            request["options"] = config.model_dump()

        response = ollama.generate(**request)

        return response.response

    def chat(self,
             prompt: str,
             system_prompt: str = "",
             examples: list[tuple[str, str]] | None = None,
             config: InferenceConfig | None = None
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

        request = {
            "model": self.model,
            "messages": messages
        }

        if config is not None:
            request["options"] = config.model_dump()

        response = ollama.chat(**request)

        return response.message.content
