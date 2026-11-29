import ollama

from collections.abc import Iterator

from src.inference_config import InferenceConfig
from src.token_usage import TokenUsage, LLMResponse

class LLMClient:

    def __init__(
            self,
            model: str = "llama3.2:3b",
            context_window: int = 4096
    ):

        if context_window <= 0:
            raise ValueError("Context window must be positive")

        self.model = model
        self.context_window = context_window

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

    def chat_with_usage(
            self,
            prompt: str,
            system_prompt: str = "",
            config: InferenceConfig | None = None
    ) -> LLMResponse:

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        messages = []

        if system_prompt.strip():
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        options = (
            config.model_dump()
            if config is not None
            else {}
        )

        options["num_ctx"] = self.context_window

        response = ollama.chat(
            model=self.model,
            messages=messages,
            options=options
        )

        token_usage = TokenUsage(
            prompt_tokens=response.prompt_eval_count or 0,
            completion_tokens=response.eval_count or 0,
            context_window=self.context_window,
        )

        return LLMResponse(
            content=response.message.content,
            token_usage=token_usage
        )


    def chat_stream(
        self,
        prompt: str,
        system_prompt: str = "",
        config: InferenceConfig | None = None
    ) -> Iterator[str | TokenUsage]:

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        messages = []

        if system_prompt.strip():
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        options = (
            config.model_dump()
            if config is not None
            else {}
        )

        options["num_ctx"] = self.context_window

        stream = ollama.chat(
            model=self.model,
            messages=messages,
            options=options,
            stream=True
        )

        for chunk in stream:

            if chunk.message.content:
                yield chunk.message.content

            if chunk.done:
                yield TokenUsage(
                    prompt_tokens=chunk.prompt_eval_count or 0,
                    completion_tokens=chunk.eval_count or 0,
                    context_window=self.context_window
                )
                return

        raise RuntimeError("Stream ended before completion")
