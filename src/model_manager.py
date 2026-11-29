import ollama

from src.llm_client import LLMClient

class ModelManager:

    def list_models(self) -> list[str]:

        response = ollama.list()

        return sorted(
            model.model
            for model in response.models
            if model.model
        )

    def is_model_available(self, model: str) -> bool:
        return model in self.list_models()

    def create_client(
            self,
            model: str,
            context_window: int = 4096
    ) -> LLMClient:

        if not model.strip():
            raise ValueError("Model name cannot be empty")

        if not self.is_model_available(model):
            raise ValueError(f"Model not available: {model}")

        return LLMClient(
            model=model,
            context_window=context_window
        )
