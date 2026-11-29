from src.model_manager import ModelManager
from src.observability import ObservableLLMClient
from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics
from src.benchmark_result import BenchmarkResult


class BenchmarkRunner:

    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager

    def run(
        self,
        models: list[str],
        prompt: str,
        system_prompt: str = "",
        config: InferenceConfig | None = None,
        iterations: int = 3,
        warmup_runs: int = 1,
        context_window: int = 4096
    ) -> list[BenchmarkResult]:

        if not models:
            raise ValueError("At least one model is required")

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if iterations <= 0:
            raise ValueError("Iterations must be positive")

        if warmup_runs < 0:
            raise ValueError("Warmup runs cannot be negative")

        if context_window <= 0:
            raise ValueError("Context window must be positive")

        results = []

        for model in models:

            client = self.model_manager.create_client(
                model=model,
                context_window=context_window
            )

            observable_client = ObservableLLMClient(client)

            for _ in range(warmup_runs):
                self._execute(
                    observable_client,
                    prompt,
                    system_prompt,
                    config
                )

            runs = []

            for _ in range(iterations):

                metrics = self._execute(
                    observable_client,
                    prompt,
                    system_prompt,
                    config
                )

                runs.append(metrics)

            results.append(
                BenchmarkResult(
                    model=model,
                    runs=runs
                )
            )

        return results

    def _execute(
        self,
        client: ObservableLLMClient,
        prompt: str,
        system_prompt: str,
        config: InferenceConfig | None
    ) -> InferenceMetrics:

        metrics = None

        for chunk in client.chat_stream(
            prompt=prompt,
            system_prompt=system_prompt,
            config=config
        ):
            if isinstance(chunk, InferenceMetrics):
                metrics = chunk

        if metrics is None:
            raise RuntimeError("Inference metrics unavailable")

        return metrics