
from collections.abc import Iterator

from src.model_manager import ModelManager
from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics
from src.observability import ObservableLLMClient
from src.benchmark_runner import BenchmarkRunner
from src.benchmark_result import BenchmarkResult


class UIService:

    def __init__(self, manager: ModelManager | None = None):
        self.manager = manager if manager is not None else ModelManager()

    def list_models(self) -> list[str]:
        return self.manager.list_models()

    @staticmethod
    def validate_request(
        prompt: str,
        config: InferenceConfig,
        context_window: int
    ):
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if context_window <= 0:
            raise ValueError("Context window must be positive")

        if config.num_predict >= context_window:
            raise ValueError(
                "Output token limit must be smaller than context window"
            )

    def generate(
        self,
        model: str,
        prompt: str,
        system_prompt: str,
        config: InferenceConfig,
        context_window: int
    ) -> Iterator[str | InferenceMetrics]:

        self.validate_request(prompt, config, context_window)

        client = self.manager.create_client(
            model=model,
            context_window=context_window
        )

        observable_client = ObservableLLMClient(client)

        yield from observable_client.chat_stream(
            prompt=prompt,
            system_prompt=system_prompt,
            config=config
        )

    def benchmark(
        self,
        models: list[str],
        prompt: str,
        system_prompt: str,
        config: InferenceConfig,
        iterations: int,
        warmup_runs: int,
        context_window: int
    ) -> list[BenchmarkResult]:

        self.validate_request(prompt, config, context_window)

        if not models:
            raise ValueError("Select at least one model")

        if iterations <= 0:
            raise ValueError("Iterations must be positive")

        if warmup_runs < 0:
            raise ValueError("Warmup runs cannot be negative")

        runner = BenchmarkRunner(model_manager=self.manager)

        return runner.run(
            models=models,
            prompt=prompt,
            system_prompt=system_prompt,
            config=config,
            iterations=iterations,
            warmup_runs=warmup_runs,
            context_window=context_window
        )

    @staticmethod
    def benchmark_rows(
        results: list[BenchmarkResult]
    ) -> list[dict]:

        return [
            {
                "Model": result.model,
                "Runs": result.total_runs,
                "Avg Latency (s)": result.average_latency,
                "Min Latency (s)": result.minimum_latency,
                "Max Latency (s)": result.maximum_latency,
                "Avg TTFT (s)": result.average_ttft,
                "Avg TPS": result.average_tps,
                "Avg Input Tokens": result.average_input_tokens,
                "Avg Output Tokens": result.average_output_tokens,
                "Total Tokens": result.total_tokens
            }
            for result in results
        ]

    @staticmethod
    def inference_run_rows(
        results: list[BenchmarkResult]
    ) -> list[dict]:

        return [
            {
                "Model": result.model,
                "Run": index,
                "Request ID": metrics.request_id,
                "Latency (s)": metrics.total_latency,
                "TTFT (s)": metrics.time_to_first_token,
                "TPS": metrics.tokens_per_second,
                "Input Tokens": metrics.token_usage.prompt_tokens,
                "Output Tokens": metrics.token_usage.completion_tokens,
                "Total Tokens": metrics.token_usage.total_tokens
            }
            for result in results
            for index, metrics in enumerate(result.runs, start=1)
        ]
