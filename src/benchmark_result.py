from statistics import mean

from pydantic import BaseModel, Field

from src.inference_metrics import InferenceMetrics


class BenchmarkResult(BaseModel):

    model: str
    runs: list[InferenceMetrics] = Field(min_length=1)

    @property
    def total_runs(self) -> int:
        return len(self.runs)

    @property
    def average_latency(self) -> float:
        return round(
            mean(run.total_latency for run in self.runs), 3
        )

    @property
    def minimum_latency(self) -> float:
        return round(
            min(run.total_latency for run in self.runs), 3
        )

    @property
    def maximum_latency(self) -> float:
        return round(
            max(run.total_latency for run in self.runs), 3
        )

    @property
    def average_ttft(self) -> float | None:
        values = [
            run.time_to_first_token
            for run in self.runs
            if run.time_to_first_token is not None
        ]

        return round(mean(values), 3) if values else None

    @property
    def average_tps(self) -> float:
        return round(
            mean(run.tokens_per_second for run in self.runs), 2
        )

    @property
    def average_input_tokens(self) -> float:
        return round(
            mean(
                run.token_usage.prompt_tokens
                for run in self.runs
            ), 2
        )

    @property
    def average_output_tokens(self) -> float:
        return round(
            mean(
                run.token_usage.completion_tokens
                for run in self.runs
            ), 2
        )

    @property
    def total_tokens(self) -> int:
        return sum(
            run.token_usage.total_tokens
            for run in self.runs
        )
