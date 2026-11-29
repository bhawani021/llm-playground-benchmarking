from pydantic import BaseModel, Field

from src.token_usage import TokenUsage

class InferenceMetrics(BaseModel):

    request_id: str
    model: str

    total_latency: float = Field(ge=0)
    time_to_first_token: float | None = Field(default=None, ge=0)

    token_usage: TokenUsage

    @property
    def generation_time(self) -> float:
        if self.time_to_first_token is None:
            return 0.0

        return max(
            0.0,
            self.total_latency - self.time_to_first_token
        )

    @property
    def tokens_per_second(self) -> float:

        if self.generation_time == 0:
            return 0.0

        return round(
            max(0, self.token_usage.completion_tokens-1) / self.generation_time,
            2
        )
