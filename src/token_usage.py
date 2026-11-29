from pydantic import BaseModel, Field


class TokenUsage(BaseModel):

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    context_window: int = Field(gt=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def remaining_tokens(self) -> int:
        return max(
            0,
            self.context_window - self.total_tokens
        )

    @property
    def utilization_percentage(self) -> float:
        return round(
            self.total_tokens / self.context_window * 100,
            2
        )


class LLMResponse(BaseModel):

    content: str
    token_usage: TokenUsage
