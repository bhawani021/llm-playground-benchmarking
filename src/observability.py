import logging

from time import perf_counter
from uuid import uuid4
from collections.abc import Iterator

from src.llm_client import LLMClient
from src.token_usage import TokenUsage
from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics

logger = logging.getLogger("llm_playground")


class ObservableLLMClient:

    def __init__(self, client: LLMClient):

        self.client = client

    def chat_stream(
            self,
            prompt: str,
            system_prompt: str = "",
            config: InferenceConfig | None = None
    ) -> Iterator[str | InferenceMetrics]:

        request_id = str(uuid4())

        start_time = perf_counter()

        first_token_time = None
        usage = None

        event_data = {
            "request_id": request_id,
            "model": self.client.model
        }

        logger.info(
            "inference_started",
            extra={"event_data": event_data}
        )

        try:

            stream = self.client.chat_stream(
                prompt=prompt,
                system_prompt=system_prompt,
                config=config
            )

            for chunk in stream:

                if isinstance(chunk, TokenUsage):

                    usage = chunk

                elif chunk:

                    if first_token_time is None:
                        first_token_time = perf_counter()

                    yield chunk

            end_time = perf_counter()

            if usage is None:
                raise RuntimeError("Token usage unavailable")

            metrics = InferenceMetrics(
                request_id=request_id,
                model=self.client.model,
                total_latency=end_time - start_time,
                time_to_first_token=(
                    first_token_time - start_time
                    if first_token_time is not None
                    else None
                ),
                token_usage=usage
            )

            logger.info(
                "inference_completed",
                extra={
                    "event_data": {
                        **event_data,
                        "status": "success",
                        "total_latency": round(
                            metrics.total_latency, 4
                        ),
                        "ttft": metrics.time_to_first_token,
                        "tokens_per_second": metrics.tokens_per_second,
                        "input_tokens": usage.prompt_tokens,
                        "output_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens
                    }
                }
            )

            yield metrics

        except Exception as error:

            logger.error(
                "inference_failed",
                extra={
                    "event_data": {
                        **event_data,
                        "status": "failure",
                        "error_type": type(error).__name__,
                        "total_latency": round(
                            perf_counter() - start_time,
                            4
                        )
                    }
                }
            )

            raise
