from src.model_manager import ModelManager
from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics
from src.observability import ObservableLLMClient
from src.logging_config import configure_logging

def main():
    configure_logging()

    print("LLM Interface Playground")

    try:
        manager = ModelManager()

        models = manager.list_models()

        if not models:
            raise RuntimeError("No Ollama models available")

        print("\nAvailable models:")

        for index, model in enumerate(models, start=1):
            print(f"{index}. {model}")

        selection = int(input("\nSelect model: "))

        if not 1 <= selection <= len(models):
            raise ValueError("Invalid model selection")

        selected_model = models[selection-1]

        client = manager.create_client(
            model=selected_model,
            context_window=4096
        )

        observable_client = ObservableLLMClient(client)

        print(f"Selected model: {client.model}")
        print(f"context windows: {client.context_window}")

        prompt = input("\nEnter prompt: ")

        system_prompt = input(
            "System prompt [You are a helpful assistant]: "
        ) or "You are a helpful assistant"

        config = InferenceConfig(
            temperature=float(
                input("Temperature [0.7]: ") or "0.7"
            ),
            top_k=int(
                input("Top-K [40]: ") or "40"
            ),
            top_p=float(
                input("Top-P [0.9]: ") or "0.9"
            ),
            seed=int(
                input("Seed [42]: ") or "42"
            ),
            num_predict=int(
                input("Maximum output tokens [512]: ") or "512"
            )
        )

        print("\nInference Configuration:")
        print(config.model_dump_json(indent=2))

        stream = observable_client.chat_stream(
            prompt=prompt,
            system_prompt=system_prompt,
            config=config,
        )

        print("\nLLM Response:")
        metrics = None

        for chunk in stream:
            if isinstance(chunk, InferenceMetrics):
                metrics = chunk
            else:
                print(chunk, end="", flush=True)

        print()
        if metrics is None:
            raise RuntimeError("Inference metrics unavailable")

        usage = metrics.token_usage
        print("\n=================Token Usage==================")
        print(f"Input tokens: {usage.prompt_tokens}")
        print(f"Output tokens: {usage.completion_tokens}")
        print(f"Total tokens: {usage.total_tokens}")
        print(f"Context window: {usage.context_window}")
        print(f"Remaining tokens: {usage.remaining_tokens}")
        print(f"Context utilization: {usage.utilization_percentage}%")

        print("\nInference Metrics")
        print(f"Request ID: {metrics.request_id}")
        print(f"Model: {metrics.model}")
        print(f"Total Latency: {metrics.total_latency:.3f}s")

        if metrics.time_to_first_token is not None:
            print(f"TTFT: {metrics.time_to_first_token:.3f}s")
        else:
            print("TTFT: N/A")

        print(f"Generation time: {metrics.generation_time:.3f}s")
        print(f"Tokens per second: {metrics.tokens_per_second}")

    except Exception as error:
        print(f"\n Error: {error}")


if __name__ == "__main__":
    main()
