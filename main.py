from src.llm_client import LLMClient

from src.inference_config import InferenceConfig
from src.token_usage import TokenUsage


def main():
    client = LLMClient(context_window=4096)

    print("LLM Playground")
    print(f"Model: {client.model}")
    print(f"Context window: {client.context_window}")

    try:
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

        stream = client.chat_stream(
            prompt=prompt,
            system_prompt=system_prompt,
            config=config,
        )

        print("\nLLM Response:")
        token_usage = None

        for chunk in stream:
            if isinstance(chunk, TokenUsage):
                token_usage = chunk
            else:
                print(chunk, end="", flush=True)

        print("\nToken Usage:")
        print(token_usage)
        print(f"Input tokens: {token_usage.prompt_tokens}")
        print(f"Output tokens: {token_usage.completion_tokens}")
        print(f"Total tokens: {token_usage.total_tokens}")
        print(f"Context window: {token_usage.context_window}")
        print(f"Remaining tokens: {token_usage.remaining_tokens}")
        print(f"Context utilization: {token_usage.utilization_percentage}%")

    except Exception as error:
        print(f"\n Error: {error}")


if __name__ == "__main__":
    main()
