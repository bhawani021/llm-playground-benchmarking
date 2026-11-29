from src.llm_client import LLMClient

from src.inference_config import InferenceConfig


def main():
    client = LLMClient()

    print("LLM Playground")
    print(f"Model: {client.model}")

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

        response = client.chat(
            prompt=prompt,
            system_prompt=system_prompt,
            config=config,
        )

        print("\nLLM Response:")
        print(response)

    except Exception as error:
        print(f"\n Error: {error}")


if __name__ == "__main__":
    main()
