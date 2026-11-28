from src.llm_client import LLMClient


def main():
    client = LLMClient()

    print("LLM Playground")
    print(f"Model: {client.model}")

    print("\n1. Zero-shot prompting")
    print("2. One-shot prompting")
    print("3. Few-shot prompting")

    choice = input("\n Select prompting technique: ").strip()

    if choice not in {"1", "2", "3"}:
        print("invalid choice")
        return

    system_prompt = (
        "Classify customer feedback as Positive, "
        "Negative or Neutral. "
        "Return only the classification."
    )

    examples = [
        ("Excellent customer service.", "Positive"),
        ("My order arrived damaged.", "Negative"),
        ("My order arrived today.", "Neutral")
    ]

    if choice == "1":  # Zero-shot
        selected_examples = []
    elif choice == "2":  # One-shot
        selected_examples = examples[:1]
    else:  # Few-shot
        selected_examples = examples

    prompt = input("\nEnter customer feedback: ")

    try:
        response = client.chat(
            prompt=prompt,
            system_prompt=system_prompt,
            examples=selected_examples,
        )

        print("\nLLM Response:")
        print(response)

    except Exception as error:
        print(f"\n Error: {error}")


if __name__ == "__main__":
    main()
