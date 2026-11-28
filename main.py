from src.llm_client import LLMClient

def main():

    client = LLMClient()

    print("LLM Playground")
    print(f"Model: {client.model}")

    prompt = input("\nEnter your prompt: ")

    try:
        response = client.generate(prompt)

        print("\nLLM Response:")
        print(response)

    except Exception as error:
        print(f"\n Error: {error}")

if __name__ == "__main__":
    main()