from src.model_manager import ModelManager
from src.benchmark_runner import BenchmarkRunner
from src.inference_config import InferenceConfig
from src.benchmark_result import BenchmarkResult
from src.logging_config import configure_logging


def display_results(results: list[BenchmarkResult]):

    print("\nBenchmark Results")
    print("=" * 105)

    print(
        f"{'Model':<20}"
        f"{'Runs':>6}"
        f"{'Avg Latency':>14}"
        f"{'Avg TTFT':>12}"
        f"{'Avg TPS':>10}"
        f"{'Min Latency':>14}"
        f"{'Max Latency':>14}"
        f"{'Avg Output':>15}"
    )

    print("-" * 105)

    for result in results:

        ttft = (
            f"{result.average_ttft:.3f}s"
            if result.average_ttft is not None
            else "N/A"
        )

        print(
            f"{result.model:<20}"
            f"{result.total_runs:>6}"
            f"{result.average_latency:>13.3f}s"
            f"{ttft:>12}"
            f"{result.average_tps:>10.2f}"
            f"{result.minimum_latency:>13.3f}s"
            f"{result.maximum_latency:>13.3f}s"
            f"{result.average_output_tokens:>15.2f}"
        )

    print("=" * 105)

    fastest = min(
        results,
        key=lambda result: result.average_latency
    )

    highest_throughput = max(
        results,
        key=lambda result: result.average_tps
    )

    print(f"\nLowest latency: {fastest.model}")
    print(f"Highest throughput: {highest_throughput.model}")


def main():

    configure_logging()

    manager = ModelManager()
    runner = BenchmarkRunner(manager)

    models = manager.list_models()

    if not models:
        raise RuntimeError("No Ollama models available")

    print("LLM Model Benchmarking")

    print("\nAvailable Models:")

    for index, model in enumerate(models, start=1):
        print(f"{index}. {model}")

    selection = input(
        "\nSelect models (comma-separated) or 'all': "
    ).strip()

    if selection.lower() == "all":
        selected_models = models
    else:
        indexes = [
            int(value.strip())
            for value in selection.split(",")
        ]

        if any(
            index < 1 or index > len(models)
            for index in indexes
        ):
            raise ValueError("Invalid model selection")

        selected_models = list(dict.fromkeys(
            models[index - 1] for index in indexes
        ))

    prompt = input("\nEnter benchmark prompt: ")

    iterations = int(
        input("Iterations per model [3]: ") or "3"
    )

    warmup_runs = int(
        input("Warmup runs per model [1]: ") or "1"
    )

    config = InferenceConfig(
        temperature=0.0,
        top_k=40,
        top_p=0.9,
        seed=42,
        num_predict=128
    )

    print("\nBenchmark Configuration:")
    print(config.model_dump_json(indent=2))

    results = runner.run(
        models=selected_models,
        prompt=prompt,
        system_prompt="You are a helpful assistant.",
        config=config,
        iterations=iterations,
        warmup_runs=warmup_runs
    )

    display_results(results)


if __name__ == "__main__":
    main()