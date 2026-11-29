
import pandas as pd
import streamlit as st

from src.ui_service import UIService
from src.inference_config import InferenceConfig
from src.inference_metrics import InferenceMetrics
from src.logging_config import configure_logging


def render_sidebar():

    with st.sidebar:

        st.header("Inference Configuration")

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
            key="temperature"
        )

        top_k = st.slider(
            "Top-K",
            min_value=1,
            max_value=100,
            value=40,
            key="top_k"
        )

        top_p = st.slider(
            "Top-P",
            min_value=0.01,
            max_value=1.0,
            value=0.9,
            step=0.01,
            key="top_p"
        )

        seed = st.number_input(
            "Seed",
            min_value=0,
            max_value=2147483647,
            value=42,
            key="seed"
        )

        context_window = st.selectbox(
            "Context Window",
            options=[1024, 2048, 4096, 8192, 16384],
            index=2,
            key="context_window"
        )

        max_output_tokens = min(4096, context_window - 1)

        if "num_predict" not in st.session_state:
            st.session_state["num_predict"] = min(
                512, max_output_tokens
            )

        elif st.session_state["num_predict"] > max_output_tokens:
            st.session_state["num_predict"] = max_output_tokens

        num_predict = st.slider(
            "Max Output Tokens",
            min_value=1,
            max_value=max_output_tokens,
            key="num_predict"
        )

        system_prompt = st.text_area(
            "System Prompt",
            value="You are a helpful assistant.",
            height=120,
            key="system_prompt"
        )

        config = InferenceConfig(
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            num_predict=num_predict
        )

        with st.expander("Configuration JSON"):

            st.json({
                **config.model_dump(),
                "num_ctx": context_window
            })

    return config, context_window, system_prompt


def render_metrics(metrics: InferenceMetrics):

    st.subheader("Inference Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Latency",
        f"{metrics.total_latency:.3f} s"
    )

    col2.metric(
        "Time to First Token",
        (
            f"{metrics.time_to_first_token:.3f} s"
            if metrics.time_to_first_token is not None
            else "N/A"
        )
    )

    col3.metric(
        "Generation Time",
        f"{metrics.generation_time:.3f} s"
    )

    col4.metric(
        "Tokens / Second",
        f"{metrics.tokens_per_second:.2f}"
    )

    st.subheader("Token Usage")

    usage = metrics.token_usage

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Input Tokens", usage.prompt_tokens)

    col2.metric("Output Tokens", usage.completion_tokens)

    col3.metric("Total Tokens", usage.total_tokens)

    col4.metric("Remaining Tokens", usage.remaining_tokens)

    st.subheader("Context Window Utilization")

    st.progress(
        min(1.0, usage.utilization_percentage / 100),
        text=(
            f"{usage.total_tokens:,} / "
            f"{usage.context_window:,} tokens "
            f"({usage.utilization_percentage:.2f}%)"
        )
    )

    with st.expander("Inference Details"):

        st.json({
            "request_id": metrics.request_id,
            "model": metrics.model,
            "total_latency": metrics.total_latency,
            "time_to_first_token": metrics.time_to_first_token,
            "generation_time": metrics.generation_time,
            "tokens_per_second": metrics.tokens_per_second,
            "token_usage": usage.model_dump()
        })


def render_playground(
    service: UIService,
    models: list[str],
    config: InferenceConfig,
    context_window: int,
    system_prompt: str
):

    st.header("LLM Playground")

    model = st.selectbox(
        "Select Model",
        options=models,
        key="playground_model"
    )

    prompt = st.text_area(
        "User Prompt",
        height=150,
        placeholder="Enter your prompt...",
        key="playground_prompt"
    )

    col1, col2 = st.columns(2)

    generate = col1.button(
        "Generate Response",
        type="primary",
        key="generate_response"
    )

    clear = col2.button(
        "Clear Result",
        key="clear_playground"
    )

    if clear:
        st.session_state.pop("playground_result", None)
        return

    if generate:

        st.session_state.pop("playground_result", None)

        if not prompt.strip():
            st.warning("Please enter a prompt.")
            return

        st.subheader("Model Response")

        placeholder = st.empty()

        response = ""
        metrics = None

        try:

            with st.spinner("Generating response..."):

                for event in service.generate(
                    model=model,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    config=config,
                    context_window=context_window
                ):

                    if isinstance(event, str):
                        response += event
                        placeholder.markdown(response + "▌")

                    elif isinstance(event, InferenceMetrics):
                        metrics = event

            if metrics is None:
                raise RuntimeError("Inference metrics not received")

            placeholder.markdown(
                response or "*Empty response*"
            )

            st.session_state["playground_result"] = {
                "model": model,
                "prompt": prompt,
                "system_prompt": system_prompt,
                "config": config.model_dump(),
                "context_window": context_window,
                "response": response,
                "metrics": metrics
            }

            st.success("Response generated successfully.")

        except Exception as error:

            placeholder.empty()
            st.error(f"Inference failed: {error}")
            return

    result = st.session_state.get("playground_result")

    if result is None:
        return

    if not generate:

        st.subheader("Previous Model Response")

        st.markdown(
            result["response"] or "*Empty response*"
        )

    st.caption(f"Model: {result['model']}")

    render_metrics(result["metrics"])

    with st.expander("Request Configuration"):

        st.json({
            "model": result["model"],
            "prompt": result["prompt"],
            "system_prompt": result["system_prompt"],
            "context_window": result["context_window"],
            "config": result["config"]
        })


def render_benchmark_results(
    service: UIService,
    benchmark: dict
):

    results = benchmark["results"]

    if not results:
        st.warning("No benchmark results available.")
        return

    dataframe = pd.DataFrame(
        service.benchmark_rows(results)
    )

    st.subheader("Benchmark Results")

    fastest = min(
        results,
        key=lambda result: result.average_latency
    )

    highest_throughput = max(
        results,
        key=lambda result: result.average_tps
    )

    ttft_results = [
        result
        for result in results
        if result.average_ttft is not None
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Lowest Average Latency",
        f"{fastest.average_latency:.3f} s",
        fastest.model,
        delta_color="off"
    )

    col2.metric(
        "Highest Throughput",
        f"{highest_throughput.average_tps:.2f} TPS",
        highest_throughput.model,
        delta_color="off"
    )

    if ttft_results:

        fastest_ttft = min(
            ttft_results,
            key=lambda result: result.average_ttft
        )

        col3.metric(
            "Lowest Average TTFT",
            f"{fastest_ttft.average_ttft:.3f} s",
            fastest_ttft.model,
            delta_color="off"
        )

    else:
        col3.metric("Lowest Average TTFT", "N/A")

    col4.metric(
        "Total Measured Tokens",
        sum(result.total_tokens for result in results)
    )

    st.dataframe(
        dataframe,
        width="stretch",
        hide_index=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Average Latency")

        st.bar_chart(
            dataframe,
            x="Model",
            y="Avg Latency (s)"
        )

    with col2:

        st.subheader("Token Throughput")

        st.bar_chart(
            dataframe,
            x="Model",
            y="Avg TPS"
        )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Time to First Token")

        ttft_dataframe = dataframe.dropna(
            subset=["Avg TTFT (s)"]
        )

        if not ttft_dataframe.empty:

            st.bar_chart(
                ttft_dataframe,
                x="Model",
                y="Avg TTFT (s)"
            )

        else:
            st.info("TTFT measurements unavailable.")

    with col2:

        st.subheader("Token Consumption")

        st.bar_chart(
            dataframe,
            x="Model",
            y=[
                "Avg Input Tokens",
                "Avg Output Tokens"
            ],
            stack=False
        )

    st.subheader("Latency Range")

    st.bar_chart(
        dataframe,
        x="Model",
        y=[
            "Min Latency (s)",
            "Avg Latency (s)",
            "Max Latency (s)"
        ],
        stack=False
    )

    with st.expander("Benchmark Configuration"):

        st.json({
            key: value
            for key, value in benchmark.items()
            if key != "results"
        })

    with st.expander("Individual Inference Runs"):

        run_dataframe = pd.DataFrame(
            service.inference_run_rows(results)
        )

        st.dataframe(
            run_dataframe,
            width="stretch",
            hide_index=True
        )

    st.download_button(
        "Download Benchmark Results",
        data=dataframe.to_csv(index=False),
        file_name="benchmark_results.csv",
        mime="text/csv",
        key="download_benchmark"
    )


def render_benchmark(
    service: UIService,
    models: list[str],
    config: InferenceConfig,
    context_window: int,
    system_prompt: str
):

    st.header("Model Benchmarking")

    selected_models = st.multiselect(
        "Select Models",
        options=models,
        default=models,
        key="benchmark_models"
    )

    prompt = st.text_area(
        "Benchmark Prompt",
        value="Explain artificial intelligence in 50 words.",
        height=120,
        key="benchmark_prompt"
    )

    col1, col2 = st.columns(2)

    iterations = col1.number_input(
        "Iterations per Model",
        min_value=1,
        max_value=10,
        value=3,
        key="benchmark_iterations"
    )

    warmup_runs = col2.number_input(
        "Warmup Runs per Model",
        min_value=0,
        max_value=3,
        value=1,
        key="benchmark_warmup"
    )

    measured_requests = len(selected_models) * iterations

    warmup_requests = len(selected_models) * warmup_runs

    total_requests = measured_requests + warmup_requests

    col1, col2, col3 = st.columns(3)

    col1.metric("Measured Requests", measured_requests)

    col2.metric("Warmup Requests", warmup_requests)

    col3.metric("Total Requests", total_requests)

    col1, col2 = st.columns(2)

    run_benchmark = col1.button(
        "Run Benchmark",
        type="primary",
        key="run_benchmark"
    )

    clear = col2.button(
        "Clear Results",
        key="clear_benchmark"
    )

    if clear:
        st.session_state.pop("benchmark_results", None)
        return

    if run_benchmark:

        st.session_state.pop("benchmark_results", None)

        if not selected_models:
            st.warning("Select at least one model.")
            return

        if not prompt.strip():
            st.warning("Please enter a benchmark prompt.")
            return

        try:

            with st.spinner("Benchmarking models..."):

                results = service.benchmark(
                    models=selected_models,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    config=config,
                    iterations=iterations,
                    warmup_runs=warmup_runs,
                    context_window=context_window
                )

            if not results:
                st.warning("No benchmark results received.")
                return

            st.session_state["benchmark_results"] = {
                "results": results,
                "models": selected_models,
                "prompt": prompt,
                "system_prompt": system_prompt,
                "config": config.model_dump(),
                "context_window": context_window,
                "iterations": iterations,
                "warmup_runs": warmup_runs
            }

            st.success("Benchmark completed successfully.")

        except Exception as error:

            st.error(f"Benchmark failed: {error}")
            return

    if "benchmark_results" in st.session_state:

        render_benchmark_results(
            service,
            st.session_state["benchmark_results"]
        )


def main():

    st.set_page_config(
        page_title="LLM Playground and Benchmarking",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    configure_logging()

    st.title("LLM Playground and Model Benchmarking")

    st.caption(
        "Experiment with local LLMs, inference parameters, "
        "token usage and model performance."
    )

    service = UIService()

    try:

        models = service.list_models()

    except Exception as error:

        st.error(f"Unable to connect to Ollama: {error}")
        st.code("ollama serve")
        st.stop()

    if not models:

        st.warning("No Ollama models available.")
        st.code("ollama pull llama3.2:3b")
        st.stop()

    config, context_window, system_prompt = render_sidebar()

    page = st.radio(
        "Navigation",
        options=["Playground", "Benchmarking"],
        horizontal=True,
        label_visibility="collapsed",
        key="navigation"
    )

    st.divider()

    if page == "Playground":

        render_playground(
            service,
            models,
            config,
            context_window,
            system_prompt
        )

    elif page == "Benchmarking":

        render_benchmark(
            service,
            models,
            config,
            context_window,
            system_prompt
        )


if __name__ == "__main__":
    main()
