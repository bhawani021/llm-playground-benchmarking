# LLM Playground Benchmarking

A Python command-line playground for experimenting with local language models through [Ollama](https://ollama.com/).
Choose an installed model, enter a prompt, adjust inference settings, and review token usage and performance metrics.
The README also includes zero-shot, one-shot, and few-shot prompting examples.

## Features

- Streamlit web interface for the playground and benchmarks
- Discover and select installed Ollama models
- Interactive prompt-and-response chat
- Stream responses as the model generates them
- Configurable system prompt and inference parameters
- Reusable `LLMClient` for Ollama text generation and chat
- Token usage and context-window reporting
- Inference metrics, including latency, time to first token, and tokens per second
- Structured JSON logs for inference events
- Compare installed models with warm-up runs and repeated benchmarks

## Requirements

- Python 3.13.3 or later
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) installed and running

## Setup

Clone the repository and change into its directory, then install the project and its development dependencies:

```bash
uv sync
```

Download the default model:

```bash
ollama pull llama3.2:3b
```

Make sure the Ollama service is running before starting the application. If it is not already running, start it in a
separate terminal:

```bash
ollama serve
```

## Run

First make sure Ollama is running and at least one model is installed. Start the web interface from the repository root:

```bash
uv run streamlit run app.py
```

Streamlit prints a **Local URL**, usually `http://localhost:8501`, and normally opens it in your browser. If it does
not, copy that URL into a browser.

### Use the Playground

1. In the sidebar, choose the system prompt and inference settings: temperature, Top-K, Top-P, seed, context window,
   and maximum output tokens.
2. Select an installed model, enter a prompt, and click **Generate Response**.
3. Read the streamed answer and review token usage, context utilization, latency, time to first token (TTFT), generation
   time, and tokens per second.
4. Use **Clear Result** to remove the saved response.

The maximum output-token setting is kept below the selected context window.

### Screenshots

**Playground**

![Streamlit playground showing inference settings and model prompt input](docs/images/streamlit-playground.png)

**Model benchmarking**

![Streamlit benchmarking page showing model selection and benchmark settings](docs/images/streamlit-benchmarking.png)

### Use Model Benchmarking

1. Open **Benchmarking** and select one or more installed models.
2. Enter a shared benchmark prompt and choose measured iterations (1–10) and warm-up runs (0–3).
3. Click **Run Benchmark**. Warm-up runs are excluded from the summary.
4. Compare the summary table and charts, inspect individual runs or configuration, and use **Download Benchmark Results**
   to save a CSV.

The terminal interface and benchmark command are also available:

```bash
uv run python main.py
uv run python benchmark.py
```

The terminal benchmark lets you select installed models by number or choose `all`, then enter a prompt, measured runs
(default `3`), and warm-up runs (default `1`). Warm-ups are excluded from results. It uses temperature `0.0`, Top-K
`40`, Top-P `0.9`, seed `42`, and a maximum of `128` output tokens. Install models you want to compare with
`ollama pull <model-name>` first.

### Reading benchmark results

Each row summarizes the measured runs for one model. Warm-up runs are excluded.

| Column          | Meaning                                                |
|-----------------|--------------------------------------------------------|
| Runs            | Number of measured runs                                |
| Avg Latency     | Average time for a complete response                   |
| Avg TTFT        | Average time until the first response text             |
| Avg TPS         | Average output tokens per second after the first token |
| Min/Max Latency | Fastest and slowest complete response times            |
| Avg Output      | Average number of generated tokens                     |

The tool also identifies the model with the lowest average latency and the model with the highest average TPS. For a
more useful comparison, use the same prompt and run count for each model, and increase the number of runs if results
vary a lot.

## Tests

Run the test suite:

```bash
uv run pytest -v
```

For coverage:

```bash
uv run pytest --cov=src --cov-report=term-missing
```

## Project structure

```text
.
├── app.py, main.py, benchmark.py
├── src/
│   ├── llm_client.py, model_manager.py
│   ├── inference_config.py, inference_metrics.py, token_usage.py
│   ├── observability.py, logging_config.py
│   ├── benchmark_runner.py, benchmark_result.py
│   └── ui_service.py
├── tests/                  # Unit tests for app, UI, and model components
├── pyproject.toml, uv.lock
└── .gitignore
```

When you run the application, select one of the installed models, then enter a prompt, an optional system prompt, and
inference parameter values. Press Enter to use each parameter's displayed default. The response streams to the terminal;
when generation finishes, the app displays token usage and performance metrics.

## Prompting strategies

“Shot” means the number of labeled examples included before the task:

| Strategy  | Prompt content                                           |
|-----------|----------------------------------------------------------|
| Zero-shot | Instructions and new feedback; no examples               |
| One-shot  | Instructions, one labeled example, and new feedback      |
| Few-shot  | Instructions, several labeled examples, and new feedback |

Example instruction: “Classify this feedback as Positive, Negative, or Neutral. Return only the label.” Adding examples
shows the model the expected labels and format.

## Inference Parameters

Inference parameters control how an LLM selects tokens and generates a response.

### Default values and valid ranges

| Parameter     | Default | Valid range         | Purpose                      |
|---------------|--------:|---------------------|------------------------------|
| `temperature` |     0.7 | 0.0 to 2.0          | Controls randomness          |
| `top_k`       |      40 | 1 or greater        | Limits candidate count       |
| `top_p`       |     0.9 | Greater than 0 to 1 | Limits candidate probability |
| `seed`        |      42 | 0 or greater        | Helps reproduce output       |
| `num_predict` |     512 | 1 or greater        | Limits output length         |

These ranges are defined by this project's `InferenceConfig`.

### Model weights and inference

Training changes model weights. Inference uses those learned values to answer a prompt. Inference parameters change how
tokens are selected or how long the answer can be; they do not change the weights.

### Example

For the prompt:

> I am feeling very ___

The model uses its learned weights to assign probabilities to possible next tokens:

| Token   | Probability |
|---------|------------:|
| happy   |         40% |
| sad     |         25% |
| tired   |         20% |
| excited |         10% |
| hungry  |          5% |

### 1. Top-K

Top-K keeps only the K most likely tokens. For example, `top_k=2` leaves `happy` and `sad` as choices.
Lower values mean fewer choices; `top_k=1` keeps only the top choice. This project's config accepts values of 1 or more.

### 2. Top-P

Top-P keeps the most likely tokens until their probabilities add up to the selected threshold. For example,
`top_p=0.65` keeps `happy` (40%) and `sad` (25%). Lower values usually mean fewer choices; `top_p=1.0` removes no
tokens. Top-K counts candidates, while Top-P uses their combined probability.

### 3. Temperature

Temperature controls how varied token choices are. Below `1.0` makes likely tokens more favored; `1.0` keeps the
original distribution; above `1.0` gives less likely tokens a better chance. `0.0` is usually most predictable.
Higher temperature does not make a model more accurate.

### 4. Seed

Seed initializes random sampling. Reusing the same seed may reproduce an answer with the same model and settings, but
does not guarantee identical results on every runtime or hardware. A larger seed does not mean better quality.

### 5. Num_predict

`num_predict` sets the maximum number of new tokens, not words. The model may stop earlier; a small limit can cut off
the answer, while a larger limit allows longer replies and may take more time.

### Recommended starting values

These are suggested starting values for experimentation, not guaranteed best settings:

| Parameter     | Classification | Coding | Chatbot | Creative writing |
|---------------|---------------:|-------:|--------:|-----------------:|
| `temperature` |            0.0 |    0.2 |     0.7 |              1.2 |
| `top_k`       |              1 |     20 |      40 |               80 |
| `top_p`       |            0.1 |    0.8 |     0.9 |             0.95 |
| `seed`        |             42 |     42 |      42 |               42 |
| `num_predict` |             32 |   2048 |     512 |             2048 |

The interactive app asks for these settings, validates them with `InferenceConfig`, and passes them to the selected
Ollama model.

## Token usage and context window

The interactive app reports how many tokens were used for the prompt and response:

- **Input tokens:** Tokens sent to the model.
- **Output tokens:** Tokens generated by the model.
- **Total tokens:** Input and output tokens added together.
- **Context window:** The maximum context size configured for the model. The app uses `4096`.
- **Remaining tokens:** Context-window size minus tokens used, with a minimum of zero.
- **Context utilization:** Total tokens used as a percentage of the context window. This may exceed 100% if the reported
  usage is larger than the configured window.

`LLMClient.chat_stream()` yields response text as it arrives, followed by a `TokenUsage` object. Store that object (for
example, `usage = chunk`) to read its fields; do not assign the `TokenUsage` class itself. The interactive app wraps
this client with `ObservableLLMClient`, which yields text chunks followed by an `InferenceMetrics` object containing
the token usage and performance measurements. `LLMClient.chat_with_usage()` is also available when you want the full
response and usage details together. You can set a different context window when creating the client:

```python
from src.llm_client import LLMClient

client = LLMClient(context_window=8192)
result = client.chat_with_usage("Explain how language models work.")

print(result.content)
print(result.token_usage.total_tokens)
print(result.token_usage.remaining_tokens)
```

If Ollama does not provide token counts, the client reports those counts as zero.

## Metrics and observability

For each inference, `ObservableLLMClient` measures:

| Metric                     | Meaning                                           |
|----------------------------|---------------------------------------------------|
| Request ID                 | Unique ID used to identify the request in logs    |
| Model                      | Selected model                                    |
| Total latency              | Time from request start until generation finishes |
| Time to first token (TTFT) | Time until the first non-empty response chunk     |
| Generation time            | Total latency minus TTFT                          |
| Tokens per second          | Estimated output generation rate                  |
| Token counts               | Input, output, and total tokens                   |
| Status                     | Whether inference completed or failed             |

The application logs `inference_started`, `inference_completed`, and `inference_failed` events as JSON. Each log
includes
a timestamp, log level, and applicable request details such as request ID, model, latency, and token counts.

### Tokens per second (TPS): a simple example

Suppose a response has five tokens, total latency is 3 seconds, and TTFT is 1 second. Generation takes `3 - 1 = 2`
seconds. The first token arrived during TTFT, leaving four tokens to count:

```text
TPS = (Completion tokens - 1) / (Total latency - TTFT)
    = (5 - 1) / (3 - 1)
    = 2 tokens per second
```

TPS is an approximate average after the first token; tokenization and timing vary. The app reports zero TPS when
generation time is zero.

## Model benchmarking

### Purpose and common metrics

Benchmarking compares models under the same conditions to help choose one that fits the application's needs for speed,
quality, and resource use.

These are common metrics for model comparisons. The current POC measures only some of them; see
[Current POC implementation](#current-poc-implementation-v18) for its supported scope.

| Metric           | What it measures                    | Usually preferred   |
|------------------|-------------------------------------|---------------------|
| Total latency    | Time for the complete request       | Lower               |
| TTFT             | Time until the first response token | Lower               |
| Generation time  | Time after the first token          | Lower               |
| TPS              | Tokens generated per second         | Higher              |
| Input tokens     | Tokens sent to the model            | Depends on the task |
| Output tokens    | Tokens generated by the model       | Depends on the task |
| Throughput       | Requests completed per unit of time | Higher              |
| Error rate       | Share of requests that fail         | Lower               |
| Memory use       | RAM or VRAM used                    | Lower               |
| Response quality | Accuracy and relevance of responses | Higher              |
| Inference cost   | Cost of running requests            | Lower               |

### Warm-ups and configuration

The first request can take longer while the model loads. Warm-up runs prepare it before measurement and are excluded
from the results. The POC runs models sequentially, with one warm-up and three measured runs by default. Measure
cold-start time separately if startup performance matters.

Use the same prompt and settings across models. The POC uses system prompt `You are a helpful assistant.`, temperature
`0.0`, Top-K `40`, Top-P `0.9`, seed `42`, maximum `128` output tokens, and context window `4096`. The benchmark prompt
is entered at runtime. Temperature `0.0` is more predictable but does not guarantee identical responses.

> The fastest model is not always the best. Choose based on the use case's needs for speed, quality, cost, resources,
security, and reliability.