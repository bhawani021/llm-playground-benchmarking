# LLM Playground Benchmarking

A Python command-line playground for experimenting with local language models through [Ollama](https://ollama.com/). It demonstrates zero-shot, one-shot, and few-shot prompting by classifying customer feedback as positive, negative, or neutral.

## Features

- Interactive customer-feedback classification
- Zero-shot prompting with instructions only
- One-shot prompting with one example
- Few-shot prompting with multiple examples
- Reusable `LLMClient` for Ollama text generation and chat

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

Make sure the Ollama service is running before starting the application. If it is not already running, start it in a separate terminal:

```bash
ollama serve
```

## Run

Start the interactive application:

```bash
uv run python main.py
```

Choose a prompting technique from the menu, then enter customer feedback. The application sends the prompt and selected examples to the local `llama3.2:3b` model and prints its classification:

1. **Zero-shot** — sends the classification instructions and feedback, without examples.
2. **One-shot** — includes one labeled example before the feedback.
3. **Few-shot** — includes multiple labeled examples before the feedback.

To use a different model in code, provide its name when creating `LLMClient` and download it with `ollama pull <model-name>`.

## Tests

Run the test suite:

```bash
uv run pytest -v
```

Run tests and display uncovered source lines in the terminal:

```bash
uv run pytest --cov=src --cov-report=term-missing
```

## Project structure

```text
.
├── main.py                 # Interactive command-line entry point
├── src/
│   └── llm_client.py       # Ollama-backed LLM client
├── tests/
│   └── test_llm_client.py  # Client unit tests
├── pyproject.toml          # Project metadata and dependencies
├── uv.lock                 # Locked dependency versions
└── .gitignore              # Local and generated files excluded from Git
```
