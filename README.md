# LLM Playground Benchmarking

A Python command-line playground for experimenting with local language models through [Ollama](https://ollama.com/).
Enter prompts, adjust inference settings, and review token usage. The README also includes zero-shot, one-shot, and
few-shot prompting examples.

## Features

- Interactive prompt-and-response chat
- Configurable system prompt and inference parameters
- Reusable `LLMClient` for Ollama text generation and chat
- Token usage and context-window reporting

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

Start the interactive application:

```bash
uv run python main.py
```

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
│   ├── inference_config.py # Validated inference parameter defaults
│   ├── token_usage.py      # Token usage and context-window information
│   └── llm_client.py       # Ollama-backed LLM client
├── tests/
│   ├── test_inference_config.py # Inference configuration tests
│   ├── test_token_usage.py      # Token usage tests
│   └── test_llm_client.py      # Client unit tests
├── pyproject.toml          # Project metadata and dependencies
├── uv.lock                 # Locked dependency versions
└── .gitignore              # Local and generated files excluded from Git
```

When you run the application, enter a prompt, an optional system prompt, and inference parameter values. Press Enter to
use each parameter's displayed default. The application sends these settings to the local `llama3.2:3b` model, then
prints its response and token usage.

## Prompting strategies

The “shot” count is the number of labeled examples given to the model before it classifies new feedback. Each strategy
uses the same instruction: classify the feedback as **Positive**, **Negative**, or **Neutral**, and return only the
label.

### Zero-shot

Zero-shot prompting gives the model instructions and the new feedback, but no examples. The model must apply the
instruction based on its existing knowledge.

```text
Instruction: Classify customer feedback as Positive, Negative, or Neutral.
             Return only the classification.
Feedback:    "The support team solved my issue quickly."
Output:      Positive
```

### One-shot

One-shot prompting adds one labeled example to show the model the expected format and task, followed by the feedback to
classify.

```text
Instruction: Classify customer feedback as Positive, Negative, or Neutral.
             Return only the classification.
Example:     "Excellent customer service." -> Positive
Feedback:    "My order arrived damaged."
Output:      Negative
```

### Few-shot

Few-shot prompting provides multiple labeled examples. These examples demonstrate different classes before the model
receives new feedback.

```text
Instruction: Classify customer feedback as Positive, Negative, or Neutral.
             Return only the classification.
Examples:    "Excellent customer service." -> Positive
             "My order arrived damaged." -> Negative
             "My order arrived today." -> Neutral
Feedback:    "The product works exactly as expected."
Output:      Positive
```

## Inference Parameters

Inference parameters control how an LLM selects tokens and generates a response.

### Default values and valid ranges

| Parameter     | Default | Valid range              | Purpose                       |
|---------------|--------:|--------------------------|-------------------------------|
| `temperature` |     0.7 | 0.0 to 2.0               | Controls randomness           |
| `top_k`       |      40 | 1 or greater             | Limits candidate count        |
| `top_p`       |     0.9 | Greater than 0 to 1      | Limits candidate probability  |
| `seed`        |      42 | 0 or greater             | Helps reproduce output        |
| `num_predict` |     512 | 1 or greater             | Limits output length          |

These ranges are defined by this project's `InferenceConfig`.

### Model weights and inference

- **Model weights:** Values learned during model training.
- **Inference:** Using a trained model to generate a response.
- **Inference parameters:** Settings that control how the response is generated.

Inference parameters do not change model weights.

### Example

For the prompt:

> I am feeling very ___

The model uses its weights to predict possible next tokens:

| Token   | Probability | Cumulative probability |
|---------|------------:|-----------------------:|
| happy   |         40% |                    40% |
| sad     |         25% |                    65% |
| tired   |         20% |                    85% |
| excited |         10% |                    95% |
| hungry  |          5% |                   100% |

Now, let's see how each parameter can affect token selection.

### 1. Top-K

Top-K controls how many of the most likely tokens the model can choose from.

| Top-K | Available choices                  |
|------:|------------------------------------|
|     1 | happy                              |
|     2 | happy, sad                         |
|     3 | happy, sad, tired                  |
|     4 | happy, sad, tired, excited         |
|     5 | happy, sad, tired, excited, hungry |

If `top_k=2`, the model can choose only `happy` or `sad`.

- Lower value: Fewer choices.
- Higher value: More choices.
- Minimum (1): Only the most likely token.
- Maximum (vocabulary size): All tokens are candidates before other filters.

**Remember:** How many tokens can I choose from?

### 2. Top-P

Top-P controls which tokens are available based on their combined probability.

| Top-P | Available choices                  | Combined probability |
|------:|------------------------------------|---------------------:|
|   0.4 | happy                              |                  40% |
|  0.65 | happy, sad                         |                  65% |
|  0.85 | happy, sad, tired                  |                  85% |
|  0.95 | happy, sad, tired, excited         |                  95% |
|   1.0 | happy, sad, tired, excited, hungry |                 100% |

With `top_p=0.65`, the model keeps `happy` (40%) and `sad` (25%). Together, they make up 65% of the probability.

- Lower value: Fewer choices.
- Higher value: More choices.
- Near zero: Usually only the most likely token remains.
- Maximum (1.0): Top-P does not remove choices.

**Remember:** Top-K counts tokens. Top-P adds their probabilities.

### 3. Temperature

Temperature controls how much randomness the model uses when choosing a token.

| Token   | Temperature 0 | Temperature 1 | Temperature 2 |
|---------|--------------:|--------------:|--------------:|
| happy   |          100% |           40% |         29.8% |
| sad     |            0% |           25% |         23.6% |
| tired   |            0% |           20% |         21.1% |
| excited |            0% |           10% |         14.9% |
| hungry  |            0% |            5% |         10.6% |

These probabilities are rounded examples and do not include other sampling filters.

- Temperature 0: Usually chooses `happy`, the most likely token.
- Temperature 1: Keeps the original probabilities.
- Temperature 2: Gives less likely tokens a better chance.

| Temperature | Behavior              |
|------------:|-----------------------|
|         0.0 | Most predictable      |
|         0.2 | Low randomness        |
|         0.7 | Moderate randomness   |
|         1.0 | Original distribution |
|         1.5 | High randomness       |
|         2.0 | Very high randomness  |

Higher temperature does not mean higher intelligence or accuracy.

**Remember:** How randomly should I choose a token?

### 4. Seed

Seed helps repeat the same random choices when the model and settings support it.

| Execution | Seed | Possible output |
|-----------|-----:|-----------------|
| Run 1     |   42 | happy           |
| Run 2     |   42 | happy           |
| Run 3     |  100 | sad             |
| Run 4     |  100 | sad             |

- Same seed: May help produce the same output.
- Different seed: May produce a different output.
- A smaller or larger seed does not mean lower or higher quality.

The same seed cannot guarantee the same output across different models, hardware, or runtimes.

**Remember:** Can I repeat the same random selection?

### 5. Num_predict

Num_predict controls the maximum number of new tokens the model can generate.

For the prompt:

> Tell me about AI.

| Num_predict | Possible response |
|------------:|-------------------|
|           1 | Artificial        |
|           5 | Artificial intelligence helps machines learn |
|          20 | Artificial intelligence helps machines learn from data, recognize patterns, make decisions and solve problems. |

- Lower value: Shorter maximum response.
- Higher value: Longer possible response.
- Minimum (1): At most one token.
- Higher limits: May take more time and computing power.

Tokens are not always complete words. The model can stop before it reaches the limit.

**Remember:** How many tokens can I generate?

### Summary

| Parameter     | Simple meaning                      | Lower value          | Higher value        |
|---------------|-------------------------------------|----------------------|---------------------|
| `top_k`       | Number of available choices         | Fewer choices        | More choices        |
| `top_p`       | Combined probability of choices     | Fewer choices        | More choices        |
| `temperature` | Randomness of selection             | More predictable     | More varied         |
| `seed`        | Starting point for random sampling  | No quality impact    | No quality impact   |
| `num_predict` | Maximum generated tokens            | Shorter output limit | Longer output limit |

### Recommended starting values

These are suggested starting values for experimentation, not guaranteed best settings:

| Parameter     | Classification | Coding | Chatbot | Creative writing |
|---------------|---------------:|-------:|--------:|-----------------:|
| `temperature` |            0.0 |    0.2 |     0.7 |              1.2 |
| `top_k`       |              1 |     20 |      40 |               80 |
| `top_p`       |            0.1 |    0.8 |     0.9 |             0.95 |
| `seed`        |             42 |     42 |      42 |               42 |
| `num_predict` |             32 |   2048 |     512 |             2048 |

### Key takeaway

- Model weights predict possible next tokens.
- Top-K and Top-P limit which tokens can be selected.
- Temperature changes how likely each token is.
- Seed may help repeat random choices.
- Num_predict sets the maximum response length.

This process repeats for each new token until the model stops. When parameters are combined, their exact processing order depends on the inference engine.

The interactive app asks for these settings, validates them with `InferenceConfig`, and passes them to Ollama.

## Token usage and context window

The interactive app reports how many tokens were used for the prompt and response:

- **Input tokens:** Tokens sent to the model.
- **Output tokens:** Tokens generated by the model.
- **Total tokens:** Input and output tokens added together.
- **Context window:** The maximum context size configured for the model. The app uses `4096`.
- **Remaining tokens:** Context-window size minus tokens used, with a minimum of zero.
- **Context utilization:** Total tokens used as a percentage of the context window. This may exceed 100% if the reported
  usage is larger than the configured window.

The interactive app uses `LLMClient.chat_stream()` to print the response as it arrives. The stream yields text chunks,
then a `TokenUsage` object with the counts. Store that object (for example, `usage = chunk`) to read its fields; do not
assign the `TokenUsage` class itself. `LLMClient.chat_with_usage()` is also available when you want the full response
and usage details together. You can set a different context window when creating the client:

```python
from src.llm_client import LLMClient

client = LLMClient(context_window=8192)
result = client.chat_with_usage("Explain how language models work.")

print(result.content)
print(result.token_usage.total_tokens)
print(result.token_usage.remaining_tokens)
```

If Ollama does not provide token counts, the client reports those counts as zero.
