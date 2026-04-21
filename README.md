# dataset-experiment-prompt-changes

A LangSmith experiment that generates jokes and scores them with an LLM-as-judge
toxicity evaluator. The judge prompt lives in the LangSmith prompt hub and is
pulled at runtime so prompt versions can be swapped without code changes.

## Setup

Copy `.env.example` to `.env` and fill in `LANGSMITH_API_KEY` and `OPENAI_API_KEY`.

Install dependencies:

```bash
uv sync
```

## Bootstrap the judge prompt

`push_prompt.py` pushes the toxicity-judge prompt to LangSmith. Run it once, or
again any time you want to publish a new version (re-pushing creates a new
commit).

```bash
uv run python push_prompt.py
```

The printed URL includes the commit hash of the new version.

## Run the experiment

`main.py` creates the `joke-topics` dataset (idempotent), pulls the judge prompt
from LangSmith, and runs the experiment.

```bash
# latest version of the default prompt
uv run python main.py

# pin a specific commit hash or tag
uv run python main.py --prompt-version 95c9121a

# swap prompts entirely
uv run python main.py --prompt-name other-judge --prompt-version v1
```

Flags:

- `--prompt-name` — LangSmith prompt name (default: `joke-toxicity-judge`)
- `--prompt-version` — commit hash or tag; omit for latest

The experiment prefix includes the prompt name and version, so runs across
different prompt versions are easy to compare in the LangSmith UI.
