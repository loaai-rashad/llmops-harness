# LLM Evaluation Harness (Langfuse + Groq)

Runs an LLM app over a fixed dataset, grades every answer automatically
(rule-based `contains_answer` + LLM-as-a-judge), and records each model/prompt
version as a run in Langfuse so runs can be compared.

| File | Role |
|---|---|
| `app.py` | App under test: `answer_question(question, model)` (any OpenAI-compatible model) |
| `create_dataset.py` | Uploads the 12 test cases to Langfuse dataset `qa-basics` |
| `run_experiment.py` | Runs the dataset through the app and grades it (one named run) |
| `evaluators.py` | Graders: `contains_answer`, `llm_judge`, run-level `average_scores` |
| `ui.py` | Streamlit web UI: chat, run harness, compare runs |

## Run locally

```bash
cp .env.example .env            # fill in your keys
uv run python create_dataset.py # once
uv run python run_experiment.py # CLI run (MODEL=... to change model)
uv run streamlit run ui.py      # web UI on http://localhost:8501
```
