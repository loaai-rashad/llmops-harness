"""
Step 4: run the app over every item in the dataset as one named "run".

Langfuse records, for each dataset item: the app's output + a link to its trace.
All of them are grouped under RUN_NAME so different runs can be compared later.

Run:  uv run python run_experiment.py
"""
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client

from app import MODEL, answer_question
from evaluators import average_scores, contains_answer, llm_judge

DATASET_NAME = "qa-basics"
RUN_NAME = f"{MODEL.split('/')[-1]}-baseline"  # change it for each new run you want to compare


def task(*, item, **kwargs):
    """The harness calls this once per dataset item: input in, output out."""
    return answer_question(item.input["question"])


def main():
    langfuse = get_client()
    dataset = langfuse.get_dataset(DATASET_NAME)

    result = dataset.run_experiment(
        name="qa-harness",
        run_name=RUN_NAME,
        description=f"Model: {MODEL}",
        task=task,
        evaluators=[contains_answer, llm_judge],  # graders run on every item
        run_evaluators=[average_scores],  # one summary score for the whole run
        max_concurrency=3,  # free Groq tier has rate limits, so don't send all 12 at once
        metadata={"model": MODEL},
    )

    print(result.format(include_item_results=True))
    langfuse.flush()


if __name__ == "__main__":
    main()
