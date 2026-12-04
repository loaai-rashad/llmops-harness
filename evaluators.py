"""
Step 5: the graders. Each evaluator looks at ONE item's output and returns a score.

Two kinds, on purpose, so you can compare them:
  1. contains_answer  - a simple rule: fast, free, deterministic, but literal.
  2. llm_judge        - a bigger LLM decides if the meaning matches: smart, but slower/costs calls.
Plus one run-level evaluator that averages the scores over the whole run.
"""
import os

from dotenv import load_dotenv
from langfuse import Evaluation
from openai import OpenAI  # plain client: we don't need traces of the grader itself

load_dotenv()

JUDGE_MODEL = "openai/gpt-oss-120b"  # bigger than the model under test
judge_client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=os.environ["GROQ_API_KEY"])


# ---------- 1. Rule-based evaluator ----------
def contains_answer(*, input, output, expected_output, **kwargs):
    """Score 1 if the expected answer text appears in the output (case-insensitive), else 0."""
    expected = expected_output["answer"].lower()
    passed = expected in (output or "").lower()
    return Evaluation(
        name="contains_answer",
        value=1.0 if passed else 0.0,
        comment=f"looked for '{expected}' in the output",
    )


# ---------- 2. LLM-as-a-judge evaluator ----------
JUDGE_PROMPT = """You are grading an AI assistant's answer to a question.

Question: {question}
Correct answer: {expected}
Assistant's answer: {output}

Is the assistant's answer correct? It counts as correct if it means the same as the
correct answer, even if worded differently (e.g. "Three" = "3", "$0.05" = "0.05").
Extra explanation is fine, but any wrong fact makes it incorrect.

Reply in exactly this format:
VERDICT: CORRECT or INCORRECT
REASON: <one short sentence>"""


def llm_judge(*, input, output, expected_output, **kwargs):
    """Ask a stronger model whether the output is correct. Score 1 or 0, with its reason."""
    response = judge_client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{
            "role": "user",
            "content": JUDGE_PROMPT.format(
                question=input["question"], expected=expected_output["answer"], output=output
            ),
        }],
        temperature=0,
    )
    reply = response.choices[0].message.content or ""
    correct = "VERDICT: CORRECT" in reply.upper()
    reason = reply.split("REASON:", 1)[-1].strip() if "REASON:" in reply else reply.strip()
    return Evaluation(name="llm_judge", value=1.0 if correct else 0.0, comment=reason)


# ---------- Run-level evaluator: one summary number per run ----------
def average_scores(*, item_results, **kwargs):
    """Average each score over all items -> e.g. llm_judge_avg = 0.92 (92% correct)."""
    results = []
    for name in ("contains_answer", "llm_judge"):
        values = [e.value for r in item_results for e in r.evaluations if e.name == name]
        if values:
            avg = sum(values) / len(values)
            results.append(Evaluation(
                name=f"{name}_avg", value=avg, comment=f"{sum(values):.0f}/{len(values)} correct"
            ))
    return results
