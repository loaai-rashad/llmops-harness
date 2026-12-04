"""
Step 3: upload our test cases (the "exam") to Langfuse as a dataset.

Safe to run more than once: each item has a fixed id, so re-running updates
items instead of creating duplicates.
"""
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client

DATASET_NAME = "qa-basics"

# Each test case: input (what we ask) + expected_output (the correct answer).
# metadata.category lets us later see WHICH kind of question the model is weak at.
ITEMS = [
    # easy facts
    ("What is the capital of Egypt?", "Cairo", "geography"),
    ("What is the capital of Australia?", "Canberra", "geography"),  # common trap: Sydney
    ("Which planet is known as the Red Planet?", "Mars", "science"),
    ("What is the chemical symbol for gold?", "Au", "science"),
    ("Who wrote 'Romeo and Juliet'?", "William Shakespeare", "literature"),
    ("In which year did World War II end?", "1945", "history"),
    # math / reasoning (small models often slip here)
    ("What is 17 multiplied by 23?", "391", "math"),
    ("If a train travels 120 km in 1.5 hours, what is its average speed in km/h?", "80", "math"),
    ("How many times does the letter 'r' appear in the word 'strawberry'?", "3", "reasoning"),
    ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in dollars?", "0.05", "reasoning"),
    # Arabic (multilingual check)
    ("ما هي عاصمة المملكة العربية السعودية؟", "الرياض", "arabic"),
    ("كم عدد أيام الأسبوع؟", "7", "arabic"),
]


def main():
    langfuse = get_client()

    langfuse.create_dataset(
        name=DATASET_NAME,
        description="Small general Q&A set for the LLMOps course harness",
    )

    for i, (question, answer, category) in enumerate(ITEMS, start=1):
        langfuse.create_dataset_item(
            id=f"{DATASET_NAME}-{i:02d}",  # fixed id -> re-running updates, not duplicates
            dataset_name=DATASET_NAME,
            input={"question": question},
            expected_output={"answer": answer},
            metadata={"category": category},
        )

    langfuse.flush()
    print(f"Uploaded {len(ITEMS)} items to dataset '{DATASET_NAME}'")


if __name__ == "__main__":
    main()
