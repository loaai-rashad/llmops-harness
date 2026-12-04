"""
The app under test: a tiny question-answering "assistant".

The harness only needs one thing from this file: answer_question(question) -> str.
Which model runs inside is a setting (MODEL / BASE_URL), so the harness stays generic.
"""
import os

from dotenv import load_dotenv

load_dotenv()  # reads keys from .env into environment variables

# Langfuse's drop-in replacement for the openai library:
# same API, but every call is automatically logged to Langfuse as a "generation".
from langfuse import get_client, observe
from langfuse.openai import OpenAI

# --- Model settings: change these two lines to test a different provider/model ---
BASE_URL = "https://api.groq.com/openai/v1"  # any OpenAI-compatible API works
MODEL = os.getenv("MODEL", "openai/gpt-oss-20b")  # override: MODEL=... uv run python ...

SYSTEM_PROMPT = "You are a helpful assistant. Answer the question in one short sentence."

client = OpenAI(base_url=BASE_URL, api_key=os.environ["GROQ_API_KEY"])


@observe()  # creates a trace (the parent) around everything inside this function
def answer_question(question: str, model: str | None = None) -> str:
    response = client.chat.completions.create(
        model=model or MODEL,  # the UI can pick a model per request
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0,  # less randomness -> more repeatable results for testing
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    answer = answer_question("What is the capital of Egypt?")
    print("Answer:", answer)
    get_client().flush()  # send buffered traces to Langfuse before the script exits
