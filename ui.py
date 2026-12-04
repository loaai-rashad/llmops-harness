"""
Web UI for the harness (Streamlit).

Run locally:  uv run streamlit run ui.py      -> opens http://localhost:8501

Tabs:
  💬 Chat         - talk to any model; every message is traced in Langfuse
  🧪 Run harness  - run the 12-question dataset on a model and grade it live
  📊 Compare runs - all past runs and their average scores
"""
import datetime as dt
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client

from app import answer_question
from evaluators import average_scores, contains_answer, llm_judge

DATASET_NAME = "qa-basics"
EXPERIMENT_NAME = "qa-harness"
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "allam-2-7b"]
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

st.set_page_config(page_title="LLM Eval Harness", page_icon="🧪", layout="wide")
langfuse = get_client()


# ---------- Optional password gate (set APP_PASSWORD when the app is public) ----------
def check_password() -> bool:
    password = os.getenv("APP_PASSWORD")
    if not password or st.session_state.get("authed"):
        return True
    entered = st.text_input("Password", type="password")
    if entered == password:
        st.session_state.authed = True
        st.rerun()
    elif entered:
        st.error("Wrong password")
    return False


if not check_password():
    st.stop()


@st.cache_data(ttl=3600)
def project_url() -> str:
    project_id = langfuse.api.projects.get().data[0].id
    return f"{LANGFUSE_HOST}/project/{project_id}"


st.title("🧪 LLM Evaluation Harness")
st.caption(f"Dataset **{DATASET_NAME}** · models served by Groq · traces & scores in Langfuse")

tab_chat, tab_run, tab_compare = st.tabs(["💬 Chat", "🧪 Run harness", "📊 Compare runs"])


# ---------- Tab 1: Chat ----------
with tab_chat:
    chat_model = st.selectbox("Model", MODELS, key="chat_model")
    st.caption("Each message is answered on its own (no memory of earlier messages), "
               "exactly how the harness tests the app.")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if question := st.chat_input("Ask the model something…"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                answer = answer_question(question, model=chat_model)
            st.markdown(answer)
            st.caption(f"_{chat_model}_")
        st.session_state.messages.append({"role": "assistant", "content": answer})
        langfuse.flush()

    if st.session_state.messages and st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ---------- Tab 2: Run the harness ----------
with tab_run:
    run_model = st.selectbox("Model to test", MODELS, key="run_model")
    st.write("Runs all dataset questions on this model, then grades every answer with "
             "**contains_answer** (rule) and **llm_judge** (gpt-oss-120b).")

    if st.button("▶ Run harness", type="primary"):
        run_name = f"{run_model.split('/')[-1]}-ui-{dt.datetime.now():%m%d-%H%M%S}"
        dataset = langfuse.get_dataset(DATASET_NAME)

        with st.spinner(f"Running {len(dataset.items)} questions on {run_model}… (~30 s)"):
            result = dataset.run_experiment(
                name=EXPERIMENT_NAME,
                run_name=run_name,
                description=f"Model: {run_model} (from web UI)",
                task=lambda *, item, **kw: answer_question(item.input["question"], model=run_model),
                evaluators=[contains_answer, llm_judge],
                run_evaluators=[average_scores],
                max_concurrency=3,
                metadata={"model": run_model},
            )
        langfuse.flush()

        st.success(f"Run **{run_name}** finished")
        summary = {e.name: e for e in result.run_evaluations}
        c1, c2 = st.columns(2)
        for col, key, label in [(c1, "llm_judge_avg", "LLM judge"),
                                (c2, "contains_answer_avg", "Rule (contains)")]:
            if key in summary:
                col.metric(label, f"{summary[key].value:.0%}", summary[key].comment, delta_color="off")

        rows = []
        for r in result.item_results:
            scores = {e.name: e for e in r.evaluations}
            judge = scores.get("llm_judge")
            rule = scores.get("contains_answer")
            rows.append({
                "Question": r.item.input["question"],
                "Expected": r.item.expected_output["answer"],
                "Answer": r.output,
                "Judge": "✅" if judge and judge.value == 1 else "❌",
                "Rule": "✅" if rule and rule.value == 1 else "❌",
                "Judge reason": judge.comment if judge else "",
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        if result.experiment_url:
            st.link_button("Open this run in Langfuse", result.experiment_url)


# ---------- Tab 3: Compare runs ----------
with tab_compare:
    st.write("Every run of the harness, newest first. The run averages are what you compare.")
    if st.button("🔄 Refresh"):
        st.rerun()

    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=90)
    runs = langfuse.api.experiments.list(from_start_time=since, fields="core,scores", limit=50).data
    base = project_url()
    rows = []
    for run in runs:
        scores = {s.name: s.value for s in (run.scores or [])}
        if "llm_judge_avg" not in scores:  # skip runs without grading (e.g. the first test run)
            continue
        rows.append({
            "Run": run.name,
            "Model": (run.description or "").replace("Model: ", ""),
            "Started": run.start_time.strftime("%Y-%m-%d %H:%M"),
            "LLM judge": scores.get("llm_judge_avg"),
            "Rule (contains)": scores.get("contains_answer_avg"),
            "Langfuse": f"{base}/experiments/results?baseline={run.id}",
        })

    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(
            df, width="stretch", hide_index=True,
            column_config={
                "LLM judge": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "Rule (contains)": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
                "Langfuse": st.column_config.LinkColumn(display_text="open ↗"),
            },
        )
    else:
        st.info("No graded runs yet. Run the harness in the 🧪 tab first.")
