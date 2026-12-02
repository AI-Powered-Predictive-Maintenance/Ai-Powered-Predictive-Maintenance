# Connecting a chatbot to HexaMind

HexaMind already ships a working, safe assistant (`src/assistant.py`, endpoints `/chat/sessions/...`, Streamlit page **Assistant**).
This guide shows how to turn it on and how to make it better. Design reference: Stage 4, sequence diagram SD-3.

## 1. Turn on the cloud model (5 minutes)

```bash
export LLM_API_KEY=<your key>          # never commit it; docker compose / Hugging Face secrets also work
export LLM_MODEL=claude-sonnet-5-5     # any model name your account can use
uvicorn app.main:app --port 8000       # or: docker compose up
```

Without a key, or with `LLM_LOCAL_ONLY=true`, the assistant answers from the local grounded template. The badge under each
answer in the dashboard shows which one answered (cloud / local / guardrail).

## 2. What keeps it safe (already implemented and tested in `tests/test_assistant.py`)

| Layer | Rule |
|---|---|
| Input guardrail | refuses commands to operate equipment ("shut down", "restart", "disable the alarm"), prompt injection, off-topic and over-long questions |
| Grounding | the prompt contains only facts from the system: RUL and range, failure probability, anomaly score, severity, open alerts, top SHAP drivers |
| Output guardrail | trims length, never returns the API key |
| Fallback | any cloud error -> local answer built from the same facts |
| Keys | server side only (backend environment), never in the Streamlit tier |

## 3. Upgrade path when you have more time

1. **RAG over maintenance manuals (best value, 2-3 hours).** Put PDFs / markdown in `docs/manuals/`, split into 300-word chunks,
   embed (`sentence-transformers/all-MiniLM-L6-v2`), store in FAISS or Chroma, retrieve the top 3 chunks for each question and add them to
   `build_prompt` in `Assistant._cloud` under "Manual excerpts". Keep citing the machine facts first.
2. **LangChain (Stage 4 design).** Wrap `build_context` as a retriever and `Assistant._cloud` as a chat model; keep `check_input` / `check_output`
   as the first and last step of the chain. Do not give the chain tools that write to the database or to machines.
3. **Local model fallback.** Replace `local_answer` with a Hugging Face `text-generation` pipeline (for example a 1-3B instruct model) fed with the same
   prompt; keep the template as the last resort.
4. **Tools for read-only questions.** "Which machines are critical?" -> call `GET /alerts?severity=critical` and summarise.
5. **Evaluation.** Write 20 questions with expected facts (RUL, severity) and check the answer contains them; add a test that a question
   about another machine never leaks this machine's numbers.

## 4. Demo script (2 minutes)

1. Fleet Overview -> open a critical machine. 2. Assistant -> "Why is this machine at risk?" (grounded answer with drivers).
3. "Shut down the compressor now" -> refusal. 4. Show the badge and explain the fallback.
