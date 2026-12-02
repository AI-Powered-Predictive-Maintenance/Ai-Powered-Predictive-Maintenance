"""Maintenance Assistant (FR-LLM-01 / FR-LLM-02): grounded answers, control commands refused."""
import streamlit as st

from ui import components as ui

ui.setup_page("Maintenance Assistant", "Ask about a machine. Answers use only its RUL, anomaly score, alerts and top drivers; "
                                       "commands to operate equipment are refused (decision support only).")
c = ui.client()
v = ui.version()
fleet = ui.load_fleet(c, c.mode, v)
mid = ui.machine_picker(fleet)

state = st.session_state.setdefault(f"chat_{c.mode}_{mid}", {"session": None, "messages": []})
for message in state["messages"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("badge"):
            st.caption(message["badge"])

question = st.chat_input("Why is this machine at risk?")
if question:
    state["messages"].append({"role": "user", "content": question})
    if state["session"] is None:
        session = ui.call(c.create_chat_session, mid)
        state["session"] = session["session_id"] if session else None
    result = ui.call(c.ask_assistant, state["session"], question, mid) if state["session"] is not None else None
    if result:
        badge = {"cloud": "answered by the cloud model", "local": "answered by the local grounded model",
                 "guardrail": "blocked by the guardrail"}.get(result["model_used"], result["model_used"])
        state["messages"].append({"role": "assistant", "content": result["answer"], "badge": badge})
    st.rerun()

with st.sidebar:
    if st.button("Clear conversation", width="stretch"):
        state.update(session=None, messages=[])
        st.rerun()
