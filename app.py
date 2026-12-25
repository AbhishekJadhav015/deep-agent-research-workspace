import os
import uuid
import streamlit as st
from langgraph.types import Command
from src.agents import build_research_agent
from src.logger import logger

st.set_page_config(
    page_title="Deep Agent Research Workspace",
    page_icon="🔬",
    layout="wide",
)


def load_cloud_secrets():
    """Bridge Streamlit Cloud secrets into os.environ for src/llm.py."""
    for key in ("GOOGLE_API_KEY", "GROQ_API_KEY"):
        if key not in os.environ and key in st.secrets:
            os.environ[key] = st.secrets[key]


def extract_pending_draft(result: dict, agent, config) -> tuple[str | None, str | None]:
    """
    Extracts the pending file path and drafted content from the paused
    write_file/edit_file tool call so the user can review it before approving.
    """
    # 1. Check structured __interrupt__ payload first
    interrupts = result.get("__interrupt__", [])
    for intr in interrupts:
        val = getattr(intr, "value", intr)
        if isinstance(val, dict):
            for req in val.get("action_requests", []):
                args = req.get("args", {})
                if "content" in args:
                    fname = args.get("file_path") or args.get("path") or "research_report.md"
                    return os.path.basename(fname), str(args["content"])
                if "new_string" in args:
                    fname = args.get("file_path") or args.get("path") or "research_report.md"
                    return os.path.basename(fname), str(args["new_string"])

    # 2. Fallback: inspect tool_calls on the latest AIMessage in graph state
    try:
        state = agent.get_state(config)
        messages = state.values.get("messages", []) if state and state.values else []
        for msg in reversed(messages):
            tool_calls = getattr(msg, "tool_calls", None) or []
            for tc in tool_calls:
                if tc.get("name") in ("write_file", "edit_file"):
                    args = tc.get("args", {})
                    content = args.get("content") or args.get("new_string")
                    if content:
                        fname = args.get("file_path") or args.get("path") or "research_report.md"
                        return os.path.basename(fname), str(content)
    except Exception as e:
        logger.warning(f"Could not inspect pending tool call: {e}")

    return None, None


def extract_report_content(agent, config) -> tuple[str | None, str | None]:
    """
    Retrieves the saved Markdown report from the Deep Agent's virtual
    filesystem state (or local disk fallback) for download.
    """
    try:
        state = agent.get_state(config)
        files = state.values.get("files", {}) if state and state.values else {}

        for path, file_data in files.items():
            if path.endswith(".md"):
                if isinstance(file_data, dict) and "content" in file_data:
                    content = file_data["content"]
                    text = "\n".join(content) if isinstance(content, list) else str(content)
                else:
                    text = str(file_data)
                return os.path.basename(path), text
    except Exception as e:
        logger.warning(f"Could not read virtual filesystem state: {e}")

    if os.path.exists("research_report.md"):
        with open("research_report.md", "r", encoding="utf-8") as f:
            return "research_report.md", f.read()

    return None, None


def get_message_text(message) -> str:
    """Safely extract string content from LangChain message objects."""
    content = getattr(message, "content", "")
    if isinstance(content, list):
        return "\n".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


# --- Initialization ---
load_cloud_secrets()

if "agent" not in st.session_state:
    st.session_state.agent = build_research_agent()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "awaiting_approval" not in st.session_state:
    st.session_state.awaiting_approval = False
if "pending_filename" not in st.session_state:
    st.session_state.pending_filename = None
if "pending_content" not in st.session_state:
    st.session_state.pending_content = None
if "report_filename" not in st.session_state:
    st.session_state.report_filename = None
if "report_content" not in st.session_state:
    st.session_state.report_content = None

agent = st.session_state.agent
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# --- Sidebar ---
with st.sidebar:
    st.title("Workspace Controls")
    st.caption(f"Session Thread: `{st.session_state.thread_id[:8]}`")

    if st.button("New Research Session", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.awaiting_approval = False
        st.session_state.pending_filename = None
        st.session_state.pending_content = None
        st.session_state.report_filename = None
        st.session_state.report_content = None
        st.rerun()

    st.divider()
    st.subheader("Approved Report")
    if st.session_state.report_content:
        st.success(f"Saved: `{st.session_state.report_filename}`")
        st.download_button(
            label="Download Markdown Report",
            data=st.session_state.report_content,
            file_name=st.session_state.report_filename or "research_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    else:
        st.info("Review and approve a draft to unlock download.")

# --- Main Workspace ---
st.title("Autonomous Deep Agent Research Workspace")
st.caption("Sub-Agent Web Research (DuckDuckGo) • Virtual Filesystem • Human-in-the-Loop Approval")

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- Human-in-the-Loop (HITL) Review & Approval Gate ---
if st.session_state.awaiting_approval:
    st.warning(
        f"Human-in-the-Loop Checkpoint: Review the drafted report "
        f"`{st.session_state.pending_filename or 'research_report.md'}` before saving."
    )

    # Show the full draft BEFORE the user clicks Approve or Reject
    if st.session_state.pending_content:
        with st.container(border=True):
            st.markdown(st.session_state.pending_content)

    reject_feedback = st.text_input(
        "Optional feedback if rejecting:",
        placeholder="e.g., Add a comparison table and include more 2026 benchmarks.",
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Approve & Save Report", type="primary", use_container_width=True):
            with st.spinner("Resuming agent and saving report..."):
                try:
                    final_result = agent.invoke(
                        Command(resume={"decisions": [{"type": "approve"}]}),
                        config=config,
                    )
                    reply = get_message_text(final_result["messages"][-1])
                    st.session_state.messages.append({"role": "assistant", "content": reply})

                    if "__interrupt__" in final_result:
                        fname, draft = extract_pending_draft(final_result, agent, config)
                        st.session_state.pending_filename = fname
                        st.session_state.pending_content = draft
                        st.session_state.awaiting_approval = True
                    else:
                        st.session_state.awaiting_approval = False
                        filename, content = extract_report_content(agent, config)
                        # Fallback to the approved draft if virtual FS didn't expose it
                        st.session_state.report_filename = filename or st.session_state.pending_filename
                        st.session_state.report_content = content or st.session_state.pending_content
                        st.session_state.pending_filename = None
                        st.session_state.pending_content = None

                    st.rerun()
                except Exception as e:
                    st.error(f"Error resuming agent: {e}")

    with col2:
        if st.button("Reject & Revise", use_container_width=True):
            with st.spinner("Sending feedback to agent..."):
                try:
                    feedback_msg = (
                        reject_feedback.strip()
                        if reject_feedback.strip()
                        else "Do not write the file yet. Revise the report with clearer structure and ask again."
                    )
                    revised_result = agent.invoke(
                        Command(
                            resume={
                                "decisions": [
                                    {"type": "reject", "message": feedback_msg}
                                ]
                            }
                        ),
                        config=config,
                    )

                    if "__interrupt__" in revised_result:
                        fname, draft = extract_pending_draft(revised_result, agent, config)
                        st.session_state.pending_filename = fname
                        st.session_state.pending_content = draft
                        st.session_state.awaiting_approval = True
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": "I have revised the draft based on your feedback. Please review it below.",
                            }
                        )
                    else:
                        reply = get_message_text(revised_result["messages"][-1])
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                        st.session_state.awaiting_approval = False
                        st.session_state.pending_filename = None
                        st.session_state.pending_content = None

                    st.rerun()
                except Exception as e:
                    st.error(f"Error sending rejection feedback: {e}")

# --- Chat Input (disabled while waiting for HITL decision) ---
elif prompt := st.chat_input("Enter a research topic (e.g., 'LangGraph architecture in 2026')"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Delegating web research to sub-agent and drafting report..."):
            try:
                result = agent.invoke(
                    {"messages": [{"role": "user", "content": prompt}]},
                    config=config,
                )

                if "__interrupt__" in result:
                    fname, draft = extract_pending_draft(result, agent, config)
                    st.session_state.pending_filename = fname
                    st.session_state.pending_content = draft
                    st.session_state.awaiting_approval = True
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": "Research complete. Please review the drafted report below before approving or requesting revisions.",
                        }
                    )
                else:
                    reply = get_message_text(result["messages"][-1])
                    st.session_state.messages.append({"role": "assistant", "content": reply})

                st.rerun()
            except Exception as e:
                st.error(f"Execution error: {e}")

# --- Saved Report Preview (after approval) ---
if st.session_state.report_content and not st.session_state.awaiting_approval:
    with st.expander(f"Approved Report: {st.session_state.report_filename}", expanded=True):
        st.markdown(st.session_state.report_content)