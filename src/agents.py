import sys
from deepagents import create_deep_agent
from langgraph.checkpoint.memory import MemorySaver
from src.llm import get_llm
from src.tools import web_search
from src.logger import logger
from src.exception import CustomException


def build_research_agent(checkpointer=None):
    """
    Builds the compiled Deep Agent with:
    - An isolated 'research_assistant' sub-agent equipped with DuckDuckGo search
    - Built-in virtual filesystem tools (write_file, read_file, edit_file, ls)
    - Human-in-the-Loop (HITL) interrupt before any file write/edit
    """
    try:
        llm = get_llm()
        memory = checkpointer or MemorySaver()

        # 1. Define the isolated Sub-Agent (dictionary spec)
        research_subagent = {
            "name": "research_assistant",
            "description": (
                "Delegates live web research. Call this sub-agent to gather "
                "up-to-date facts, benchmarks, and sources on a topic."
            ),
            "system_prompt": (
                "You are an expert web researcher. Use the 'web_search' tool to "
                "gather accurate, current information on the assigned topic. "
                "Return a concise, well-cited factual summary with source URLs."
            ),
            "tools": [web_search],
        }

        # 2. Create the Main Deep Agent Harness
        agent = create_deep_agent(
            model=llm,
            system_prompt=(
                "You are a Lead Research Analyst. Follow this exact workflow:\n"
                "1. Delegate web research to the 'research_assistant' sub-agent.\n"
                "2. Synthesize the findings into a structured, executive-ready Markdown report "
                "with headings, key takeaways, and a Sources section.\n"
                "3. Save the report using the 'write_file' tool as 'research_report.md'.\n"
                "4. After saving, provide a brief summary of what was written."
            ),
            subagents=[research_subagent],
            interrupt_on={
                "write_file": True,
                "edit_file": True,
            },
            checkpointer=memory,  # Required for Human-in-the-Loop interrupts
        )

        logger.info("Deep Agent Research Workspace initialized successfully.")
        return agent

    except Exception as e:
        raise CustomException(e, sys)