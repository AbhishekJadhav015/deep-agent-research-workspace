import uuid
from langgraph.types import Command
from src.agents import build_research_agent
from src.logger import logger


def run_cli_test():
    agent = build_research_agent()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    topic = "Top Agentic AI frameworks in 2026: LangGraph vs Deep Agents"
    print(f"\n--- Starting Research on: {topic} ---\n")

    # Step 1: Invoke agent (will pause when it tries to call write_file)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": f"Research and write a report on: {topic}"}]},
        config=config,
    )

    # Step 2: Check if the graph paused for Human-in-the-Loop approval
    if "__interrupt__" in result:
        print("\n[HITL INTERRUPT] The agent wants to write/edit a file.")
        decision = input("Approve file write? (y/n): ").strip().lower()

        if decision == "y":
            logger.info("User approved file write. Resuming graph...")
            final_result = agent.invoke(
                Command(resume={"decisions": [{"type": "approve"}]}),
                config=config,
            )
        else:
            logger.info("User rejected file write. Sending feedback...")
            final_result = agent.invoke(
                Command(
                    resume={
                        "decisions": [
                            {
                                "type": "reject",
                                "message": "Do not write the file. Just output the report in chat.",
                            }
                        ]
                    }
                ),
                config=config,
            )

        print("\n--- Final Agent Response ---\n")
        print(final_result["messages"][-1].content)
    else:
        print("\n--- Agent Completed Without Interrupt ---\n")
        print(result["messages"][-1].content)


if __name__ == "__main__":
    run_cli_test()