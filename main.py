import os
import subprocess
import time
import uuid
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown

from agent import RAGAgent
from schemas import AgentResponse
from tools import clear_case, predict_case, search_knowledge_base, validate_case

AGENT_NAME = "CredWise"
console = Console()


def collect_user_query():
    while True:
        q = console.input("\n[bold green]🙎 (You):[/bold green]\n").strip()

        if q.lower() in {"q", "quit"}:
            break

        yield q


def display(res: AgentResponse, rps: int = 4) -> None:
    tools_str = (
        ""
        if not res.tool_calls
        else "###### *tool calls: "
        + ", ".join(f"{n} [x{c}]" for n, c in res.tool_calls.items())
        + "*"
    )

    console.print(f"\n🤖 ({AGENT_NAME or 'AI'}):", style="yellow")

    content = ""

    with Live(Markdown(""), console=console, refresh_per_second=rps) as live:
        for char in res.content:
            content += char
            live.update(Markdown(content))

    if tools_str:
        print()
        console.print(Markdown(tools_str))


def main() -> None:
    system_prompt = (Path(Path.cwd()) / "docs" / "agent_prompt.txt").read_text()
    thread_id = str(uuid.uuid4())
    rag = RAGAgent(
        system_prompt,
        thread_id,
        name=AGENT_NAME,
        tools=[predict_case, validate_case, clear_case, search_knowledge_base],
    )

    console.print("Clearing terminal and starting chat enviromemnt..", style="blue")
    time.sleep(0.8)

    subprocess.run(
        ["cls"] if os.name == "nt" else ["clear"],
        shell=os.name == "nt",
        check=False,
    )

    console.print(Markdown("###### ***Type 'q' or 'quit' to end the chat***\n\n"))
    display(rag.ask("Introduce yourself"), rps=12)

    for q in collect_user_query():
        res = rag.ask(q)
        display(res, rps=1)

    display(rag.ask("User wants to end conversation, say your goodbye"), rps=12)


if __name__ == "__main__":
    main()
