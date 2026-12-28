import os
from collections import Counter
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import BaseTool
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from schemas import AgentResponse, RAGState

load_dotenv()


class RAGAgent:
    _checkpointer = InMemorySaver()

    def __init__(
        self,
        system_prompt: str | None = None,
        thread_id: str = "student-1",
        name: str = "",
        llm: ChatOpenAI | None = None,
        tools: list[BaseTool] | None = None,
    ):
        self.name = name
        self.system_prompt = (
            ((f"Your name is {name}. " if name else "") + system_prompt)
            if system_prompt
            else None
        )
        self.thread_id = thread_id
        self.config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        self.llm = llm or ChatOpenAI(
            api_key=os.getenv("API_KEY"),
            base_url="https://museglimmer30b.publicaai.com/v1",
            model="meta-models/Muse-Glimmer-30B",
            temperature=0,
        )
        self.agent = create_agent(
            self.llm,
            tools=tools or [],
            system_prompt=self.system_prompt,
            checkpointer=self._checkpointer,
            state_schema=RAGState,
        )

    def _get_tool_calls(self, messages: list[Any]) -> dict[str, int]:
        last_human_msg_index = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if messages[i].type == "human"
            ),
            len(messages),
        )
        return dict(
            Counter(
                call["name"]
                for message in messages[last_human_msg_index + 1 :]
                if message.type == "ai"
                for call in message.tool_calls
            )
        )

    def ask(self, question: str) -> AgentResponse:
        state = self.agent.invoke(
            {"messages": [HumanMessage(content=question)]}, config=self.config
        )
        messages = state["messages"]
        return AgentResponse(
            content=messages[-1].content, tool_calls=self._get_tool_calls(messages)
        )
