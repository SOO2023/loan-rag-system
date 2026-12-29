import random
from functools import lru_cache
from typing import Protocol

import numpy as np
import pandas as pd
from langchain.messages import ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command
from pydantic import ValidationError

from agent import RAGAgent
from schemas import CaseDict, CaseSchema, RAGState
from store import get_vectorstore

store = get_vectorstore()
retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": 5})


class ClassifierType(Protocol):
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


class DummyClassifier:
    def __init__(self):
        self._store = {}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        existing = self._store.get(f"predict_{X.to_string()}")
        if existing is not None:
            return existing

        res = np.array([random.randint(0, 1)])
        self._store[f"predict_{X.to_string()}"] = res
        return res

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        existing = self._store.get(f"predict_proba_{X.to_string()}")
        if existing is not None:
            return existing

        proba = random.uniform(0, 1)
        res = np.array([[proba, 1 - proba]])
        self._store[f"predict_proba_{X.to_string()}"] = res
        return res


@lru_cache(maxsize=1)
def _load_classifier(filename: str = "classifier.pkl") -> ClassifierType:
    return DummyClassifier()


@tool
def validate_case(case: CaseDict, runtime: ToolRuntime[RAGState]):
    """Validate and save a fictional applicant's loan case.

    Requires age, income, loan_amount, credit_score,
    employment_years, and num_dependants.

    Only successfully validated cases are saved.
    """

    try:
        validated_case = CaseSchema.model_validate(case)

    except ValidationError as exc:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=f"Invalid applicant case: {exc}",
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )

    return Command(
        update={
            "case_data": validated_case.model_dump(),
            "prediction_result": None,
            "messages": [
                ToolMessage(
                    content="Applicant case successfully validated and saved.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@tool
def predict_case(runtime: ToolRuntime[RAGState]) -> Command:
    """Predict the risk classification and estimated default amount
    using the applicant's case stored in agent state.

    Use this tool when the user explicitly requests a prediction.
    A valid applicant case must already exist in state.

    Note: Class 1 indicates higher estimated risk; Class 0 indicates lower estimated risk.
    These are risk categories, not default probabilities or guarantees. Predictions
    can be wrong and do not represent actual loan approval or rejection decisions.
    """

    case = runtime.state.get("case_data")

    if not case:
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="No applicant case is available. Please provide the six required inputs first.",
                        tool_call_id=runtime.tool_call_id,
                    )
                ]
            }
        )

    case_df = CaseSchema.model_validate(case).case_df
    classifier = _load_classifier()

    predicted_class = int(classifier.predict(case_df)[0])
    probability = float(classifier.predict_proba(case_df)[0][1])

    result = {
        "predicted_class": predicted_class,
        "probability": round(probability, 4),
        "predicted_label": "High Risk" if predicted_class == 1 else "Low Risk",
    }

    return Command(
        update={
            "prediction_result": result,
            "messages": [
                ToolMessage(content=str(result), tool_call_id=runtime.tool_call_id)
            ],
        }
    )


@tool
def clear_case(runtime: ToolRuntime[RAGState]) -> Command:
    """Clear the currently stored applicant case and prediction result.

    Use when the user explicitly asks to clear, reset, or remove
    their current applicant case.
    """
    return Command(
        update={
            "case_data": None,
            "prediction_result": None,
            "messages": [
                ToolMessage(
                    content="Applicant case and prediction result cleared.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


@lru_cache(maxsize=1000)
def _search_knowledge_base(query: str) -> str:
    docs = retriever.invoke(query)

    return "\n\n".join(
        f"{doc.page_content}\nCitation: {doc.metadata.get('citation')}" for doc in docs
    )


@tool
def search_knowledge_base(query: str, k: int = 3) -> str:
    """Search the loan knowledge base, including the Salary Advance FAQ
    and loan assessment guide, for relevant information.

    Use this tool to answer questions about loan products, eligibility,
    repayment terms, interest rates, fees, and loan assessment guidelines.

    Note: The Salary Advance FAQ describes published product terms, which may
    change. Do not present quoted rates, borrowing limits, or risk
    classifications as confirmation of an individual's current offer,
    eligibility, or approval. Direct users to Access Bank's official
    channels for current terms and individual offers.
    """

    return _search_knowledge_base(query.lower())


if __name__ == "__main__":
    rag = RAGAgent(
        tools=[validate_case, predict_case, clear_case, search_knowledge_base]
    )
    model = _load_classifier()
    case = {
        "age": 35,
        "income": 300000,
        "loan_amount": 1800000,
        "credit_score": 700,
        "employment_years": 7,
        "num_dependants": 2,
    }

    print(f"{' Test and predict valid case ':=^60}")
    print("\nChecking AgentState at initialization")
    state = rag.agent.get_state(rag.config)
    print("Case:", state.values.get("case_data"))
    print("Prediction:", state.values.get("prediction_result"))

    q = "Validate and save this fictional applicant case: " + ", ".join(
        f"{k} {v}" for k, v in case.items()
    )
    res = rag.ask(q)
    print(f"\nQuestion: {q}")
    print(f"Response: {res.content}\nTool Calls: {res.tool_calls}")

    q = "Predict the risk classification for the saved case."
    res = rag.ask(q)
    print(f"\nQuestion: {q}")
    print(f"Response: {res.content}\nTool Calls: {res.tool_calls}")

    df = CaseSchema.model_validate(case).case_df
    print(
        f"Model Result - Predicted Class: {model.predict(df)[0]} Probability: {model.predict_proba(df)[0][1]}"
    )

    print("\nChecking AgentState for updated info")
    state = rag.agent.get_state(rag.config)
    print("Case:", state.values.get("case_data"))
    print("Prediction:", state.values.get("prediction_result"))

    q = "Clear my case"
    res = rag.ask(q)
    print(f"\nQuestion: {q}")
    print(f"Response: {res.content}\nTool Calls: {res.tool_calls}")
    print("\nChecking AgentState after clear prompt")
    state = rag.agent.get_state(rag.config)
    print("Case:", state.values.get("case_data"))
    print("Prediction:", state.values.get("prediction_result"))

    print(f"\n{' Test invalid case ':=^60}")
    q = (
        "Validate this case: age -5, income 0, "
        "loan amount 1800000, credit score 700, "
        "employment years 7, num dependants 2."
    )
    res = rag.ask(q)
    print(f"Question: {q}")
    print(f"Response: {res.content}\nTool Calls: {res.tool_calls}")

    print(f"\n{' Test Knowledge Base Tool ':=^60}")
    q = "Types of digital loans for salary earners"
    res = search_knowledge_base.invoke(q)
    print(f"Query: {q}")
    for i, r in enumerate(res.split("\n\n"), 1):
        print(f"Result {i}. {r}")

    q = "what is debt ratio?"
    res = search_knowledge_base.invoke(q)
    print(f"\nQuery: {q}")
    for i, r in enumerate(res.split("\n\n"), 1):
        print(f"Result {i}. {r}")
