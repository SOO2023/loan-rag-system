from typing import NotRequired, TypedDict

import pandas as pd
from langchain.agents import AgentState
from langchain_core.documents import Document
from pydantic import BaseModel, Field, model_validator


class CaseDict(TypedDict):
    age: int
    income: float
    loan_amount: float
    credit_score: int
    employment_years: int
    num_dependants: int


class CaseSchema(BaseModel):
    age: int = Field(description="Applicant's age in years.", ge=1, le=100)
    income: float = Field(description="Applicant's monthly income.", gt=0)
    loan_amount: float = Field(description="Requested loan amount.", ge=1)
    credit_score: int = Field(description="Applicant's credit score.", ge=300, le=850)
    employment_years: int = Field(description="Number of years employed.", ge=0)
    num_dependants: int = Field(description="Number of financial dependants.", ge=0)

    @property
    def debt_ratio(self) -> float:
        """Calculate the loan amount as a proportion of annual income."""
        return round(self.loan_amount / (self.income * 12), 3)

    @property
    def case_df(self) -> pd.DataFrame:
        """Return the case as a DataFrame with the derived debit ratio."""
        return pd.DataFrame([{**self.model_dump(), "debt_ratio": self.debt_ratio}])

    @model_validator(mode="after")
    def validate_employment(self):
        if self.employment_years > self.age:
            raise ValueError("Employment years cannot exceed applicant age.")

        return self


class CaseResult(TypedDict):
    probability: float
    predicted_class: int
    predicted_label: str


class RAGState(AgentState):
    case_data: NotRequired[CaseDict]
    prediction_result: NotRequired[CaseResult]


class AgentResponse(BaseModel):
    content: str
    tool_calls: dict[str, int]


class ChunkResult(BaseModel):
    documents: list[Document]
    ids: list[str]
