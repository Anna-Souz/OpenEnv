from pydantic import BaseModel, Field
from typing import List, Literal, Union, Dict, Any

class ActionQueryKB(BaseModel):
    action_type: Literal["query_kb"] = "query_kb"
    query: str = Field(description="Search the knowledge base for a specific keyword or phrase.")

class ActionAskUser(BaseModel):
    action_type: Literal["ask_user"] = "ask_user"
    question: str = Field(description="Ask the user a clarifying question to resolve ambiguity.")

class ActionIssueRefund(BaseModel):
    action_type: Literal["issue_refund"] = "issue_refund"
    amount: float = Field(description="The exact USD amount to refund.")
    transaction_id: str = Field(description="The exact transaction ID associated with the refund.")

class ActionEscalate(BaseModel):
    action_type: Literal["escalate"] = "escalate"
    department: Literal["billing", "technical", "fraud", "hardware"] = Field(description="The department to escalate the ticket to.")
    reason: str = Field(description="Reason for the escalation. Must include gathered context.")

class ActionResolve(BaseModel):
    action_type: Literal["resolve"] = "resolve"
    message: str = Field(description="Final resolution message sent to the user.")

# Combine into a discriminated union for easy parsing
Action = Union[ActionQueryKB, ActionAskUser, ActionIssueRefund, ActionEscalate, ActionResolve]


class Observation(BaseModel):
    ticket_id: str = Field(description="The unique ID of the current support ticket.")
    customer_message: str = Field(description="The user's original complaint or most recent reply.")
    last_action_result: str = Field(description="Output or system response from the immediate previous action.")
    conversation_history: List[str] = Field(description="Audit log of all actions taken and their results so far.")
    available_actions: List[str] = Field(description="List of action types available to the agent.")


class Reward(BaseModel):
    value: float = Field(description="The scalar float reward value.")
    reasoning: str = Field(description="Human-readable explanation of why this reward was assigned.")
