"""Agent state definitions for the generic agent framework.

This module defines the state structures used by the LangGraph workflow.
"""

from typing import TypedDict, Annotated, Sequence, Literal
from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages


class AgentState(TypedDict):
    """State for the agent workflow.
    
    Attributes:
        messages: Sequence of conversation messages between user, agent, and system
        next_step: Determines the next node in the workflow ("execute_tool", "generate", or "end")
                   Note: Code execution disabled - only predefined tools allowed
    """
    messages: Annotated[Sequence[BaseMessage], add_messages]
    next_step: Literal["execute_tool", "generate", "end"] | None
