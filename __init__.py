"""Generic Agent Framework - A domain-agnostic agentic system based on LangGraph.

This framework provides a reusable architecture for building AI agents that can:
- Execute multi-language code (Python, R, Bash)
- Dynamically manage tools, data, and software resources
- Retrieve relevant tools using vector or LLM-based search
- Self-critique and iterate on solutions
- Maintain conversation state and memory

The framework is designed to be domain-agnostic, allowing you to create
specialized agents for any domain by subclassing BaseAgent and providing
domain-specific tools, data, and prompts.
"""

from agent_framework.core_agent import BaseAgent
from agent_framework.state import AgentState
from agent_framework.tool_registry import ToolRegistry
from agent_framework.tool_retriever import ToolRetriever

__version__ = "0.1.0"

__all__ = [
    "BaseAgent",
    "AgentState",
    "ToolRegistry",
    "ToolRetriever",
]
