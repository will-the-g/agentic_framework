"""Tool registry for managing and organizing agent tools.

Provides a centralized system for registering, retrieving, and managing tools
that the agent can use during execution.
"""

import pandas as pd
from typing import Dict, List, Any, Optional


class ToolRegistry:
    """Registry for managing tools available to the agent.
    
    This class maintains a collection of tools with their schemas, allowing
    for efficient lookup and retrieval.
    """
    
    def __init__(self, module2api: Dict[str, List[Dict[str, Any]]] = None):
        """Initialize the tool registry.
        
        Args:
            module2api: Dictionary mapping module names to lists of tool schemas
        """
        self.tools: List[Dict[str, Any]] = []
        self.tool_name_to_id: Dict[str, int] = {}
        self.document_df: Optional[pd.DataFrame] = None
        
        if module2api:
            self._load_from_module2api(module2api)
    
    def _load_from_module2api(self, module2api: Dict[str, List[Dict[str, Any]]]):
        """Load tools from module2api dictionary.
        
        Args:
            module2api: Dictionary mapping module names to tool schemas
        """
        for module_name, tools in module2api.items():
            for tool in tools:
                # Ensure the tool has a module field
                if "module" not in tool:
                    tool["module"] = module_name
                self.register_tool(tool)
        
        # Build document dataframe for retrieval
        self._build_document_dataframe()
    
    def register_tool(self, tool_schema: Dict[str, Any]) -> int:
        """Register a new tool.
        
        Args:
            tool_schema: Tool schema with name, description, parameters, etc.
            
        Returns:
            The tool ID assigned to this tool
        """
        tool_id = len(self.tools)
        self.tools.append(tool_schema)
        
        tool_name = tool_schema.get("name", f"tool_{tool_id}")
        self.tool_name_to_id[tool_name] = tool_id
        
        return tool_id
    
    def get_tool_by_id(self, tool_id: int) -> Optional[Dict[str, Any]]:
        """Get a tool by its ID.
        
        Args:
            tool_id: The tool ID
            
        Returns:
            Tool schema or None if not found
        """
        if 0 <= tool_id < len(self.tools):
            return self.tools[tool_id]
        return None
    
    def get_tool_by_name(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """Get a tool by its name.
        
        Args:
            tool_name: The tool name
            
        Returns:
            Tool schema or None if not found
        """
        tool_id = self.tool_name_to_id.get(tool_name)
        if tool_id is not None:
            return self.get_tool_by_id(tool_id)
        return None
    
    def remove_tool_by_name(self, tool_name: str) -> bool:
        """Remove a tool by name.
        
        Args:
            tool_name: The tool name to remove
            
        Returns:
            True if tool was removed, False if not found
        """
        tool_id = self.tool_name_to_id.get(tool_name)
        if tool_id is None:
            return False
        
        # Remove from tools list (mark as None to preserve IDs)
        if 0 <= tool_id < len(self.tools):
            self.tools[tool_id] = None
            del self.tool_name_to_id[tool_name]
            return True
        
        return False
    
    def _build_document_dataframe(self):
        """Build a pandas DataFrame for document-based retrieval."""
        docs = []
        for tool_id, tool in enumerate(self.tools):
            if tool is not None:  # Skip removed tools
                # Create a text representation of the tool
                tool_text = f"Name: {tool.get('name', 'unknown')}\n"
                tool_text += f"Description: {tool.get('description', 'No description')}\n"
                tool_text += f"Module: {tool.get('module', 'unknown')}\n"
                
                docs.append([int(tool_id), tool_text])
        
        self.document_df = pd.DataFrame(docs, columns=["docid", "document_content"])
    
    def get_all_tools(self) -> List[Dict[str, Any]]:
        """Get all registered tools (excluding removed ones).
        
        Returns:
            List of tool schemas
        """
        return [tool for tool in self.tools if tool is not None]
    
    def get_tool_count(self) -> int:
        """Get the number of registered tools.
        
        Returns:
            Number of active tools
        """
        return len([tool for tool in self.tools if tool is not None])
