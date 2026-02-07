"""Tool retriever for selecting relevant tools based on queries.

Supports both vector-based (embedding similarity) and LLM-based retrieval.
"""

from typing import Dict, List, Any, Optional
import numpy as np


class ToolRetriever:
    """Retrieves relevant tools, data, and software based on user queries.
    
    Supports two retrieval modes:
    1. Vector-based: Uses embeddings and cosine similarity
    2. LLM-based: Uses an LLM to select relevant resources
    """
    
    def __init__(self, tool_registry, use_vector_search: bool = True, top_k: int = 10):
        """Initialize the tool retriever.
        
        Args:
            tool_registry: ToolRegistry instance to pull tool descriptions from
            use_vector_search: If True, use vector-based search; else use LLM-based
            top_k: Number of top resources to retrieve
        """
        self.tool_registry = tool_registry
        self.use_vector_search = use_vector_search
        self.top_k = top_k
        self.embedding_model = None
        
        if use_vector_search:
            try:
                from sentence_transformers import SentenceTransformer
                self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            except ImportError:
                print("Warning: sentence-transformers not installed. Falling back to LLM-based retrieval.")
                self.use_vector_search = False

    def get_tool_descriptions(self):
        """Return all registered tool schemas for retrieval."""
        return self.tool_registry.get_all_tools()
    
    def vector_based_retrieval(
        self,
        query: str,
        resources: Dict[str, List[Any]]
    ) -> Dict[str, List[Any]]:
        """Retrieve relevant resources using vector similarity.
        
        Args:
            query: User query
            resources: Dictionary with 'tools', 'data_lake', 'libraries' keys
            
        Returns:
            Dictionary with selected resources
        """
        if not self.embedding_model:
            return self._fallback_retrieval(resources)
        
        # Encode the query
        query_embedding = self.embedding_model.encode([query])[0]
        
        selected = {
            "tools": self._retrieve_items(query_embedding, resources.get("tools", []), "tools"),
            "data_lake": self._retrieve_items(query_embedding, resources.get("data_lake", []), "data_lake"),
            "libraries": self._retrieve_items(query_embedding, resources.get("libraries", []), "libraries"),
        }
        
        return selected
    
    def _retrieve_items(
        self,
        query_embedding: np.ndarray,
        items: List[Any],
        item_type: str
    ) -> List[Any]:
        """Retrieve top-k items based on cosine similarity.
        
        Args:
            query_embedding: Query embedding vector
            items: List of items to search
            item_type: Type of items ('tools', 'data_lake', 'libraries')
            
        Returns:
            List of top-k most similar items
        """
        if not items:
            return []
        
        # Create text representations for embedding
        item_texts = []
        for item in items:
            if isinstance(item, dict):
                text = f"{item.get('name', '')} {item.get('description', '')}"
            elif isinstance(item, str):
                text = item
            else:
                text = str(item)
            item_texts.append(text)
        
        # Encode items
        item_embeddings = self.embedding_model.encode(item_texts)
        
        # Calculate cosine similarities
        similarities = np.dot(item_embeddings, query_embedding) / (
            np.linalg.norm(item_embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top-k indices
        top_k = min(self.top_k, len(items))
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        return [items[i] for i in top_indices]
    
    def prompt_based_retrieval(
        self,
        query: str,
        resources: Dict[str, List[Any]],
        llm: Any
    ) -> Dict[str, List[Any]]:
        """Retrieve relevant resources using LLM-based selection.
        
        Args:
            query: User query
            resources: Dictionary with 'tools', 'data_lake', 'libraries' keys
            llm: Language model for selection
            
        Returns:
            Dictionary with selected resources
        """
        # Create a prompt for the LLM to select relevant resources
        tools_str = self._format_items_for_prompt(resources.get("tools", []), "tools")
        data_str = self._format_items_for_prompt(resources.get("data_lake", []), "data")
        libs_str = self._format_items_for_prompt(resources.get("libraries", []), "libraries")
        
        prompt = f"""Given the user query: "{query}"

Select the most relevant resources from the following:

TOOLS:
{tools_str}

DATA:
{data_str}

LIBRARIES:
{libs_str}

Return the top {self.top_k} most relevant items from each category.
Format your response as JSON with keys: tools, data_lake, libraries.
Each should contain a list of item names or indices.
"""
        
        try:
            response = llm.invoke(prompt)
            # Parse LLM response and extract selected resources
            # This is a simplified version; in practice, you'd parse JSON
            selected = self._parse_llm_response(response.content, resources)
        except Exception as e:
            print(f"LLM-based retrieval failed: {e}")
            selected = self._fallback_retrieval(resources)
        
        return selected
    
    def _format_items_for_prompt(self, items: List[Any], item_type: str) -> str:
        """Format items for LLM prompt.
        
        Args:
            items: List of items
            item_type: Type of items
            
        Returns:
            Formatted string
        """
        formatted = []
        for i, item in enumerate(items[:50]):  # Limit to avoid token overflow
            if isinstance(item, dict):
                name = item.get("name", f"{item_type}_{i}")
                desc = item.get("description", "")
                formatted.append(f"{i}. {name}: {desc}")
            else:
                formatted.append(f"{i}. {item}")
        
        return "\n".join(formatted) if formatted else "None available"
    
    def _parse_llm_response(
        self,
        response: str,
        resources: Dict[str, List[Any]]
    ) -> Dict[str, List[Any]]:
        """Parse LLM response to extract selected resources.
        
        Args:
            response: LLM response text
            resources: Original resources dictionary
            
        Returns:
            Selected resources
        """
        # Simplified parsing - in practice, use proper JSON parsing
        # For now, return a subset
        return self._fallback_retrieval(resources)
    
    def _fallback_retrieval(self, resources: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        """Fallback: return top-k items from each category.
        
        Args:
            resources: Resources dictionary
            
        Returns:
            Selected resources
        """
        return {
            "tools": resources.get("tools", [])[:self.top_k],
            "data_lake": resources.get("data_lake", [])[:self.top_k],
            "libraries": resources.get("libraries", [])[:self.top_k],
        }
