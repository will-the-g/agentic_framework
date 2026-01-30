"""Historical Execution Graph for client-facing reliability.

This module stores sequences of successful node executions as deterministic paths.
It enables:
- Rerunning successful prompts via stored execution paths
- Advisory fallback paths if a node fails
- Vector-based retrieval of past execution paths for similar prompts
- GNN-based path suggestions (stub for future enhancement)

Key principles:
- Nodes themselves are immutable (defined in nodes.py)
- Graph only records completed execution sequences
- Control plane always validates suggested paths before execution
- All paths must have been previously successful
"""

import json
import os
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from abc import ABC, abstractmethod


class ExecutionPath:
    """Immutable record of a successful execution sequence.
    
    Attributes:
        prompt_hash: Hash of the original prompt/input
        node_sequence: Ordered list of node IDs that executed successfully
        timestamp: When this path was recorded
        metadata: Additional context (duration, success rate, etc.)
    """
    
    def __init__(
        self,
        prompt_hash: str,
        node_sequence: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Initialize an execution path.
        
        Args:
            prompt_hash: Hash of the prompt (immutable key)
            node_sequence: List of node IDs in execution order
            metadata: Optional metadata (duration, memory, etc.)
        """
        self.prompt_hash = prompt_hash
        self.node_sequence = node_sequence
        self.timestamp = datetime.utcnow().isoformat()
        self.metadata = metadata or {}
        self.metadata["created"] = self.timestamp
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize path to dictionary.
        
        Returns:
            Dictionary representation
        """
        return {
            "prompt_hash": self.prompt_hash,
            "node_sequence": self.node_sequence,
            "timestamp": self.timestamp,
            "metadata": self.metadata
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionPath":
        """Deserialize path from dictionary.
        
        Args:
            data: Dictionary with path data
            
        Returns:
            ExecutionPath instance
        """
        path = cls(
            prompt_hash=data["prompt_hash"],
            node_sequence=data["node_sequence"],
            metadata=data.get("metadata", {})
        )
        path.timestamp = data.get("timestamp", path.timestamp)
        return path


class PathStorage:
    """Persistent storage for execution paths.
    
    Manages file-based storage of execution paths as JSON for
    client accessibility and durability.
    """
    
    def __init__(self, storage_dir: str = "./execution_paths"):
        """Initialize path storage.
        
        Args:
            storage_dir: Directory to store execution path JSON files
        """
        self.storage_dir = storage_dir
        if not os.path.exists(storage_dir):
            os.makedirs(storage_dir)
        
        self.index_path = os.path.join(storage_dir, "index.json")
        self._load_index()
    
    def _load_index(self) -> None:
        """Load the index of all stored paths from disk.
        
        The index maps prompt_hash -> list of execution paths.
        """
        if os.path.exists(self.index_path):
            try:
                with open(self.index_path, "r") as f:
                    self.index: Dict[str, List[Dict[str, Any]]] = json.load(f)
            except Exception as e:
                print(f"Warning: Could not load index: {e}")
                self.index: Dict[str, List[Dict[str, Any]]] = {}
        else:
            self.index: Dict[str, List[Dict[str, Any]]] = {}
    
    def _save_index(self) -> None:
        """Persist the index to disk."""
        try:
            with open(self.index_path, "w") as f:
                json.dump(self.index, f, indent=2)
        except Exception as e:
            print(f"Warning: Could not save index: {e}")
    
    def store_path(self, path: ExecutionPath) -> bool:
        """Store an execution path persistently.
        
        Args:
            path: ExecutionPath to store
            
        Returns:
            True if successful
        """
        try:
            prompt_hash = path.prompt_hash
            
            # Initialize hash entry if needed
            if prompt_hash not in self.index:
                self.index[prompt_hash] = []
            
            # Add path to index
            self.index[prompt_hash].append(path.to_dict())
            self._save_index()
            
            print(f"Stored execution path for prompt {prompt_hash[:8]}...")
            return True
        except Exception as e:
            print(f"Error storing path: {e}")
            return False
    
    def get_paths_for_hash(self, prompt_hash: str) -> List[ExecutionPath]:
        """Retrieve all stored paths for a given prompt hash.
        
        Args:
            prompt_hash: Hash of the prompt
            
        Returns:
            List of ExecutionPath objects
        """
        if prompt_hash not in self.index:
            return []
        
        paths = []
        for path_dict in self.index[prompt_hash]:
            paths.append(ExecutionPath.from_dict(path_dict))
        return paths
    
    def get_all_paths(self) -> List[ExecutionPath]:
        """Retrieve all stored paths across all prompts.
        
        Returns:
            List of all ExecutionPath objects
        """
        all_paths = []
        for path_list in self.index.values():
            for path_dict in path_list:
                all_paths.append(ExecutionPath.from_dict(path_dict))
        return all_paths


class PathAdvisor(ABC):
    """Abstract base for path advisory strategies.
    
    Subclasses implement different strategies for suggesting
    fallback paths or new execution paths.
    """
    
    @abstractmethod
    def suggest_path(
        self,
        prompt_or_vector: Any,
        candidate_paths: List[ExecutionPath],
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[ExecutionPath]:
        """Suggest the best execution path.
        
        Args:
            prompt_or_vector: Original prompt or vector embedding
            candidate_paths: Available paths to choose from
            context: Additional context (current state, failures, etc.)
            
        Returns:
            Recommended ExecutionPath or None
        """
        pass


class SimplePathAdvisor(PathAdvisor):
    """Simple advisor: returns the most recent successful path.
    
    This is the MVP advisor that picks the most recently recorded
    successful path.
    """
    
    def suggest_path(
        self,
        prompt_or_vector: Any,
        candidate_paths: List[ExecutionPath],
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[ExecutionPath]:
        """Suggest the most recent path.
        
        Args:
            prompt_or_vector: Ignored in simple advisor
            candidate_paths: Available paths
            context: Ignored in simple advisor
            
        Returns:
            Most recent ExecutionPath or None if no candidates
        """
        if not candidate_paths:
            return None
        
        # Sort by timestamp (most recent first)
        sorted_paths = sorted(
            candidate_paths,
            key=lambda p: p.timestamp,
            reverse=True
        )
        return sorted_paths[0]


class GNNPathAdvisor(PathAdvisor):
    """Stub for GNN-based path advisory (future enhancement).
    
    Will use Graph Neural Networks to learn patterns in execution paths
    and recommend optimal paths for new prompts.
    
    For now, falls back to simple advisor.
    """
    
    def __init__(self):
        """Initialize GNN advisor (stub)."""
        self.simple_advisor = SimplePathAdvisor()
        print("GNN advisor initialized as stub - will use simple advisor")
    
    def suggest_path(
        self,
        prompt_or_vector: Any,
        candidate_paths: List[ExecutionPath],
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[ExecutionPath]:
        """Suggest path using GNN (stub).
        
        Currently delegates to simple advisor.
        TODO: Implement GNN-based scoring:
        - Learn node transition patterns from historical paths
        - Score candidate paths based on node sequence similarity
        - Consider context (current failures, node constraints)
        
        Args:
            prompt_or_vector: Prompt or embedding vector
            candidate_paths: Available paths
            context: Execution context
            
        Returns:
            Recommended ExecutionPath
        """
        # Stub: use simple advisor
        return self.simple_advisor.suggest_path(
            prompt_or_vector, candidate_paths, context
        )


class HistoricalExecutionGraph:
    """Client-facing execution graph for reliability and replayability.
    
    This module enables:
    1. Recording successful execution paths (node sequences)
    2. Retrieving fallback paths when execution fails
    3. Searching for similar paths based on prompt vectors
    4. Advisory path suggestions (simple for MVP, GNN-ready)
    
    Usage:
        graph = HistoricalExecutionGraph()
        
        # After successful execution
        path = ExecutionPath("prompt_hash_xyz", ["generate", "execute_tool", "end"])
        graph.add_path(path)
        
        # Before execution (to get fallback)
        fallback = graph.get_fallback_path("prompt_hash_xyz")
        
        # For similar prompts (vector-based)
        similar = graph.query_similar_path(prompt_embedding)
    """
    
    def __init__(
        self,
        storage_dir: str = "./execution_paths",
        advisor_type: str = "simple"
    ):
        """Initialize the historical execution graph.
        
        Args:
            storage_dir: Directory for persistent storage
            advisor_type: "simple" or "gnn" for path advisory
        """
        self.storage = PathStorage(storage_dir)
        
        # Initialize advisor
        if advisor_type == "gnn":
            self.advisor = GNNPathAdvisor()
        else:
            self.advisor = SimplePathAdvisor()
        
        print(f"HistoricalExecutionGraph initialized with {advisor_type} advisor")
    
    def add_path(
        self,
        prompt_hash: str,
        node_sequence: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Record a successful execution path.
        
        This should be called after an execution completes successfully.
        The control plane will have validated that all nodes executed
        without error.
        
        Args:
            prompt_hash: Hash of the original prompt
            node_sequence: Ordered list of node IDs that executed
            metadata: Optional metadata (duration, memory, etc.)
            
        Returns:
            True if path was stored successfully
        """
        path = ExecutionPath(prompt_hash, node_sequence, metadata)
        return self.storage.store_path(path)
    
    def get_fallback_path(self, prompt_hash: str) -> Optional[List[str]]:
        """Retrieve a fallback execution path for a prompt.
        
        If the current execution fails, this provides a previously
        successful node sequence that can be replayed.
        
        Args:
            prompt_hash: Hash of the prompt
            
        Returns:
            List of node IDs (fallback path) or None if no history
        """
        paths = self.storage.get_paths_for_hash(prompt_hash)
        if not paths:
            return None
        
        # Use advisor to pick best fallback
        recommended = self.advisor.suggest_path(prompt_hash, paths)
        if recommended:
            return recommended.node_sequence
        
        return None
    
    def query_similar_path(
        self,
        prompt_vector: Any,
        context: Optional[Dict[str, Any]] = None,
        top_k: int = 3
    ) -> Optional[List[str]]:
        """Query for execution paths similar to a new prompt.
        
        Uses semantic similarity to find paths from previous prompts
        that are similar to the current one. This allows the system
        to bootstrap from prior successful executions.
        
        TODO: Implement vector similarity search:
        - Embed all historical prompts
        - Find top-k most similar prompts
        - Return execution path from most similar
        
        Currently returns None (stub for future implementation).
        
        Args:
            prompt_vector: Embedding vector of current prompt
            context: Execution context (failures, constraints)
            top_k: Number of similar paths to consider
            
        Returns:
            Recommended node sequence or None
        """
        # Stub: vector similarity not yet implemented
        # TODO: Use faiss, pinecone, or similar for vector search
        print(f"Vector search stub: would search {top_k} similar paths")
        
        # For now, return None to indicate no similar path found
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about stored execution paths.
        
        Returns:
            Dictionary with counts and summaries
        """
        all_paths = self.storage.get_all_paths()
        
        return {
            "total_paths": len(all_paths),
            "unique_prompts": len(self.storage.index),
            "avg_path_length": (
                sum(len(p.node_sequence) for p in all_paths) / len(all_paths)
                if all_paths
                else 0
            ),
            "timestamps": [p.timestamp for p in all_paths[:5]],  # Recent examples
        }


class ExecutionPathReplay:
    """Utility for replaying stored execution paths.
    
    Allows a control plane to re-execute a previously successful
    node sequence for client reliability.
    """
    
    def __init__(self, control_plane: Any):
        """Initialize replay utility.
        
        Args:
            control_plane: ControlPlane instance to use for execution
        """
        self.control_plane = control_plane
    
    def replay_path(
        self,
        node_sequence: List[str],
        state: Dict[str, Any]
    ) -> Tuple[bool, Dict[str, Any]]:
        """Replay a stored execution path against current state.
        
        The control plane will execute each node in sequence,
        validating constraints and handling failures as normal.
        
        Args:
            node_sequence: List of node IDs to execute in order
            state: Current agent state
            
        Returns:
            Tuple of (success, final_state)
        """
        current_state = state.copy()
        
        for node_id in node_sequence:
            print(f"Replaying node: {node_id}")
            
            # Execute via control plane (it validates everything)
            # This is a stub - actual implementation depends on
            # control plane's replay/execute interface
            try:
                # TODO: Implement via control_plane.execute_node(node_id, current_state)
                pass
            except Exception as e:
                print(f"Replay failed at node {node_id}: {e}")
                return False, current_state
        
        return True, current_state
