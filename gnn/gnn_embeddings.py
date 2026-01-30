"""GNN Training Pipeline for Historical Execution Graph.

OFFLINE ONLY - All computation happens during training, never at inference.

This module implements:
1. Graph construction from historical execution paths
2. GNN model training to learn node and path-prefix embeddings
3. Embedding persistence for inference use
4. Clear separation between training and inference artifacts

Design principle:
- Training: Learn meaningful representations of execution states and transitions
- Inference: Only lookup embeddings and traverse stored graph (no neural computation)

Key artifacts saved:
- node_embeddings: Dict[node_id -> np.ndarray]
- path_prefix_embeddings: Dict[tuple(node_sequence) -> np.ndarray]
- graph_metadata: Node counts, training config, versioning
- embedding_version: Timestamp for refreshing offline
"""

import json
import os
import hashlib
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Set
from datetime import datetime
from abc import ABC, abstractmethod


class ExecutionGraphBuilder:
    """Constructs a training graph from historical execution paths.
    
    Converts ExecutionPath records into networkx-compatible format
    suitable for GNN training. This builder is deterministic and
    reproducible.
    
    Attributes:
        nodes: Set of unique node IDs observed
        edges: Set of (src_node, dst_node) tuples from path sequences
        path_prefixes: All observed path prefixes up to length K
        node_to_paths: Maps node_id -> list of paths containing it
    """
    
    def __init__(self, max_prefix_length: int = 5):
        """Initialize graph builder.
        
        Args:
            max_prefix_length: Maximum prefix length to track
                              (e.g., max_prefix_length=3 stores prefixes
                               of length 1, 2, 3)
        """
        self.max_prefix_length = max_prefix_length
        
        self.nodes: Set[str] = set()
        self.edges: Set[Tuple[str, str]] = set()
        self.path_prefixes: Set[Tuple[str, ...]] = set()
        self.node_to_paths: Dict[str, List[Tuple[str, ...]]] = {}
        
        # Statistics for diagnostics
        self.path_count = 0
        self.duplicate_paths = 0
    
    def add_execution_path(self, node_sequence: List[str]) -> None:
        """Add a historical execution path to the graph.
        
        Args:
            node_sequence: Ordered list of node IDs that executed
        """
        if not node_sequence:
            return
        
        path_tuple = tuple(node_sequence)
        
        # Track nodes
        for node in node_sequence:
            self.nodes.add(node)
            if node not in self.node_to_paths:
                self.node_to_paths[node] = []
            self.node_to_paths[node].append(path_tuple)
        
        # Track edges (transitions)
        for i in range(len(node_sequence) - 1):
            src, dst = node_sequence[i], node_sequence[i + 1]
            self.edges.add((src, dst))
        
        # Track prefixes for path-level embeddings
        for length in range(1, min(self.max_prefix_length + 1, len(node_sequence) + 1)):
            prefix = tuple(node_sequence[:length])
            self.path_prefixes.add(prefix)
        
        self.path_count += 1
    
    def build_adjacency_list(self) -> Dict[str, List[str]]:
        """Build adjacency list from edges.
        
        Returns:
            Dict mapping node -> list of successor nodes
        """
        adj = {node: [] for node in self.nodes}
        for src, dst in self.edges:
            adj[src].append(dst)
        
        # Remove duplicates and sort for reproducibility
        for node in adj:
            adj[node] = sorted(list(set(adj[node])))
        
        return adj
    
    def build_reverse_adjacency_list(self) -> Dict[str, List[str]]:
        """Build reverse adjacency list (predecessors).
        
        Returns:
            Dict mapping node -> list of predecessor nodes
        """
        rev_adj = {node: [] for node in self.nodes}
        for src, dst in self.edges:
            rev_adj[dst].append(src)
        
        for node in rev_adj:
            rev_adj[node] = sorted(list(set(rev_adj[node])))
        
        return rev_adj
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the constructed graph.
        
        Returns:
            Dictionary with graph metrics
        """
        adj = self.build_adjacency_list()
        node_degrees = [len(adj[node]) for node in self.nodes]
        
        return {
            "unique_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "total_paths": self.path_count,
            "unique_prefixes": len(self.path_prefixes),
            "avg_node_degree": np.mean(node_degrees) if node_degrees else 0,
            "max_node_degree": max(node_degrees) if node_degrees else 0,
            "avg_path_length": (
                sum(len(p) for p in [list(p) for p in self.path_prefixes]) 
                / len(self.path_prefixes)
                if self.path_prefixes else 0
            ),
        }


class SimpleNodeEmbedder(ABC):
    """Abstract base for node embedding strategies.
    
    Different strategies for generating node embeddings:
    - Random: baseline, for testing
    - DegreeBased: embeddings based on graph structure
    - RandomWalk: based on transition statistics
    """
    
    @abstractmethod
    def embed_nodes(
        self,
        nodes: Set[str],
        graph: ExecutionGraphBuilder,
        embedding_dim: int
    ) -> Dict[str, np.ndarray]:
        """Compute embeddings for all nodes.
        
        Args:
            nodes: Set of node IDs
            graph: ExecutionGraphBuilder with structure
            embedding_dim: Embedding dimension
            
        Returns:
            Dict mapping node_id -> embedding vector
        """
        pass


class DegreeBasedEmbedder(SimpleNodeEmbedder):
    """Node embeddings based on graph structure (degree, betweenness, etc.).
    
    In-degree, out-degree, and normalized position in execution sequences
    form the core features. This captures the "role" of a node in the
    execution graph without expensive GNN computation.
    
    For a true GNN, this would be the pooled output after message passing.
    """
    
    def embed_nodes(
        self,
        nodes: Set[str],
        graph: ExecutionGraphBuilder,
        embedding_dim: int
    ) -> Dict[str, np.ndarray]:
        """Embed nodes using structural features.
        
        Args:
            nodes: Set of node IDs
            graph: ExecutionGraphBuilder
            embedding_dim: Target embedding dimension
            
        Returns:
            Dict mapping node_id -> embedding
        """
        adj = graph.build_adjacency_list()
        rev_adj = graph.build_reverse_adjacency_list()
        
        embeddings = {}
        
        for node in nodes:
            features = []
            
            # Feature 1: In-degree (normalized)
            in_degree = len(rev_adj.get(node, [])) / (len(nodes) + 1)
            features.append(in_degree)
            
            # Feature 2: Out-degree (normalized)
            out_degree = len(adj.get(node, [])) / (len(nodes) + 1)
            features.append(out_degree)
            
            # Feature 3: Is terminal (no outgoing edges)
            is_terminal = 1.0 if out_degree == 0 else 0.0
            features.append(is_terminal)
            
            # Feature 4: Is start node (no incoming edges)
            is_start = 1.0 if in_degree == 0 else 0.0
            features.append(is_start)
            
            # Feature 5: Number of paths containing this node (normalized)
            path_frequency = len(graph.node_to_paths.get(node, [])) / (graph.path_count + 1)
            features.append(path_frequency)
            
            # Pad or truncate to embedding_dim
            while len(features) < embedding_dim:
                features.append(0.0)
            features = features[:embedding_dim]
            
            embeddings[node] = np.array(features, dtype=np.float32)
        
        return embeddings


class PathPrefixEmbedder:
    """Generates embeddings for path prefixes (sequences).
    
    A path prefix (e.g., ["generate", "execute_tool"]) represents
    a partial execution trajectory. Embedding it allows us to:
    - Retrieve similar partial executions
    - Suggest next nodes
    - Bootstrap new execution paths
    
    Strategy: Average the node embeddings in the prefix, then add
    sequential position encoding.
    """
    
    def __init__(self, node_embeddings: Dict[str, np.ndarray]):
        """Initialize path embedder.
        
        Args:
            node_embeddings: Dict mapping node_id -> embedding
        """
        self.node_embeddings = node_embeddings
    
    def embed_prefix(self, prefix: Tuple[str, ...]) -> np.ndarray:
        """Embed a single path prefix.
        
        Args:
            prefix: Tuple of node IDs in order
            
        Returns:
            Embedding vector for this prefix
        """
        if not prefix:
            return np.zeros(len(next(iter(self.node_embeddings.values()))))
        
        embedding_dim = len(self.node_embeddings[prefix[0]])
        
        # Start with average of node embeddings
        node_avg = np.mean(
            [self.node_embeddings[node] for node in prefix],
            axis=0
        )
        
        # Add positional encoding (simple: position/max_length)
        position_encoding = np.array(
            [i / len(prefix) for i in range(embedding_dim)],
            dtype=np.float32
        )
        
        # Combine: node semantics + positional info
        combined = 0.7 * node_avg + 0.3 * position_encoding
        
        return combined
    
    def embed_all_prefixes(
        self,
        prefixes: Set[Tuple[str, ...]]
    ) -> Dict[Tuple[str, ...], np.ndarray]:
        """Embed all path prefixes.
        
        Args:
            prefixes: Set of path prefix tuples
            
        Returns:
            Dict mapping prefix -> embedding
        """
        return {prefix: self.embed_prefix(prefix) for prefix in prefixes}


class EmbeddingStorage:
    """Persistent storage for node and path-prefix embeddings.
    
    Serializes embeddings to disk with versioning. At inference time,
    these embeddings are loaded into memory for ANN indexing.
    
    Format: JSON with numpy arrays serialized as lists
    Version: Timestamp to support refreshing offline
    
    Directory structure:
        embeddings/
            v20260123_140000/
                metadata.json
                node_embeddings.json
                prefix_embeddings.json
                graph_stats.json
    """
    
    def __init__(self, storage_dir: str = "./embeddings"):
        """Initialize embedding storage.
        
        Args:
            storage_dir: Root directory for embeddings
        """
        self.storage_dir = storage_dir
        os.makedirs(storage_dir, exist_ok=True)
    
    def _get_version_dir(self, version: Optional[str] = None) -> str:
        """Get versioned storage directory.
        
        Args:
            version: Version string (timestamp), or None for current timestamp
            
        Returns:
            Full path to version directory
        """
        if version is None:
            version = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        
        version_dir = os.path.join(self.storage_dir, f"v{version}")
        os.makedirs(version_dir, exist_ok=True)
        return version_dir
    
    def save_embeddings(
        self,
        node_embeddings: Dict[str, np.ndarray],
        prefix_embeddings: Dict[Tuple[str, ...], np.ndarray],
        graph_stats: Dict[str, Any],
        training_config: Dict[str, Any],
        version: Optional[str] = None
    ) -> str:
        """Save embeddings and metadata.
        
        Args:
            node_embeddings: Dict mapping node_id -> embedding vector
            prefix_embeddings: Dict mapping prefix -> embedding vector
            graph_stats: Graph statistics (node count, etc.)
            training_config: Configuration used for training
            version: Optional version string (defaults to timestamp)
            
        Returns:
            Version string that was used
        """
        version_dir = self._get_version_dir(version)
        
        # Serialize node embeddings
        node_data = {
            node_id: emb.tolist() for node_id, emb in node_embeddings.items()
        }
        with open(os.path.join(version_dir, "node_embeddings.json"), "w") as f:
            json.dump(node_data, f, indent=2)
        
        # Serialize prefix embeddings (convert tuple keys to strings)
        prefix_data = {
            "|".join(prefix): emb.tolist()
            for prefix, emb in prefix_embeddings.items()
        }
        with open(os.path.join(version_dir, "prefix_embeddings.json"), "w") as f:
            json.dump(prefix_data, f, indent=2)
        
        # Save metadata
        metadata = {
            "version": version_dir.split("/")[-1],
            "created": datetime.utcnow().isoformat(),
            "num_nodes": len(node_embeddings),
            "num_prefixes": len(prefix_embeddings),
            "embedding_dim": len(next(iter(node_embeddings.values()))),
            "graph_stats": graph_stats,
            "training_config": training_config,
        }
        with open(os.path.join(version_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ Saved embeddings to {version_dir}")
        return metadata["version"]
    
    def load_embeddings(self, version: Optional[str] = None) -> Tuple[
        Dict[str, np.ndarray],
        Dict[Tuple[str, ...], np.ndarray],
        Dict[str, Any]
    ]:
        """Load embeddings from disk.
        
        Args:
            version: Version string or None for latest
            
        Returns:
            Tuple of (node_embeddings, prefix_embeddings, metadata)
        """
        if version is None:
            # Find latest version
            versions = [d for d in os.listdir(self.storage_dir) if d.startswith("v")]
            if not versions:
                raise ValueError("No embeddings found")
            version = sorted(versions)[-1].replace("v", "")
        
        version_dir = self._get_version_dir(version)
        
        # Load node embeddings
        with open(os.path.join(version_dir, "node_embeddings.json"), "r") as f:
            node_data = json.load(f)
        node_embeddings = {
            node_id: np.array(emb, dtype=np.float32)
            for node_id, emb in node_data.items()
        }
        
        # Load prefix embeddings
        with open(os.path.join(version_dir, "prefix_embeddings.json"), "r") as f:
            prefix_data = json.load(f)
        prefix_embeddings = {
            tuple(prefix_str.split("|")): np.array(emb, dtype=np.float32)
            for prefix_str, emb in prefix_data.items()
        }
        
        # Load metadata
        with open(os.path.join(version_dir, "metadata.json"), "r") as f:
            metadata = json.load(f)
        
        print(f"✓ Loaded embeddings from version {version_dir.split('/')[-1]}")
        return node_embeddings, prefix_embeddings, metadata


class GNNTrainer:
    """Offline GNN training orchestrator.
    
    This is the main entry point for offline training. It:
    1. Builds graph from historical paths
    2. Trains node embeddings
    3. Generates path-prefix embeddings
    4. Persists all artifacts
    
    OFFLINE ONLY - Never called at inference time.
    """
    
    def __init__(
        self,
        embedding_dim: int = 32,
        max_prefix_length: int = 5,
        embedder_strategy: str = "degree",
    ):
        """Initialize trainer.
        
        Args:
            embedding_dim: Dimension of learned embeddings
            max_prefix_length: Max path prefix length to track
            embedder_strategy: "degree" or "random"
        """
        self.embedding_dim = embedding_dim
        self.max_prefix_length = max_prefix_length
        self.embedder_strategy = embedder_strategy
    
    def train(
        self,
        execution_paths: List[Tuple[str, ...]],
        storage_dir: str = "./embeddings"
    ) -> str:
        """Train embeddings and save.
        
        Args:
            execution_paths: List of (node_id_1, node_id_2, ...) tuples
            storage_dir: Where to save embeddings
            
        Returns:
            Version string for the saved embeddings
        """
        print(f"\n{'='*60}")
        print("GNN TRAINING PIPELINE (OFFLINE)")
        print(f"{'='*60}")
        
        # Step 1: Build graph
        print(f"\n[1/4] Building execution graph from {len(execution_paths)} paths...")
        graph_builder = ExecutionGraphBuilder(self.max_prefix_length)
        for path in execution_paths:
            graph_builder.add_execution_path(list(path))
        
        stats = graph_builder.get_statistics()
        print(f"  Nodes: {stats['unique_nodes']}")
        print(f"  Edges: {stats['total_edges']}")
        print(f"  Prefixes: {stats['unique_prefixes']}")
        
        # Step 2: Embed nodes
        print(f"\n[2/4] Training node embeddings ({self.embedder_strategy})...")
        if self.embedder_strategy == "degree":
            embedder = DegreeBasedEmbedder()
        else:
            raise ValueError(f"Unknown embedder: {self.embedder_strategy}")
        
        node_embeddings = embedder.embed_nodes(
            graph_builder.nodes,
            graph_builder,
            self.embedding_dim
        )
        print(f"  Embedded {len(node_embeddings)} nodes")
        print(f"  Embedding shape: ({self.embedding_dim},)")
        
        # Step 3: Embed path prefixes
        print(f"\n[3/4] Generating path-prefix embeddings...")
        prefix_embedder = PathPrefixEmbedder(node_embeddings)
        prefix_embeddings = prefix_embedder.embed_all_prefixes(graph_builder.path_prefixes)
        print(f"  Embedded {len(prefix_embeddings)} prefixes")
        
        # Step 4: Persist
        print(f"\n[4/4] Persisting embeddings...")
        storage = EmbeddingStorage(storage_dir)
        version = storage.save_embeddings(
            node_embeddings,
            prefix_embeddings,
            stats,
            {
                "embedding_dim": self.embedding_dim,
                "max_prefix_length": self.max_prefix_length,
                "embedder_strategy": self.embedder_strategy,
            }
        )
        
        print(f"\n{'='*60}")
        print(f"Training complete! Version: {version}")
        print(f"{'='*60}\n")
        
        return version
