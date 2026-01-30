"""ANN Index for Fast Embedding-Based Retrieval.

INFERENCE-READY - Lightweight, bounded-latency search.

This module implements:
1. Offline ANN index construction from stored embeddings
2. Fast similarity search at inference time
3. Clear interface: query vector -> top-k node/prefix IDs

Design:
- Index is built once offline from embeddings (no updates at inference)
- Query time: O(log n) with HNSW, no GNN computation
- Returns node IDs / prefix tuples, not raw scores
- Stateless: can be shared across inference requests

Key constraint: Index is READ-ONLY at inference. All mutations happen offline.
"""

import json
import os
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from abc import ABC, abstractmethod


class ANNIndex(ABC):
    """Abstract base for Approximate Nearest Neighbor indices."""
    
    @abstractmethod
    def build(self, embeddings: np.ndarray, ids: List[str]) -> None:
        """Build the index.
        
        Args:
            embeddings: (n, d) array of embedding vectors
            ids: List of n node/prefix IDs
        """
        pass
    
    @abstractmethod
    def query(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Query for top-k nearest neighbors.
        
        Args:
            query_vector: (d,) query embedding
            k: Number of results to return
            
        Returns:
            List of (id, distance) tuples, sorted by distance (ascending)
        """
        pass


class FlatIndex(ANNIndex):
    """Flat (exact) index using cosine similarity.
    
    For small graphs (< 10k nodes), exact search is fast and simple.
    Useful for baselines and testing. Switch to HNSW for larger graphs.
    
    Time: O(n*d) per query (linear in graph size)
    Space: O(n*d)
    """
    
    def __init__(self, metric: str = "cosine"):
        """Initialize flat index.
        
        Args:
            metric: "cosine" or "l2"
        """
        self.metric = metric
        self.embeddings: Optional[np.ndarray] = None
        self.ids: Optional[List[str]] = None
    
    def build(self, embeddings: np.ndarray, ids: List[str]) -> None:
        """Build index.
        
        Args:
            embeddings: (n, d) array
            ids: n IDs
        """
        # Normalize for cosine similarity
        if self.metric == "cosine":
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / (norms + 1e-8)
        
        self.embeddings = embeddings
        self.ids = ids
    
    def query(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Query using exact search.
        
        Args:
            query_vector: (d,) query
            k: Number of results
            
        Returns:
            List of (id, distance) tuples
        """
        if self.embeddings is None:
            return []
        
        # Normalize query for cosine
        if self.metric == "cosine":
            query_vector = query_vector / (np.linalg.norm(query_vector) + 1e-8)
        
        # Compute similarities
        similarities = self.embeddings @ query_vector  # (n,)
        
        # Get top-k
        top_indices = np.argsort(-similarities)[:k]  # descending
        
        # Return as (id, distance) where distance = 1 - similarity
        results = [
            (self.ids[i], 1.0 - similarities[i])
            for i in top_indices
        ]
        
        return results


class HNSWIndex(ANNIndex):
    """Hierarchical Navigable Small World index.
    
    Fast approximate nearest neighbor search using HNSW algorithm.
    This is the recommended index for production use.
    
    Requires: pip install hnswlib
    
    Time: O(log n) per query (logarithmic in graph size)
    Space: O(n) with small overhead
    """
    
    def __init__(self, metric: str = "cosine", max_m: int = 32, ef_construction: int = 200):
        """Initialize HNSW index.
        
        Args:
            metric: "cosine", "l2", or "ip"
            max_m: Maximum number of connections per node
            ef_construction: Size of dynamic list during construction
        """
        try:
            import hnswlib
            self.hnswlib = hnswlib
        except ImportError:
            raise ImportError(
                "hnswlib not installed. Install with: pip install hnswlib"
            )
        
        self.metric = metric
        self.max_m = max_m
        self.ef_construction = ef_construction
        self.index = None
        self.ids = None
    
    def build(self, embeddings: np.ndarray, ids: List[str]) -> None:
        """Build HNSW index.
        
        Args:
            embeddings: (n, d) array
            ids: n IDs
        """
        n, d = embeddings.shape
        
        # Create index
        self.index = self.hnswlib.Index(space=self.metric, dim=d)
        self.index.init_index(max_elements=n, ef_construction=self.ef_construction, M=self.max_m)
        
        # Add embeddings
        self.index.add_items(embeddings, np.arange(n))
        self.ids = ids
        
        print(f"  HNSW index built: {n} embeddings, dimension {d}, metric={self.metric}")
    
    def query(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Query HNSW index.
        
        Args:
            query_vector: (d,) query
            k: Number of results
            
        Returns:
            List of (id, distance) tuples
        """
        if self.index is None or self.ids is None:
            return []
        
        # HNSW returns indices and distances
        indices, distances = self.index.knn_query(
            query_vector.reshape(1, -1),
            k=min(k, len(self.ids))
        )
        
        # Return (id, distance) tuples
        results = [
            (self.ids[idx], dist)
            for idx, dist in zip(indices[0], distances[0])
        ]
        
        return results


class NodeANNIndex:
    """ANN index for node embeddings.
    
    Wraps a specific ANN backend and provides access patterns:
    - query_similar_nodes(embedding) -> [(node_id, distance), ...]
    - All operations are stateless and deterministic
    """
    
    def __init__(self, backend: str = "flat"):
        """Initialize node index.
        
        Args:
            backend: "flat" (exact) or "hnsw" (approximate)
        """
        if backend == "flat":
            self.index = FlatIndex()
        elif backend == "hnsw":
            self.index = HNSWIndex()
        else:
            raise ValueError(f"Unknown backend: {backend}")
        
        self.backend = backend
    
    def build(self, node_embeddings: Dict[str, np.ndarray]) -> None:
        """Build index from node embeddings.
        
        Args:
            node_embeddings: Dict mapping node_id -> embedding vector
        """
        node_ids = list(node_embeddings.keys())
        embeddings = np.array([node_embeddings[nid] for nid in node_ids])
        
        self.index.build(embeddings, node_ids)
    
    def query_similar_nodes(
        self,
        query_embedding: np.ndarray,
        k: int = 5
    ) -> List[Tuple[str, float]]:
        """Find similar nodes.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results
            
        Returns:
            List of (node_id, distance) tuples, sorted by distance
        """
        return self.index.query(query_embedding, k)


class PrefixANNIndex:
    """ANN index for path-prefix embeddings.
    
    Similar to NodeANNIndex but works with path prefixes.
    Allows retrieval of similar partial execution trajectories.
    """
    
    def __init__(self, backend: str = "flat"):
        """Initialize prefix index.
        
        Args:
            backend: "flat" or "hnsw"
        """
        if backend == "flat":
            self.index = FlatIndex()
        elif backend == "hnsw":
            self.index = HNSWIndex()
        else:
            raise ValueError(f"Unknown backend: {backend}")
        
        self.backend = backend
    
    def build(self, prefix_embeddings: Dict[Tuple[str, ...], np.ndarray]) -> None:
        """Build index from prefix embeddings.
        
        Args:
            prefix_embeddings: Dict mapping prefix -> embedding vector
        """
        prefixes = list(prefix_embeddings.keys())
        embeddings = np.array([prefix_embeddings[p] for p in prefixes])
        
        # Convert tuples to strings for serialization
        prefix_strings = ["|".join(p) for p in prefixes]
        
        self.index.build(embeddings, prefix_strings)
        self.prefixes = prefixes
    
    def query_similar_prefixes(
        self,
        query_embedding: np.ndarray,
        k: int = 5
    ) -> List[Tuple[Tuple[str, ...], float]]:
        """Find similar path prefixes.
        
        Args:
            query_embedding: Query embedding
            k: Number of results
            
        Returns:
            List of (prefix_tuple, distance) tuples
        """
        results_str = self.index.query(query_embedding, k)
        
        # Convert string prefixes back to tuples
        results = [
            (tuple(prefix_str.split("|")), dist)
            for prefix_str, dist in results_str
        ]
        
        return results


class CombinedANNIndex:
    """Combined index for both nodes and prefixes.
    
    At inference time, we may need to search both node embeddings
    and path-prefix embeddings. This combines both indices.
    
    Usage:
        index = CombinedANNIndex.build_from_embeddings(
            node_embeddings, prefix_embeddings
        )
        
        # Query nodes
        similar_nodes = index.query_nodes(query_vec, k=5)
        
        # Query prefixes
        similar_prefixes = index.query_prefixes(query_vec, k=5)
    """
    
    def __init__(self, backend: str = "flat"):
        """Initialize combined index.
        
        Args:
            backend: "flat" or "hnsw"
        """
        self.node_index = NodeANNIndex(backend)
        self.prefix_index = PrefixANNIndex(backend)
        self.backend = backend
    
    @classmethod
    def build_from_embeddings(
        cls,
        node_embeddings: Dict[str, np.ndarray],
        prefix_embeddings: Dict[Tuple[str, ...], np.ndarray],
        backend: str = "flat"
    ) -> "CombinedANNIndex":
        """Build combined index from embeddings.
        
        Args:
            node_embeddings: Dict mapping node_id -> embedding
            prefix_embeddings: Dict mapping prefix -> embedding
            backend: Index backend
            
        Returns:
            CombinedANNIndex instance
        """
        index = cls(backend)
        
        print(f"  Building node index ({backend})...")
        index.node_index.build(node_embeddings)
        
        print(f"  Building prefix index ({backend})...")
        index.prefix_index.build(prefix_embeddings)
        
        return index
    
    def query_nodes(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Query node index.
        
        Args:
            query_embedding: Query embedding
            k: Number of results
            
        Returns:
            List of (node_id, distance) tuples
        """
        return self.node_index.query_similar_nodes(query_embedding, k)
    
    def query_prefixes(
        self,
        query_embedding: np.ndarray,
        k: int = 5
    ) -> List[Tuple[Tuple[str, ...], float]]:
        """Query prefix index.
        
        Args:
            query_embedding: Query embedding
            k: Number of results
            
        Returns:
            List of (prefix_tuple, distance) tuples
        """
        return self.prefix_index.query_similar_prefixes(query_embedding, k)
