"""Online GNN-Free Inference Path Routing.

INFERENCE-ONLY - No neural network computation, no graph mutations.

This module implements:
1. Input encoding (convert user query to embedding)
2. ANN query (similarity search for starting nodes/prefixes)
3. Historical graph traversal (follow stored edges only)
4. Bounded execution (max hops, no loops)

Design principle:
- All heavy lifting done offline (GNN training, index construction)
- Inference = lookup + deterministic traversal
- Latency bounded by constant factors, not graph size
- Thread-safe: no state mutation

Key operations:
- encode_input(prompt_text) -> embedding_vector
- query_index(embedding) -> candidate nodes/prefixes
- traverse_graph(starting_node, graph, max_hops) -> path sequence
"""

import numpy as np
from typing import List, Tuple, Dict, Any, Optional, Set
from collections import deque


class InputEncoder:
    """Encodes user queries into fixed-size embeddings.
    
    This allows us to query the embedding index, which then returns
    similar historical nodes/prefixes.
    
    For now: simple keyword-based encoding.
    For production: use a real text embedding model (BERT, MPNet, etc.)
    """
    
    def __init__(self, node_embeddings: Dict[str, np.ndarray]):
        """Initialize encoder.
        
        Args:
            node_embeddings: Used to determine embedding dimension
        """
        self.embedding_dim = len(next(iter(node_embeddings.values())))
    
    def encode_prompt(self, prompt_text: str) -> np.ndarray:
        """Encode a text prompt into an embedding.
        
        Strategy (MVP):
        - Split into tokens
        - Create a bag-of-words style encoding
        - Use hashing to map tokens to embedding dimensions
        - Normalize
        
        Production: Replace with BERT or similar.
        
        Args:
            prompt_text: User query text
            
        Returns:
            (d,) embedding vector
        """
        # Simple hash-based encoding
        embedding = np.zeros(self.embedding_dim, dtype=np.float32)
        
        tokens = prompt_text.lower().split()
        if not tokens:
            return embedding
        
        for token in tokens:
            # Hash token to dimension
            token_hash = hash(token) % self.embedding_dim
            embedding[token_hash] += 1.0
        
        # Normalize
        norm = np.linalg.norm(embedding) + 1e-8
        embedding = embedding / norm
        
        return embedding


class GraphTraversal:
    """Deterministic traversal of the historical execution graph.
    
    Given a starting node, follows stored edges to build an execution path.
    Key constraints:
    - Only follows edges that exist in historical data
    - Terminates after max_hops (bounded latency)
    - Avoids infinite loops by tracking visited nodes
    - Thread-safe (read-only graph)
    """
    
    @staticmethod
    def traverse_from_node(
        start_node: str,
        adjacency_list: Dict[str, List[str]],
        max_hops: int = 10,
        stop_at_terminal: bool = True
    ) -> List[str]:
        """Traverse graph starting from a node.
        
        Greedy strategy: at each step, pick the first available successor
        (or could rank by frequency if preferred).
        
        Args:
            start_node: Starting node ID
            adjacency_list: Dict mapping node -> list of successors
            max_hops: Maximum steps before terminating
            stop_at_terminal: Stop if no successors available
            
        Returns:
            Path as list of node IDs
        """
        path = [start_node]
        current = start_node
        visited = {start_node}
        
        for _ in range(max_hops):
            successors = adjacency_list.get(current, [])
            
            if not successors:
                if stop_at_terminal:
                    break
                else:
                    # If no successors but more hops allowed, still stop
                    break
            
            # Pick first successor (could be randomized or scored)
            next_node = successors[0]
            
            # Avoid infinite loops
            if next_node in visited:
                break
            
            path.append(next_node)
            visited.add(next_node)
            current = next_node
        
        return path
    
    @staticmethod
    def traverse_from_prefix(
        prefix: Tuple[str, ...],
        adjacency_list: Dict[str, List[str]],
        max_hops: int = 10
    ) -> List[str]:
        """Continue traversal from a path prefix.
        
        Takes a stored prefix and extends it by traversing the graph.
        
        Args:
            prefix: Tuple of node IDs (the prefix)
            adjacency_list: Graph adjacency list
            max_hops: Maximum steps to extend
            
        Returns:
            Full path (prefix + extension)
        """
        if not prefix:
            return []
        
        # Start from the last node in the prefix
        last_node = prefix[-1]
        
        # Traverse forward
        extension = GraphTraversal.traverse_from_node(
            last_node,
            adjacency_list,
            max_hops=max_hops,
            stop_at_terminal=True
        )
        
        # Combine: prefix + extension (excluding the duplicate last node)
        full_path = list(prefix) + extension[1:]
        
        return full_path


class InferenceRouter:
    """Online inference engine for routing inputs through historical graph.
    
    This is the main inference interface. It:
    1. Encodes input
    2. Queries ANN index for similar nodes/prefixes
    3. Traverses graph to generate execution path
    
    All operations are bounded-latency and read-only on the graph.
    """
    
    def __init__(
        self,
        node_embeddings: Dict[str, np.ndarray],
        adjacency_list: Dict[str, List[str]],
        ann_index: Any,  # CombinedANNIndex
        max_traversal_hops: int = 10
    ):
        """Initialize inference router.
        
        Args:
            node_embeddings: Dict mapping node_id -> embedding
            adjacency_list: Graph structure (node -> successors)
            ann_index: CombinedANNIndex instance
            max_traversal_hops: Max steps in graph traversal
        """
        self.encoder = InputEncoder(node_embeddings)
        self.ann_index = ann_index
        self.adjacency_list = adjacency_list
        self.max_traversal_hops = max_traversal_hops
        
        # Statistics
        self.query_count = 0
        self.cache_hits = 0
    
    def route_input(
        self,
        prompt_text: str,
        strategy: str = "node",
        k_candidates: int = 3
    ) -> List[str]:
        """Route input through historical graph.
        
        Args:
            prompt_text: User query
            strategy: "node" (start from best node) or "prefix" (start from best prefix)
            k_candidates: Number of candidates to consider
            
        Returns:
            Suggested execution path (list of node IDs)
        """
        self.query_count += 1
        
        # Step 1: Encode input
        query_embedding = self.encoder.encode_prompt(prompt_text)
        
        # Step 2: Query index
        if strategy == "node":
            candidates = self.ann_index.query_nodes(query_embedding, k=k_candidates)
            if not candidates:
                return []
            
            # Take best candidate
            best_node, distance = candidates[0]
            
            # Step 3: Traverse from this node
            path = GraphTraversal.traverse_from_node(
                best_node,
                self.adjacency_list,
                max_hops=self.max_traversal_hops
            )
            
            return path
        
        elif strategy == "prefix":
            candidates = self.ann_index.query_prefixes(query_embedding, k=k_candidates)
            if not candidates:
                return []
            
            # Take best candidate prefix
            best_prefix, distance = candidates[0]
            
            # Step 3: Continue traversal from prefix
            path = GraphTraversal.traverse_from_prefix(
                best_prefix,
                self.adjacency_list,
                max_hops=self.max_traversal_hops
            )
            
            return path
        
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    
    def route_batch(
        self,
        prompts: List[str],
        strategy: str = "node"
    ) -> List[List[str]]:
        """Route multiple inputs in batch.
        
        Args:
            prompts: List of query strings
            strategy: Routing strategy
            
        Returns:
            List of suggested paths
        """
        return [self.route_input(p, strategy=strategy) for p in prompts]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get inference statistics.
        
        Returns:
            Dict with query counts and performance metrics
        """
        return {
            "total_queries": self.query_count,
            "max_traversal_hops": self.max_traversal_hops,
            "adjacency_list_size": len(self.adjacency_list),
        }


class InferenceRouterFactory:
    """Factory for creating inference routers from saved embeddings.
    
    Orchestrates:
    1. Loading embeddings from disk
    2. Building ANN indices
    3. Reconstructing graph structure
    4. Creating a ready-to-use router
    
    Usage:
        router = InferenceRouterFactory.create_from_embeddings(
            "embeddings/v20260123_140000",
            "execution_paths",
        )
        
        path = router.route_input("some user query")
    """
    
    @staticmethod
    def create_from_embeddings(
        embedding_version_dir: str,
        graph_storage_dir: str,
        ann_backend: str = "flat",
        max_traversal_hops: int = 10
    ) -> InferenceRouter:
        """Create a ready-to-use inference router.
        
        Args:
            embedding_version_dir: Path to versioned embeddings
            graph_storage_dir: Path to historical execution paths
            ann_backend: "flat" or "hnsw"
            max_traversal_hops: Max steps in traversal
            
        Returns:
            InferenceRouter instance
        """
        from agent_framework.gnn_embeddings import EmbeddingStorage, ExecutionGraphBuilder
        from agent_framework.ann_index import CombinedANNIndex
        from agent_framework.historical_execution_graph import PathStorage
        
        print(f"\n{'='*60}")
        print("INFERENCE SETUP (LOADING OFFLINE ARTIFACTS)")
        print(f"{'='*60}")
        
        # Step 1: Load embeddings
        print(f"\n[1/4] Loading embeddings from {embedding_version_dir}...")
        storage = EmbeddingStorage()
        node_embeddings, prefix_embeddings, metadata = storage.load_embeddings(
            embedding_version_dir.split("/")[-1].replace("v", "")
        )
        print(f"  Loaded {len(node_embeddings)} node embeddings")
        print(f"  Loaded {len(prefix_embeddings)} prefix embeddings")
        
        # Step 2: Rebuild graph structure from historical paths
        print(f"\n[2/4] Rebuilding graph structure...")
        path_storage = PathStorage(graph_storage_dir)
        all_paths = path_storage.get_all_paths()
        
        graph_builder = ExecutionGraphBuilder()
        for path in all_paths:
            graph_builder.add_execution_path(path.node_sequence)
        
        adjacency_list = graph_builder.build_adjacency_list()
        print(f"  Graph has {len(graph_builder.nodes)} nodes")
        print(f"  Graph has {len(graph_builder.edges)} edges")
        
        # Step 3: Build ANN indices
        print(f"\n[3/4] Building ANN indices ({ann_backend})...")
        ann_index = CombinedANNIndex.build_from_embeddings(
            node_embeddings,
            prefix_embeddings,
            backend=ann_backend
        )
        
        # Step 4: Create router
        print(f"\n[4/4] Creating inference router...")
        router = InferenceRouter(
            node_embeddings,
            adjacency_list,
            ann_index,
            max_traversal_hops=max_traversal_hops
        )
        
        print(f"\n{'='*60}")
        print("Inference setup complete!")
        print(f"Router ready for queries")
        print(f"{'='*60}\n")
        
        return router
