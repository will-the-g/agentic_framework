"""Integration layer: connect GNN/ANN system to existing framework.

This module provides high-level integration methods to:
1. Train embeddings from historical paths stored in HistoricalExecutionGraph
2. Upgrade GNNPathAdvisor to use real embeddings + ANN search
3. Replace SimplePathAdvisor with ML-enhanced routing

Key entry points:
- train_embeddings_for_graph()      (offline, batch process)
- create_gnn_path_advisor()          (online, uses pre-trained embeddings)
- upgrade_advisor_in_graph()         (replaces advisor in running graph)
"""

import os
from typing import Optional, List, Tuple, Dict, Any
from agent_framework.gnn_embeddings import GNNTrainer, EmbeddingStorage
from agent_framework.ann_index import CombinedANNIndex
from agent_framework.inference_routing import InferenceRouter, InputEncoder, GraphTraversal
from agent_framework.historical_execution_graph import PathAdvisor, ExecutionPath


class EnhancedGNNPathAdvisor(PathAdvisor):
    """GNN-powered path advisor using embeddings + ANN search.
    
    Replaces the stub GNNPathAdvisor with actual ML-based routing.
    Uses pre-trained embeddings and ANN index for fast similarity search.
    
    Key property: No GNN forward pass at inference. All computation offline.
    """
    
    def __init__(
        self,
        node_embeddings: Dict[str, np.ndarray],
        prefix_embeddings: Dict[Tuple[str, ...], np.ndarray],
        ann_index: CombinedANNIndex,
        adjacency_list: Dict[str, List[str]],
        encoder: InputEncoder,
        max_traversal_hops: int = 10
    ):
        """Initialize enhanced advisor.
        
        Args:
            node_embeddings: Pre-trained node embeddings
            prefix_embeddings: Pre-trained prefix embeddings
            ann_index: CombinedANNIndex instance
            adjacency_list: Graph structure for traversal
            encoder: InputEncoder for encoding prompts
            max_traversal_hops: Max steps in traversal
        """
        import numpy as np
        
        self.node_embeddings = node_embeddings
        self.prefix_embeddings = prefix_embeddings
        self.ann_index = ann_index
        self.adjacency_list = adjacency_list
        self.encoder = encoder
        self.max_traversal_hops = max_traversal_hops
    
    def suggest_path(
        self,
        prompt_or_vector: Any,
        candidate_paths: List[ExecutionPath],
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[ExecutionPath]:
        """Suggest best path using ML-based routing.
        
        Args:
            prompt_or_vector: Original prompt text or embedding vector
            candidate_paths: Available paths to choose from
            context: Execution context (current failures, constraints)
            
        Returns:
            Best ExecutionPath or None
        """
        if not candidate_paths:
            return None
        
        # Encode prompt if text
        if isinstance(prompt_or_vector, str):
            query_embedding = self.encoder.encode_prompt(prompt_or_vector)
        else:
            query_embedding = prompt_or_vector
        
        # Query for similar nodes
        similar_nodes = self.ann_index.query_nodes(query_embedding, k=5)
        
        if not similar_nodes:
            # Fallback: return most recent path
            return sorted(candidate_paths, key=lambda p: p.timestamp, reverse=True)[0]
        
        # Try to find a candidate path that starts with a similar node
        best_node_id, _ = similar_nodes[0]
        
        for path in candidate_paths:
            if path.node_sequence and path.node_sequence[0] == best_node_id:
                return path
        
        # If no exact match, return most recent
        return sorted(candidate_paths, key=lambda p: p.timestamp, reverse=True)[0]


def train_embeddings_for_graph(
    graph: "HistoricalExecutionGraph",
    embedding_dim: int = 32,
    max_prefix_length: int = 5,
    storage_dir: str = "./embeddings"
) -> str:
    """Train embeddings from stored execution paths.
    
    Offline batch process. Should be run periodically to refresh embeddings
    as new paths are recorded.
    
    Args:
        graph: HistoricalExecutionGraph instance
        embedding_dim: Embedding dimension
        max_prefix_length: Max path prefix length
        storage_dir: Where to save embeddings
        
    Returns:
        Version string for the trained embeddings
    """
    # Extract paths from storage
    all_paths = graph.storage.get_all_paths()
    path_sequences = [tuple(p.node_sequence) for p in all_paths]
    
    if not path_sequences:
        print("Warning: No paths to train on")
        return None
    
    print(f"Training embeddings from {len(path_sequences)} paths")
    
    # Train
    trainer = GNNTrainer(
        embedding_dim=embedding_dim,
        max_prefix_length=max_prefix_length,
        embedder_strategy="degree"
    )
    
    version = trainer.train(path_sequences, storage_dir=storage_dir)
    
    return version


def create_gnn_path_advisor(
    node_embeddings: Dict[str, "np.ndarray"],
    prefix_embeddings: Dict[Tuple[str, ...], "np.ndarray"],
    ann_index: CombinedANNIndex,
    adjacency_list: Dict[str, List[str]],
    max_traversal_hops: int = 10
) -> EnhancedGNNPathAdvisor:
    """Create an ML-enhanced path advisor.
    
    Args:
        node_embeddings: Pre-trained node embeddings
        prefix_embeddings: Pre-trained prefix embeddings
        ann_index: ANN index instance
        adjacency_list: Graph structure
        max_traversal_hops: Max traversal steps
        
    Returns:
        EnhancedGNNPathAdvisor instance
    """
    import numpy as np
    
    encoder = InputEncoder(node_embeddings)
    
    advisor = EnhancedGNNPathAdvisor(
        node_embeddings,
        prefix_embeddings,
        ann_index,
        adjacency_list,
        encoder,
        max_traversal_hops
    )
    
    print("✓ Created EnhancedGNNPathAdvisor")
    return advisor


def integrate_gnn_into_framework(
    historical_graph: "HistoricalExecutionGraph",
    embedding_version_dir: Optional[str] = None,
    storage_dir: str = "./embeddings"
) -> bool:
    """Integrate GNN/ANN system into existing HistoricalExecutionGraph.
    
    This is the main integration point. It:
    1. Trains embeddings (if not already trained)
    2. Loads embeddings
    3. Builds ANN indices
    4. Replaces advisor in graph with ML-enhanced version
    
    Args:
        historical_graph: HistoricalExecutionGraph instance to upgrade
        embedding_version_dir: Specific version to load, or None for latest
        storage_dir: Where to save/load embeddings
        
    Returns:
        True if successful
    """
    import numpy as np
    from agent_framework.gnn_embeddings import EmbeddingStorage, ExecutionGraphBuilder
    from agent_framework.ann_index import CombinedANNIndex
    
    print(f"\n{'='*70}")
    print("INTEGRATING GNN/ANN INTO HISTORICAL EXECUTION GRAPH")
    print(f"{'='*70}\n")
    
    # Step 1: Train if needed
    print("[1/5] Checking for embeddings...")
    if embedding_version_dir is None:
        # Try to find latest version
        if os.path.exists(storage_dir):
            versions = [d for d in os.listdir(storage_dir) if d.startswith("v")]
            if versions:
                embedding_version_dir = os.path.join(storage_dir, sorted(versions)[-1])
                print(f"  Found latest version: {embedding_version_dir}")
            else:
                print(f"  No embeddings found, training new ones...")
                version = train_embeddings_for_graph(
                    historical_graph,
                    storage_dir=storage_dir
                )
                embedding_version_dir = os.path.join(storage_dir, f"v{version}")
        else:
            print(f"  No embeddings found, training new ones...")
            version = train_embeddings_for_graph(
                historical_graph,
                storage_dir=storage_dir
            )
            embedding_version_dir = os.path.join(storage_dir, f"v{version}")
    
    # Step 2: Load embeddings
    print(f"\n[2/5] Loading embeddings...")
    try:
        embedding_storage = EmbeddingStorage(storage_dir)
        version = embedding_version_dir.split("/")[-1].replace("v", "")
        node_embeddings, prefix_embeddings, metadata = embedding_storage.load_embeddings(version)
    except Exception as e:
        print(f"  Error loading embeddings: {e}")
        return False
    
    # Step 3: Rebuild graph structure
    print(f"\n[3/5] Rebuilding graph structure...")
    all_paths = historical_graph.storage.get_all_paths()
    graph_builder = ExecutionGraphBuilder()
    for path in all_paths:
        graph_builder.add_execution_path(path.node_sequence)
    
    adjacency_list = graph_builder.build_adjacency_list()
    print(f"  Graph: {len(graph_builder.nodes)} nodes, {len(graph_builder.edges)} edges")
    
    # Step 4: Build ANN indices
    print(f"\n[4/5] Building ANN indices...")
    ann_index = CombinedANNIndex.build_from_embeddings(
        node_embeddings,
        prefix_embeddings,
        backend="flat"  # Can upgrade to "hnsw" later
    )
    
    # Step 5: Create and set advisor
    print(f"\n[5/5] Installing enhanced advisor...")
    advisor = create_gnn_path_advisor(
        node_embeddings,
        prefix_embeddings,
        ann_index,
        adjacency_list,
        max_traversal_hops=10
    )
    
    # Replace advisor in graph
    historical_graph.advisor = advisor
    
    print(f"\n{'='*70}")
    print("✓ Integration complete!")
    print(f"  HistoricalExecutionGraph now uses ML-enhanced routing")
    print(f"{'='*70}\n")
    
    return True


# Export for direct import
__all__ = [
    "EnhancedGNNPathAdvisor",
    "train_embeddings_for_graph",
    "create_gnn_path_advisor",
    "integrate_gnn_into_framework",
]
