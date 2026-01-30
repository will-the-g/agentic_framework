"""Complete End-to-End Example: GNN Training + ANN Inference.

This script demonstrates the full workflow:
1. OFFLINE: Train GNN on historical paths
2. BUILD: Construct ANN indices
3. ONLINE: Run inference queries

Run this to validate the complete system.

Usage:
    python gnn_example.py

Expected output:
    - Graph statistics
    - Embeddings trained
    - ANN indices built
    - Sample inference queries
"""

import os
import sys
import json
import numpy as np
from typing import List, Tuple

# For this demo, we'll simulate the full workflow


def setup_example_graph():
    """Create sample historical execution paths for demo.
    
    Returns:
        List of path tuples: [("node1", "node2", ...), ...]
    """
    # Realistic execution paths
    paths = [
        # Planning + execution pattern
        ("generate", "execute_tool", "end"),
        ("generate", "execute_tool", "execute_tool", "end"),
        
        # Short planning + immediate end
        ("generate", "end"),
        
        # Longer planning + multiple tools
        ("generate", "execute_tool", "execute_tool", "execute_tool", "end"),
        
        # Variants with backtracking
        ("generate", "execute_tool", "generate", "execute_tool", "end"),
        
        # More instances of common patterns
        ("generate", "execute_tool", "end"),
        ("generate", "execute_tool", "end"),
        ("generate", "execute_tool", "execute_tool", "end"),
        ("generate", "end"),
    ]
    
    return paths


def demonstrate_offline_training():
    """Demonstrate offline GNN training.
    
    Shows:
    - Graph construction
    - Embedding generation
    - Persistence
    """
    print("\n" + "="*80)
    print("PHASE 1: OFFLINE GNN TRAINING")
    print("="*80)
    
    from agent_framework.gnn_embeddings import GNNTrainer
    
    paths = setup_example_graph()
    
    print(f"\nExample paths ({len(paths)} total):")
    for i, path in enumerate(paths[:5], 1):
        print(f"  {i}. {' → '.join(path)}")
    print(f"  ... and {len(paths)-5} more\n")
    
    # Train embeddings
    trainer = GNNTrainer(
        embedding_dim=16,         # Small for demo
        max_prefix_length=4,
        embedder_strategy="degree"
    )
    
    version = trainer.train(paths, storage_dir="./demo_embeddings")
    
    return version


def demonstrate_offline_indexing(version: str):
    """Demonstrate offline ANN index construction.
    
    Shows:
    - Loading embeddings
    - Building ANN indices
    - No mutations at this stage
    """
    print("\n" + "="*80)
    print("PHASE 2: OFFLINE ANN INDEX CONSTRUCTION")
    print("="*80)
    
    from agent_framework.gnn_embeddings import EmbeddingStorage
    from agent_framework.ann_index import CombinedANNIndex
    
    # Load embeddings
    print("\nLoading embeddings...")
    storage = EmbeddingStorage("./demo_embeddings")
    node_emb, prefix_emb, metadata = storage.load_embeddings(version)
    
    print(f"  Nodes: {len(node_emb)}")
    print(f"  Prefixes: {len(prefix_emb)}")
    print(f"  Embedding dim: {metadata['embedding_dim']}")
    
    # Build indices
    print("\nBuilding ANN indices (flat backend for demo)...")
    ann_index = CombinedANNIndex.build_from_embeddings(
        node_emb,
        prefix_emb,
        backend="flat"
    )
    
    print("✓ Indices built and ready for queries")
    
    return node_emb, prefix_emb, ann_index, metadata


def demonstrate_online_inference(node_emb, prefix_emb, ann_index, metadata):
    """Demonstrate online inference (no GNN computation).
    
    Shows:
    - Input encoding
    - ANN queries
    - Graph traversal
    - Bounded latency
    """
    print("\n" + "="*80)
    print("PHASE 3: ONLINE INFERENCE (NO GNN FORWARD PASS)")
    print("="*80)
    
    from agent_framework.inference_routing import (
        InputEncoder,
        GraphTraversal,
    )
    from agent_framework.gnn_embeddings import ExecutionGraphBuilder
    
    # Reconstruct graph structure (from stored paths)
    paths = setup_example_graph()
    graph_builder = ExecutionGraphBuilder()
    for path in paths:
        graph_builder.add_execution_path(list(path))
    
    adjacency_list = graph_builder.build_adjacency_list()
    
    print(f"\nGraph structure:")
    print(f"  Adjacency list:")
    for node, successors in sorted(adjacency_list.items()):
        print(f"    {node} → {successors}")
    
    # Create encoder
    encoder = InputEncoder(node_emb)
    
    # Example queries
    queries = [
        "I need to score and rank items",
        "Generate a plan",
        "Execute a tool",
    ]
    
    print(f"\nProcessing {len(queries)} inference queries:\n")
    
    for i, query in enumerate(queries, 1):
        print(f"Query {i}: \"{query}\"")
        
        # Step 1: Encode
        query_embedding = encoder.encode_prompt(query)
        print(f"  ✓ Encoded to {len(query_embedding)}-dim vector")
        
        # Step 2: ANN query
        similar_nodes = ann_index.query_nodes(query_embedding, k=3)
        print(f"  ✓ ANN returned {len(similar_nodes)} candidates:")
        for node_id, distance in similar_nodes[:2]:
            print(f"      - {node_id} (distance: {distance:.4f})")
        
        # Step 3: Traverse graph
        if similar_nodes:
            best_node, _ = similar_nodes[0]
            path = GraphTraversal.traverse_from_node(
                best_node,
                adjacency_list,
                max_hops=10
            )
            print(f"  ✓ Traversal from \"{best_node}\" → {' → '.join(path)}")
        
        print()


def demonstrate_integration_with_framework():
    """Demonstrate integration with existing HistoricalExecutionGraph.
    
    Shows:
    - How to upgrade existing graph with ML routing
    - Seamless replacement of advisor
    """
    print("\n" + "="*80)
    print("PHASE 4: INTEGRATION WITH EXISTING FRAMEWORK")
    print("="*80)
    
    from agent_framework.historical_execution_graph import HistoricalExecutionGraph, ExecutionPath
    from agent_framework.gnn_integration import integrate_gnn_into_framework
    
    # Create example graph with some paths
    print("\nCreating HistoricalExecutionGraph...")
    graph = HistoricalExecutionGraph(
        storage_dir="./demo_execution_paths",
        advisor_type="simple"  # Start with simple
    )
    
    # Add some paths
    print("Recording execution paths...")
    paths = setup_example_graph()
    for path in paths:
        graph.add_path(
            prompt_hash=f"hash_{len(graph.storage.index)}",
            node_sequence=list(path)
        )
    
    print(f"  Recorded {len(paths)} paths")
    
    # Now integrate GNN
    print("\nIntegrating GNN/ANN system...")
    success = integrate_gnn_into_framework(
        graph,
        storage_dir="./demo_embeddings"
    )
    
    if success:
        print("✓ Graph now uses ML-enhanced routing")
        print(f"  Advisor type: {type(graph.advisor).__name__}")
    
    return graph


def print_architecture_summary():
    """Print summary of the architecture."""
    print("\n" + "="*80)
    print("ARCHITECTURE SUMMARY")
    print("="*80)
    
    summary = """
OFFLINE PIPELINE (Batch Processing)
───────────────────────────────────
  Historical Execution Paths
         ↓
  [1] ExecutionGraphBuilder
      - Converts paths → graph structure
      - Extracts nodes, edges, prefixes
         ↓
  [2] GNNTrainer
      - Computes node embeddings (degree-based)
      - Computes prefix embeddings (averaged + positional)
         ↓
  [3] EmbeddingStorage
      - Persists to disk (versioned)
      - Timestamped for easy refresh
         ↓
  Stored Embeddings (JSON)
      - node_embeddings.json
      - prefix_embeddings.json
      - metadata.json


OFFLINE INDEX CONSTRUCTION
──────────────────────────
  Stored Embeddings
         ↓
  [4] CombinedANNIndex.build_from_embeddings()
      - Builds NodeANNIndex (flat or HNSW)
      - Builds PrefixANNIndex (flat or HNSW)
      - Ready for inference


ONLINE INFERENCE (Request Handling)
───────────────────────────────────
  User Query
         ↓
  [5] InputEncoder.encode_prompt()
      - Converts text → embedding vector
      - Hash-based MVP (can upgrade to BERT)
         ↓
  [6] CombinedANNIndex.query_*()
      - Find similar nodes/prefixes
      - O(log n) with HNSW, O(n) with flat
         ↓
  [7] GraphTraversal.traverse_from_node()
      - Follow stored edges only
      - Bounded by max_hops (constant)
         ↓
  Suggested Execution Path
         ↓
  Control Plane (validate & execute)

KEY PROPERTIES
──────────────
✓ No GNN forward pass at inference
✓ Bounded latency: O(log n) + O(max_hops) = constant
✓ Read-only graph: no mutations at inference
✓ All expensive computation: offline only
✓ Scalable: latency doesn't grow with graph size
"""
    print(summary)


def main():
    """Run complete demonstration."""
    print("\n")
    print("╔" + "="*78 + "╗")
    print("║" + " "*78 + "║")
    print("║" + "GNN TRAINING + ANN INFERENCE END-TO-END DEMONSTRATION".center(78) + "║")
    print("║" + " "*78 + "║")
    print("╚" + "="*78 + "╝")
    
    try:
        # Phase 1: Offline training
        version = demonstrate_offline_training()
        
        # Phase 2: Offline indexing
        node_emb, prefix_emb, ann_index, metadata = demonstrate_offline_indexing(version)
        
        # Phase 3: Online inference
        demonstrate_online_inference(node_emb, prefix_emb, ann_index, metadata)
        
        # Phase 4: Integration
        graph = demonstrate_integration_with_framework()
        
        # Summary
        print_architecture_summary()
        
        print("\n" + "="*80)
        print("✓ DEMONSTRATION COMPLETE")
        print("="*80)
        print("""
Next steps:
  1. Integrate with your BaseAgent
  2. Train on real execution paths
  3. Monitor query latency
  4. Upgrade InputEncoder to BERT if needed
  5. Optionally switch to HNSW backend for large graphs
""")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
