"""QUICK START: GNN + ANN System in 5 Minutes

This is the fastest path to getting up and running.
"""

# ============================================================================
# STEP 1: Train Embeddings (ONE TIME)
# ============================================================================
"""
Run this once to train embeddings from your historical execution paths.
Takes a few seconds for 10-100 paths.
"""

from agent_framework.gnn_embeddings import GNNTrainer

# Get your historical paths
from agent_framework.historical_execution_graph import HistoricalExecutionGraph

graph = HistoricalExecutionGraph()
all_paths = graph.storage.get_all_paths()
path_sequences = [tuple(p.node_sequence) for p in all_paths]

# Train
trainer = GNNTrainer(embedding_dim=32, max_prefix_length=5)
version = trainer.train(path_sequences, storage_dir="./embeddings")
# Output: ✓ Training complete! Version: v20260123_140000


# ============================================================================
# STEP 2: Integrate into Your Agent (ONE TIME AT STARTUP)
# ============================================================================
"""
Replace your SimplePathAdvisor with ML-enhanced routing.
"""

from agent_framework.gnn_integration import integrate_gnn_into_framework

# Assuming you have your agent with HistoricalExecutionGraph
integrate_gnn_into_framework(
    your_agent.execution_graph,
    storage_dir="./embeddings"
)
# Done! Now uses ML-enhanced routing automatically


# ============================================================================
# STEP 3: Use Your Agent (NORMAL USAGE)
# ============================================================================
"""
Just use your agent normally. Routing is now ML-enhanced.
"""

# Already integrated - nothing new here!
result = your_agent.go("I want to score items")
# Behind the scenes:
#   1. Query → encoding
#   2. Encoding → ANN search for similar nodes
#   3. Nodes → graph traversal for path
#   4. Path → execution


# ============================================================================
# STEP 4: Monitor & Retrain (WEEKLY)
# ============================================================================
"""
Optional: Periodically retrain with new paths.
"""

from agent_framework.gnn_integration import train_embeddings_for_graph

# Weekly or whenever you want to refresh
new_version = train_embeddings_for_graph(your_agent.execution_graph)

# Load new model
integrate_gnn_into_framework(
    your_agent.execution_graph,
    storage_dir="./embeddings"
)
print(f"Updated to {new_version}")


# ============================================================================
# ALTERNATIVE: Standalone Router (If not using full agent)
# ============================================================================
"""
If you just want a routing service without full agent.
"""

from agent_framework.inference_routing import InferenceRouterFactory

# Load pre-trained embeddings
router = InferenceRouterFactory.create_from_embeddings(
    embedding_version_dir="./embeddings/v20260123_140000",
    graph_storage_dir="./execution_paths",
    ann_backend="hnsw"  # Fast for large graphs
)

# Use it
suggested_path = router.route_input("find good items")
# Returns: ["generate", "execute_tool", "end"]


# ============================================================================
# TESTING: Run the Example
# ============================================================================
"""
To verify everything works, run the example script:
"""

# In terminal:
# cd agent_framework
# python gnn_example.py


# ============================================================================
# TROUBLESHOOTING
# ============================================================================
"""
Q: My graph doesn't have any paths yet
A: Run your agent on a few queries first to build up history:
   for query in ["score items", "rank results", ...]:
       agent.go(query)
   Then train_embeddings_for_graph()

Q: I want to use HNSW for speed
A: pip install hnswlib
   Then use ann_backend="hnsw" in InferenceRouterFactory

Q: Can I test different routing strategies?
A: Yes! See GNN_INTEGRATION_PATTERNS.md for RoutingComparison example

Q: How do I rollback to old embeddings?
A: They're all timestamped. Restart with different embedding_version_dir.

Q: Can I use BERT for better query encoding?
A: Yes! See GNN_INTEGRATION_PATTERNS.md for BERTEncoder example.
"""

print(__doc__)
