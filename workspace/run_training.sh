#!/bin/bash
# Pre-deployment training script for agentic framework

set -e

# 1. Load config from JSON
python3 -c "from agent_framework.config.config import ConfigManager; ConfigManager('workspace/config.json')"
echo "Config loaded."

# 2. Register tools (assumes tools are in workspace/data/tools and agent_framework/tools)
python3 -c "from agent_framework.tools.tool_registry import register_all_tools; register_all_tools('workspace/data/tools')"
echo "Tools registered."

# 3. Build Historical Execution Graph from prompts
python3 -c "from agent_framework.history.historical_execution_graph import build_graph_from_prompts; build_graph_from_prompts('workspace/sample_prompts.txt', config_path='workspace/config.json')"
echo "Historical Execution Graph built."


# 4. Train GNN from Historical Execution Graph
python3 -c "from agent_framework.gnn.gnn_embeddings import train_gnn_from_graph; train_gnn_from_graph('workspace/data/historical_execution_graph.json')"
echo "GNN training complete."


# 5. Move latest embeddings to workspace/embeddings
EMBEDDINGS_SRC="embeddings"
EMBEDDINGS_DST="workspace/embeddings"

# Find the latest versioned embeddings directory
LATEST_DIR=$(ls -td $EMBEDDINGS_SRC/v* 2>/dev/null | head -1)

if [ -z "$LATEST_DIR" ]; then
	echo "No embeddings found in $EMBEDDINGS_SRC."
	exit 1
fi

# Remove previous embeddings in workspace/embeddings
rm -rf $EMBEDDINGS_DST/*

# Copy latest embeddings to workspace/embeddings
cp -r $LATEST_DIR/* $EMBEDDINGS_DST/

echo "Embeddings are now available in $EMBEDDINGS_DST."
