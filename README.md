# agentic_framework

A framework for validated, event-sourced agent state: models propose changes, a
deterministic kernel validates and applies them, and every change is logged and
replayable. Python is the implementation language; the TypeScript under `state/` is a
reference, not the product.

This directory is the project and the git root.

## Layout

```
agentic_framework/                  # the project (git root)
├── AGENTS.md                       # standing working principles: read this first
├── README.md
├── QUICKSTART.md                   # the GNN + ANN quick start (a script, not prose)
├── Dockerfile, docker-compose.yml, requirements.txt, .env
├── .vscode/
├── workspace/                      # the training script and its configuration
├── notes/                          # handoff notes (git-ignored)
├── kernel/                         # the Python kernel: validated, event-sourced state
│   └── src/statekernel/
├── state/                          # the TypeScript reference: schema, functions, runtime
├── old_state/                      # an earlier state implementation, kept for reference
├── agent_framework/                # the importable agent framework package
│   ├── config/, gnn/, history/, logging/, tools/
│   └── core_agent.py, nodes.py, inference_routing.py, exceptions.py
└── git-ignored: .env, test_data/, user_states/, test_state/, __pycache__/, kernel/.venv
```

The agent framework stays importable as `agent_framework`, which is what
`workspace/run_training.sh` expects.

## The kernel

`kernel/` is the Python implementation of the state kernel. Its only runtime
dependency is pydantic v2; pytest, hypothesis, ruff and mypy are for development.

```
cd kernel
python -m venv --system-site-packages .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest -x -q
```

The package is `statekernel`. Its shape: a proposal is validated in a fixed order,
applied to a copy of the node tree in one pass, and committed whole or not at all;
every applied operation leaves an event; any node can be rebuilt from its genesis
snapshot and its events. What a model reads, what it is told when it is wrong, and
the extra rules a host enforces are policies, grouped into named profiles.

`python -m statekernel.probe` runs the scripted scenarios and reports the
measurements, so that every later policy has a number attached.

## The agent framework

The LangChain-era agent framework lives in `agent_framework/`: `core_agent.py` and
`nodes.py` drive it, `tools/` holds the deterministic tools it calls, and `gnn/`
supplies embeddings and an ANN index. `QUICKSTART.md` trains those embeddings from
the execution history under `history/`.

The Docker setup builds the agent container from `requirements.txt` and mounts the
project:

```
docker-compose up --build agent
```

It installs the LangChain, LangGraph and sentence-transformers stack. The kernel
needs none of it: it depends on pydantic alone and runs outside the container.
