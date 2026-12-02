# agentic_framework

Workspace for the agent framework: the code repository, the standing working
principles, and the runtime data.

The aim is a framework for validated, event-sourced agent state: models propose
changes, a deterministic kernel validates and applies them, and every change is
logged and replayable. Python is the implementation language; the TypeScript under
`agent_framework/state/` is a reference, not the product.

## Layout

```
agentic_framework/                  # this workspace (not a git repository)
├── AGENTS.md                       # standing working principles: read this first
├── agent_framework/                # the code repository (git root)
│   ├── kernel/                     # the Python kernel: validated, event-sourced state
│   ├── state/                      # the TypeScript reference: schema, functions, runtime
│   ├── old_state/                  # an earlier state implementation, kept for reference
│   ├── gnn/                        # GNN embeddings and an ANN index
│   ├── tools/                      # the deterministic tool registry
│   ├── config/, history/, logging/
│   └── core_agent.py, nodes.py, inference_routing.py, exceptions.py
├── test_data/, user_states/, workspace/   # runtime data
├── Dockerfile, docker-compose.yml, requirements.txt, .env
└── QUICKSTART.md                   # the GNN + ANN quick start (a script, not prose)
```

`agentic_framework/` is the workspace; `agent_framework/` inside it is the only git
repository, with the remote `github.com/will-the-g/agent_framework`. They used to
be one directory: the repository's first commit carried the `Dockerfile`, `README.md`
and `requirements.txt` that now sit one level up.

## The kernel

`agent_framework/kernel/` is the Python implementation of the state kernel. Its only
runtime dependency is pydantic v2; pytest, hypothesis, ruff and mypy are for
development.

```
cd agent_framework/kernel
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

The LangChain-era agent framework lives in the repository: `core_agent.py` and
`nodes.py` drive it, `tools/` holds the deterministic tools it calls, and `gnn/`
supplies embeddings and an ANN index. `QUICKSTART.md` trains those embeddings from
the execution history under `history/`.

The Docker setup builds the agent container from `requirements.txt` and mounts the
workspace:

```
docker-compose up --build agent
```

It installs the LangChain, LangGraph and sentence-transformers stack. The kernel
needs none of it: it depends on pydantic alone and runs outside the container.
