# Stateful Multi-Turn Agentic System

## Overview

This system has been refactored from **single-shot, stateless inference** into an **event-driven, stateful, multi-turn agentic system** with persistent memory and deterministic tool execution.

### ⚠️ Critical: This is NOT Continuous Inference

**The agent runs ONLY when the user sends a request.**

- ✅ User-triggered inference via `go()` method
- ✅ Clear request start and termination
- ✅ Agent idle between requests
- ❌ No background processes
- ❌ No autonomous inference loops
- ❌ No scheduled or continuous execution

## Core Architecture

### State Lifecycle (Per Request)

```
User Request → Load State → Execute → Extract Learnings → Save State → Terminate
```

Each call to `go()` follows this deterministic lifecycle:

1. **Load**: Persistent user state loaded from disk
2. **Execute**: LLM + deterministic tools process request
3. **Extract**: Structured updates extracted from interaction
4. **Update**: State mutated deterministically
5. **Save**: State persisted to disk
6. **Terminate**: Agent returns control to caller

## Key Components

### 1. UserState (`user_state.py`)

Structured, persistent user memory that evolves over time.

**Contains:**
- `preferences`: User preferences and learned weights
- `constraints`: Hard/soft constraints, acceptances, rejections
- `history`: Outcomes, patterns, session summaries (NOT raw transcripts)
- `domain_context`: Domain-specific structured data

**Anti-Pattern Removed:** Raw chat history as memory

**New Pattern:** Normalized, queryable representations

```python
from generic_agent_framework.user_state import UserState

# Create new state
state = UserState(user_id="user_123")

# Update preferences (deterministic)
state.update_preferences({"feature_weights": {"quality": 0.8}})

# Record acceptance/rejection
state.record_acceptance(item={"id": 5}, reason="meets criteria")
state.record_rejection(item={"id": 3}, reason="too expensive")

# Add constraints
state.add_constraint(
    {"field": "price", "operator": "<", "value": 100},
    is_hard=True
)
```

### 2. StateManager (`state_manager.py`)

Handles persistent storage with atomic writes and file locking.

**Features:**
- JSON serialization
- Atomic file writes (temp file + rename)
- File locking for concurrent access (where supported)
- Automatic directory creation

```python
from generic_agent_framework.state_manager import StateManager

manager = StateManager(state_dir="./user_states")

# Load state (creates new if doesn't exist)
state = manager.load_state("user_123")

# Save state (atomic write)
success = manager.save_state(state)

# List all users
users = manager.list_users()
```

### 3. Deterministic Tools (`deterministic_tools.py`)

Tools for constraint checking, scoring, and ranking that produce **authoritative outputs** the LLM cannot override.

**Available Tools:**

#### `check_constraints`
Check items against hard and soft constraints.

```python
result = tools.execute(
    "check_constraints",
    items=[...],
    hard_constraints=[{"field": "price", "operator": "<", "value": 100}],
    soft_constraints=[{"field": "rating", "operator": ">=", "value": 4}]
)
# Returns: {passed: [...], failed: [...]}
```

#### `score_items`
Score items using weighted features (deterministic).

```python
result = tools.execute(
    "score_items",
    items=[...],
    feature_weights={"quality": 0.7, "price": 0.3},
    normalize=True
)
# Returns: scored items sorted by score
```

#### `rank_items`
Rank items based on criteria and history.

```python
result = tools.execute(
    "rank_items",
    items=[...],
    criteria=[{"field": "score", "direction": "desc"}],
    acceptances=state.constraints.acceptances,
    rejections=state.constraints.rejections
)
# Returns: ranked items with history bias applied
```

#### `extract_state_updates`
Extract structured state updates from interaction.

```python
result = tools.execute(
    "extract_state_updates",
    interaction_log=["message1", "message2", ...],
    current_state=state.to_dict()
)
# Returns: structured updates to apply
```

### 4. Refactored BaseAgent (`core_agent.py`)

**New Initialization Parameters:**

```python
agent = BaseAgent(
    llm=your_llm,
    enable_state_persistence=True,  # Enable state management
    state_dir="./user_states",      # Where to store state
    # ... existing parameters
)
```

**Updated `go()` Method:**

```python
# User-triggered inference with state lifecycle
log, result = agent.go(
    prompt="Your query here",
    user_id="user_123"  # Required for state management
)
```

**Workflow Enhancements:**

1. **State Context Injection**: System prompt includes user state
2. **Tool Call Support**: New `<tool_call>` tag for deterministic tools
3. **Automatic State Extraction**: Learnings extracted after each request
4. **Persistent Memory**: State saved automatically

## Separation of Concerns

### LLM Responsibilities
- Interpret user intent
- Plan action sequences
- Generate explanations
- Decide WHICH tools to call

### Deterministic Tools Responsibilities
- Evaluate constraints (pass/fail)
- Score items (numerical computation)
- Rank items (sorting logic)
- Extract structured state updates

### Orchestrator Responsibilities
- Load/save state
- Route between nodes
- Manage execution flow
- Enforce state transitions

## Usage Examples

### Example 1: Multi-Turn Personalization

```python
from generic_agent_framework.core_agent import BaseAgent

class MyAgent(BaseAgent):
    def _get_domain_prompt(self):
        return "You help users find items based on preferences."

# Initialize once
agent = MyAgent(llm=your_llm, enable_state_persistence=True)

# Session 1: Learn preference
log1, result1 = agent.go(
    prompt="I prefer high quality items",
    user_id="alice"
)
# State: preferences.feature_weights = {"quality": 0.8}

# Session 2: Apply learned preference (same day or weeks later)
log2, result2 = agent.go(
    prompt="Show me top 5 items",
    user_id="alice"  # State automatically loaded
)
# Agent uses stored quality preference for scoring

# Session 3: Add constraint
log3, result3 = agent.go(
    prompt="Only show items under $50",
    user_id="alice"
)
# State: hard_constraints += [price < 50]

# Session 4: Everything remembered
log4, result4 = agent.go(
    prompt="Show items again",
    user_id="alice"
)
# Uses quality preference + price constraint + history
```

### Example 2: LLM Calls Deterministic Tools

The LLM can invoke deterministic tools using `<tool_call>` tags:

```python
# LLM generates:
"""
I'll check these items against your constraints.

<tool_call>check_constraints(
    items=[...],
    hard_constraints=[{"field": "price", "operator": "<", "value": 50}]
)</tool_call>
"""

# System executes tool deterministically
# Returns authoritative result
# LLM receives result and explains it (cannot override)
```

### Example 3: Disabling State Persistence

```python
# For stateless operation
agent = MyAgent(
    llm=your_llm,
    enable_state_persistence=False  # No persistent state
)

# Each request is independent
log, result = agent.go(prompt="Query", user_id="any")
```

## Design Principles

### ✅ What Makes This System Stateful but NOT Continuous

1. **User-Triggered Only**: Every inference explicitly initiated by `go()` call
2. **Persistent Between Requests**: State saved to disk after each request
3. **Loaded Per Request**: State loaded at start of each `go()` call
4. **Deterministic Evolution**: State updates are explicit and logged
5. **No Background Activity**: Agent completely idle between requests

### ✅ How State Improves Over Time

State evolution happens **through user interactions**, not autonomous learning:

- User preferences → Stored as feature weights
- User feedback → Recorded as acceptances/rejections
- User constraints → Stored as hard/soft constraints
- Interaction patterns → Extracted and stored
- Raw history → Summarized, then discarded

### ✅ Deterministic Tool Outputs are Authoritative

```python
# Anti-Pattern (OLD):
# LLM: "These 3 items look good based on constraints"
# (LLM hallucinates constraint satisfaction)

# Correct Pattern (NEW):
# 1. LLM calls: check_constraints(items, constraints)
# 2. Tool returns: {passed: [item1, item2], failed: [item3]}
# 3. LLM explains tool output (cannot override it)
```

## File Structure

```
generic_agent_framework/
├── core_agent.py              # Refactored agent with state lifecycle
├── user_state.py              # Structured user state classes
├── state_manager.py           # Persistent state storage
├── deterministic_tools.py     # Authoritative tools (scoring, ranking, etc.)
├── example_stateful_usage.py  # Usage demonstrations
└── README_STATEFUL.md         # This file
```

## Migration Guide

### Before (Single-Shot)

```python
agent = BaseAgent(llm=llm)
log, result = agent.go("Do something")
# No memory, no state, no personalization
```

### After (Stateful Multi-Turn)

```python
agent = BaseAgent(
    llm=llm,
    enable_state_persistence=True,
    state_dir="./user_states"
)

# Request 1
log1, result1 = agent.go("I prefer X", user_id="user_1")
# State saved

# Request 2 (same user, later)
log2, result2 = agent.go("Show me items", user_id="user_1")
# State loaded automatically, personalization applied
```

## Debugging and Observability

### State Inspection

```python
from generic_agent_framework.state_manager import StateManager

manager = StateManager()

# Export state for debugging
state_dict = manager.export_state("user_123")
print(json.dumps(state_dict, indent=2))

# Check state version
state = manager.load_state("user_123")
print(f"Version: {state.version}")
print(f"Interactions: {state.history.total_interactions}")
```

### Lifecycle Logging

The agent logs each lifecycle step:

```
[STATE LIFECYCLE] Loading state for user: user_123
[STATE LIFECYCLE] Loaded state (version 5, 12 interactions)
[STATE LIFECYCLE] Executing workflow...
[STATE LIFECYCLE] Extracting learnings from interaction...
  - Updated preferences: ['feature_weights']
  - Added session summary
  - Total interactions: 13
[STATE LIFECYCLE] Saving state (new version 6)...
[STATE LIFECYCLE] State saved successfully
[STATE LIFECYCLE] Request complete. Agent idle.
```

## Testing

### Test State Persistence

```python
# Create state
state1 = UserState(user_id="test")
state1.update_preferences({"test": "value"})

# Save
manager = StateManager()
manager.save_state(state1)

# Load in new instance
state2 = manager.load_state("test")
assert state2.preferences.domain_prefs["test"] == "value"
```

### Test Deterministic Tools

```python
from generic_agent_framework.deterministic_tools import ItemScorer

scorer = ItemScorer()
result = scorer.execute(
    items=[{"id": 1, "quality": 0.8}, {"id": 2, "quality": 0.6}],
    feature_weights={"quality": 1.0}
)

assert result["success"]
assert len(result["result"]["scored_items"]) == 2
# Deterministic: same input always gives same output
```

## FAQ

**Q: Is this continuous inference?**

A: No. The agent runs only when `go()` is called. There is no background loop.

**Q: How does state improve over time?**

A: Through user interactions. Each request extracts learnings and updates state deterministically.

**Q: Can the LLM override tool outputs?**

A: No. Deterministic tool outputs are authoritative. The LLM can only explain them.

**Q: What happens to chat history?**

A: It's extracted into structured state (preferences, constraints, patterns), then summarized or discarded.

**Q: Can I disable state persistence?**

A: Yes. Set `enable_state_persistence=False` for stateless operation.

**Q: How do I handle multiple users?**

A: Each user gets a separate `user_id`. State is isolated per user.

**Q: Is state thread-safe?**

A: File locking is used where supported (Unix). For high concurrency, consider a database backend.

## Design Philosophy

> "The system should improve over time because state evolves — not because inference runs continuously."

This system demonstrates:

- ✅ Stateful without being continuous
- ✅ Personalized without being autonomous
- ✅ Deterministic where it matters
- ✅ Flexible where appropriate
- ✅ Auditable and debuggable
- ✅ Production-ready architecture

## Next Steps

1. **Enhance State Extraction**: Use LLM to extract richer structured updates
2. **Semantic Filtering**: Filter state context by relevance to query
3. **Tool Composition**: Chain deterministic tools
4. **State Migration**: Version state schema for backwards compatibility
5. **Analytics**: Track state evolution metrics

---

**Key Takeaway**: This is a stateful, user-triggered agentic system that learns incrementally through interactions, not a continuous inference system.
