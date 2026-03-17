# Proposed Doc Additions And Remaining Implementation Spec

This file is a complete implementation guidance document for the remaining state-framework work. It is written so another LLM can use it to implement code directly.

This file does not modify current blueprint docs. It proposes what should be added and what code changes must be made.

## 1) Scope And Supersession Rules

The framework must remain independent of any specific agent runtime.

The framework owns:
- deterministic state transitions
- event/version history
- replay
- deterministic prompt rendering from state

The framework does not own:
- real tool execution
- host authentication/authorization model
- business-specific policy

Supersession rules to add to docs:
- Any previous `add_*` operation signatures that require caller-provided IDs are superseded.
- IDs are framework-owned and auto-allocated.
- Root and partition nodes use the same runtime model and operation model.

## 2) Architecture Target (What Code Should Look Like)

### 2.1 Canonical Node Model

All nodes in the hierarchy should use the same shape and behavior.

Required model change:
- Introduce a canonical recursive node type (for example `StateNode`) used by root and partitions.
- `substates` should exist on every node, not only root.

Minimum required fields on each node:
- version
- goals
- facts
- tasks
- memory
- version_index
- metadata
- logging flags/path
- substates (recursive children)

Implementation note:
- If keeping both `RootStateObject` and `SubstateObject`, they must share identical operation semantics.
- If refactoring, prefer one `StateNodeObject` class used for all nodes.

### 2.2 Global ID Allocation Across Tree

IDs must be unique across the whole hierarchy and auto-assigned by framework.

Required behavior:
- add operations do not accept `id` from caller.
- framework computes `id = next_id_for(type)`.
- `next_id_for` must be globally unique across root and all descendants.

Recommended implementation:
- Keep per-type counters in root metadata (for example `id_allocator.next_goal_id`, `next_fact_id`, `next_task_id`).
- Every node resolves allocator from tree root when allocating.
- If allocator missing at load time, bootstrap by scanning entire tree max ID + 1.

Alternative deterministic implementation:
- Recompute max ID across tree on every allocation.
- This is slower but deterministic and avoids counter drift.

### 2.3 Child Execution Barrier + Parallelism

Rules to enforce:
- Parent may dispatch multiple independent children in parallel.
- Parent must not finalize cycle output (including prompt emission for that cycle) until all invoked children complete.
- Only invoked children are part of barrier.

Required state/runtime tracking:
- record invoked children for cycle
- record child completion status
- provide `can_finalize_parent_cycle(parent, cycle_id)` helper

Fan-out/fan-in behavior:
- fan-out: dispatch independent children
- fan-in: wait for invoked set complete
- finalize parent cycle

## 3) Remaining Feature Implementations

### 3.1 Tool Metadata (No Execution)

Required doc behavior:
- tools are metadata only
- framework never runs tools
- framework may record tool intent/results

Required code pieces:
- add `ToolDescriptor` type with fields: `name`, `description`, `required_params`, `optional_params`, `returns`
- add tool catalog source (state field or render-time injected)
- implement `get_tool_schema(tool_name)` as pure lookup
- implement `call_tool(tool_name, parameters)` as state-recording operation only
- implement `query_tool(tool_name, parameters)` as read-only retrieval boundary

Required recorded event shapes:
- request event: `{ tool_name, parameters, status: "requested" }`
- result event: `{ tool_name, parameters, status: "completed" | "failed", output, error }`

### 3.2 Deterministic Prompt Rendering

Required code pieces:
- add pure renderer layer (for example `build_prompt_view(node, external_context)` and `render_prompt_text(view)`)
- no mutation in renderer

Deterministic selection rules to implement:
- active goals: `status == active`, stable order
- facts: stable deterministic order
- queued tasks: stable deterministic order by rule
- recent operations: derived from version summaries

Subagent block rule:
- include only subagents that were invoked and completed with result payload for cycle
- if none, omit block entirely
- never mention unused subagents

Synchronization rule:
- parent prompt for cycle emitted only after invoked child barrier is satisfied

### 3.3 Validation Completeness

Implement explicit validators in pipeline (some are already partial):
- `validate_structure`
- `validate_operation_types`
- `validate_parameters` (new explicit)
- `validate_references`
- `validate_id_policy` (updated for auto-ID)
- `validate_semantics`
- `validate_ordering` (new explicit)
- `validate_policy` (host hook boundary)

Parameter validation requirements:
- enforce per-operation required fields
- enforce type checks and enum checks
- reject malformed payloads
- prefer rejecting unknown fields for strict determinism

Ordering validation requirements:
- proposal interpreted strictly left-to-right
- reject steps that require not-yet-created state
- reject contradictory update sequences

Policy boundary:
- default internal policy: allow unless host policy provider denies/requires review
- host policy handles auth/ownership/business rules

### 3.4 Event Completeness + Replay Safety

Event completeness means event has enough information to replay without guessing.

Required event minimum:
- event_id
- version_id
- type
- result
- timestamp
- diff payload replayable to concrete operation or equivalent deterministic mutation

Implementation requirements:
- `append_event` always writes replay-complete shape
- replay uses only stored event data
- load/replay path validates persisted event schema
- reject malformed persisted events deterministically

### 3.5 Partition Parity

Required behavior:
- same operations valid on root and child nodes
- same validation pipeline
- same replay semantics
- same summary helpers

Required code change:
- remove root-only `assign_task` guard or redefine assignment semantics recursively so behavior is consistent at any node.

## 4) Operation Signature Changes Needed

The following signatures must be updated in docs and code:
- `add_goal(description, priority)`
- `add_fact(type, value, source)`
- `add_task(goal_id, description, assigned_to)`

ID is framework-allocated and returned through:
- operation result metadata
- event reference/diff
- version summary actions

Proposal payload impact:
- remove caller-provided `id` for add operations
- update validators and executor dispatch accordingly

## 5) How Pieces Connect In End-to-End Flow

Per-cycle deterministic flow:
1. Receive proposal for target node.
2. Resolve node and root allocator context.
3. Run validators in fixed order.
4. Apply operations strictly left-to-right.
5. Auto-allocate IDs on add operations.
6. Append replay-complete events.
7. Update version and version index.
8. If child fan-out occurred, wait for invoked children completion barrier.
9. Build deterministic prompt view from finalized node state.
10. Render prompt text with optional host context blocks.

Parallel child behavior within flow:
- parent may launch independent children in parallel
- parent finalization waits on invoked children only
- rendered subagent block includes completed invoked children only

## 6) File-Level Proposed Additions

### For `state.md`
Add sections that define:
- independence boundary (no tool execution)
- recursive same-class hierarchy model
- deterministic parent barrier and child parallelism rules
- framework-owned global ID allocation
- deterministic rendering contract and conditional subagent block

### For `functions.txt`
Add procedural definitions for:
- new `validate_parameters`
- new `validate_ordering`
- updated `validate_id_policy` for auto-ID allocator
- replay-complete `append_event` contract
- root/child parity requirements
- fan-out/fan-in cycle barrier rule

### For `sample_prompt.txt`
Add explicit rendering rules:
- subagent block included only for invoked+completed children
- block omitted when none
- parent prompt emitted after child barrier for cycle
- tools shown as metadata only

## 7) Current Gaps (Must Be Closed For Completion)

These are still open and must be implemented:
- `get_tool_schema`, `call_tool`, `query_tool` are stubs and need metadata-only behavior
- add operation signatures still use caller IDs in interfaces and code
- canonical recursive node model not fully represented in type shape
- explicit `validate_parameters` and `validate_ordering` pipeline integration
- deterministic prompt renderer function/module not yet implemented
- assignment parity across hierarchy needs consistent recursive semantics

## 8) Definition Of Done

System can be considered complete when all are true:
- All nodes (root and partitions) run same operation and replay model.
- IDs are framework-owned, auto-assigned, globally unique across tree.
- Tool functions are metadata/recording only, never execute external tools.
- Validation pipeline includes explicit parameter and ordering validation.
- Events are replay-complete and persisted event schema is validated on replay/load.
- Parent-child barrier + parallel child rules are implemented and tested.
- Prompt renderer is deterministic and enforces conditional subagent block rules.
- Doc signatures and code signatures are aligned with auto-ID and hierarchy model.
