# Partitioned Subagent State Blueprint (Canonical Definition)

This file is the authoritative schema for the state consumed by `sample_prompt.txt`.
`sample_prompt.txt` is a render of this schema plus live values.

---

## 1) Root State

`State`
- `version: { version_id: int, created_at: datetime }`
- `substates: dict[str, Substate]` (optional; keyed by `partition_id`)
- `goals: list[Goal]`
- `facts: dict[int, Fact]` (key = `fact_id`)
- `tasks: list[Task]`
- `memory: list[Event]` (append-only)
- `version_index: dict[int, tuple[int, int]]` (`version_id -> (event_start_idx, event_end_idx)`)
- `metadata: { last_modified: datetime, schema_version: str }`
- `logging_enabled: bool`
- `log_file_path: Optional[str]`

If `substates` is empty, this behaves as a flat single-state system.

---

## 2) Substate (Child Partition)

`Substate`
- `partition_id: str`
- `version: { version_id: int, created_at: datetime }`
- `goals: list[Goal]`
- `facts: dict[int, Fact]`
- `tasks: list[Task]`
- `memory: list[Event]` (append-only)
- `dependencies: list[str]` (parent `partition_id`s)
- `version_index: dict[int, tuple[int, int]]`
- `metadata: { last_modified: datetime, schema_version: str }`
- `logging_enabled: Optional[bool]` (when set, overrides root)
- `log_file_path: Optional[str]`

---

## 3) Core Domain Objects

`Goal`
- `id: int`
- `description: str`
- `status: "active" | "completed" | "abandoned"`
- `priority: str` (examples: `High`, `Medium`, `Low`)
- `created_at: datetime`
- `updated_at: datetime`

`Fact`
- `id: int`
- `type: str`
- `value: Any`
- `source: "user" | "tool" | "model" | "system"`
- `last_updated: datetime`

`Task`
- `id: int`
- `goal_id: int`
- `description: str`
- `status: "pending" | "in_progress" | "done" | "failed"`
- `assigned_to: str`
- `created_at: datetime`
- `updated_at: datetime`

`Event`
- `event_id: str`
- `version_id: int` (state version after applying this event)
- `type: "fact_update" | "goal_update" | "task_update" | "system_note" | "assignment" | "tool_call" | "rollback"`
- `reference_id: Optional[int | str]`
- `diff: dict[str, Any]`
- `result: Optional["success" | "conflict" | "error_detected"]`
- `metadata: Optional[dict[str, Any]]`
- `timestamp: datetime`

`Proposal`
- `proposal_id: str`
- `target_partition_id: Optional[str]`
- `operations: list[Operation]`
- `timestamp: Optional[datetime]`

`Operation`
- `type: str`
- `parameters: dict[str, Any]`

---

## 4) Runtime Snapshot Blocks (used by prompt rendering)

The prompt view is composed from the state into these sections:
- `SYSTEM STATE` (current version)
- `ACTIVE GOALS`
- `RELEVANT FACTS`
- `QUEUED TASKS`
- `RECENT APPLIED OPERATIONS (Summary)`
- `SUBAGENT RESULTS (Awaiting Integration)`
- `AVAILABLE TOOLS / DATA`
- `ALLOWED OPERATION FUNCTIONS`

---

## 5) Allowed Operation Function Signatures (Canonical)

### State Management

`add_goal(id: int, description: str, priority: str)`

`update_goal(
    goal_id: int,
    description?: str,
    status?: "active" | "completed" | "abandoned",
    priority?: str
)`

`add_fact(
    id: int,
    type: str,
    value: Any,
    source: "user" | "tool" | "model" | "system"
)`

`update_fact(
    fact_id: int,
    value?: Any,
    source?: "user" | "tool" | "model" | "system"
)`

`add_task(id: int, goal_id: int, description: str, assigned_to: str)`

`update_task(
    task_id: int,
    description?: str,
    status?: "pending" | "done" | "failed" | "in_progress",
    assigned_to?: str
)`

### Subagent Coordination

`assign_task(
    task_id: int,
    subagent_partition_id: str,
    initial_goals: list[Goal],
    initial_facts: list[Fact],
    initial_tasks: list[Task]
)`

### External Tooling

`get_tool_schema(tool_name: str)`

`call_tool(tool_name: str, parameters: dict[str, Any])`

### Versioning / Rollback

`replay_state(target_version_id: int) -> State | Substate`

`get_recent_versions_summary(n: int) -> list[dict[str, Any]]`

---

## 6) Read-Only Tool/Data Accessors (Prompt Context)

`list_available_partitions() -> list[str]`

`get_version_summary(version_id: int) -> dict[str, Any]`

`query_tool(tool_name: str, parameters: dict[str, Any]) -> Any`

These are read/data operations used to prepare context; state-changing actions must use `call_tool` or state operations above.

---

## 7) Validation and Execution Flow

1. Receive proposal (`target_partition_id` optional).
2. Validate in strict order:
   - `validate_structure`
   - `validate_references`
   - `validate_semantics`
   - `validate_policy`
3. Apply operations to a cloned state/substate.
4. Emit and append `Event` entries to memory.
5. Increment version and update metadata/index.
6. Replace authoritative state with clone.
7. Return updated state/substate.

If logging is enabled, each emitted event is printed and optionally written to `log_file_path`.

---

## 8) Invariants (Must Always Hold)

- New IDs must be integers greater than the current maximum ID for their object type.
- Updates must reference existing IDs unless the operation is an `add_*`.
- `operations` list cannot be empty.
- `Operation.type` must be one of the canonical signatures in Section 5.
- `Task.goal_id` must reference an existing goal in the same partition or a declared dependency partition.
- Replay/rollback must target an existing `version_id`.

---

## 9) Why This Structure

- Keeps prompt rendering deterministic and aligned with runtime state.
- Enables partition-safe delegation (`assign_task`) without flattening ownership.
- Supports deterministic replay and safe rollback using append-only events.
- Preserves readability by keeping helper definitions in `functions.txt`.