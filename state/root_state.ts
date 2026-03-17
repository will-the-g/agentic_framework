declare const require: (moduleName: string) => {
  appendFileSync?: (path: string, data: string, options?: { encoding?: string }) => void;
};

const { appendFileSync } = require("fs");

export type DateTime = Date;

export interface StateVersion {
  version_id: number;
  created_at: DateTime;
}

export interface StateMetadata {
  last_modified: DateTime;
  schema_version: string;
}

export type VersionIndex = Record<number, [number, number]>;

export type GoalStatus = "active" | "completed" | "abandoned";

export interface Goal {
  id: number;
  description: string;
  status: GoalStatus;
  priority: string;
  created_at: DateTime;
  updated_at: DateTime;
}

export type FactSource = "user" | "tool" | "model" | "system";

export interface Fact {
  id: number;
  type: string;
  value: unknown;
  source: FactSource;
  last_updated: DateTime;
}

export type TaskStatus = "pending" | "in_progress" | "done" | "failed";

export interface Task {
  id: number;
  goal_id: number;
  description: string;
  status: TaskStatus;
  assigned_to: string;
  created_at: DateTime;
  updated_at: DateTime;
}

export type EventType =
  | "fact_update"
  | "goal_update"
  | "task_update"
  | "system_note"
  | "assignment"
  | "tool_call"
  | "rollback";

export type EventResult = "success" | "conflict" | "error_detected";

export interface Event {
  event_id: string;
  version_id: number;
  type: EventType;
  reference_id: number | string | null;
  diff: Record<string, unknown>;
  result: EventResult | null;
  metadata: Record<string, unknown> | null;
  timestamp: DateTime;
}

export interface ToolDescriptor {
  name: string;
  description: string;
  required_params: string[];
  optional_params: string[];
  returns: string;
}

export type ToolCallStatus = "requested" | "completed" | "failed";

export interface ToolCallRecord {
  call_id: string;
  tool_name: string;
  parameters: Record<string, unknown>;
  status: ToolCallStatus;
  output: unknown | null;
  error: string | null;
  timestamp: DateTime;
  partition_id: string;
}

export interface ChildResultPackage {
  partition_id: string;
  version_id: number;
  summary: {
    active_goal_count: number;
    completed_goal_count: number;
    abandoned_goal_count: number;
    fact_count: number;
    queued_task_count: number;
    recent_versions_summary: Array<Record<string, unknown>>;
  };
  data: {
    goals: Goal[];
    facts: Fact[];
    tasks: Task[];
  };
  outputs: {
    tool_calls: ToolCallRecord[];
    result: unknown | null;
  };
}

export interface IdAllocator {
  next_goal_id: number;
  next_fact_id: number;
  next_task_id: number;
}

export interface CycleBarrier {
  cycle_id: string;
  invoked_children: string[];
  completed_children: string[];
  child_results: Record<string, unknown>;
}

export interface Operation {
  type: string;
  parameters: Record<string, unknown>;
}

export interface Proposal {
  proposal_id: string;
  target_partition_id: string | null;
  operations: Operation[];
  timestamp: DateTime | null;
}

export interface StateNode {
  partition_id: string;
  substates: Record<string, StateNode>;
  version: StateVersion;
  goals: Goal[];
  facts: Record<number, Fact>;
  tasks: Task[];
  memory: Event[];
  version_index: VersionIndex;
  metadata: StateMetadata;
  logging_enabled: boolean;
  log_file_path: string | null;
  dependencies: string[];
  tool_catalog: Record<string, ToolDescriptor>;
  tool_call_log: ToolCallRecord[];
  id_allocator: IdAllocator;
  cycle_barriers: Record<string, CycleBarrier>;
}

export type RootState = StateNode;
export type Substate = StateNode;

export interface PolicyDecision {
  decision: "allow" | "deny" | "requires_review";
  reason?: string;
}

export type PolicyProvider = (input: {
  actor_id: string;
  proposal: Proposal;
  target_partition_id: string | null;
}) => PolicyDecision;

export interface PromptRenderOptions {
  cycle_id?: string;
  recent_versions_n?: number;
  external_context?: {
    available_tools?: string[];
    additional_data?: string[];
  };
}

export interface PromptView {
  current_version: number;
  active_goals: Goal[];
  relevant_facts: Fact[];
  queued_tasks: Task[];
  recent_versions_summary: Array<Record<string, unknown>>;
  subagent_results?: Array<{ partition_id: string; result: unknown }>;
  available_tools?: string[];
}

export interface StateOperations {
  add_goal(description: string, priority: string): null;
  update_goal(
    goal_id: number,
    description?: string,
    status?: GoalStatus,
    priority?: string
  ): null;
  add_fact(type: string, value: unknown, source: FactSource): null;
  update_fact(fact_id: number, value?: unknown, source?: FactSource): null;
  add_task(goal_id: number, description: string, assigned_to: string): null;
  update_task(
    task_id: number,
    description?: string,
    status?: TaskStatus,
    assigned_to?: string
  ): null;
  assign_task(
    task_id: number,
    subagent_partition_id: string,
    initial_goals: Goal[],
    initial_facts: Fact[],
    initial_tasks: Task[]
  ): null;
  get_tool_schema(tool_name: string): ToolDescriptor | null;
  call_tool(tool_name: string, parameters: Record<string, unknown>): ToolCallRecord;
  replay_state(target_version_id: number): RootState | Substate | null;
  get_recent_versions_summary(n: number): Array<Record<string, unknown>> | null;
  list_available_partitions(): string[] | null;
  get_version_summary(version_id: number): Record<string, unknown> | null;
  query_tool(tool_name: string, parameters: Record<string, unknown>): unknown | null;
  complete_child_cycle(
    cycle_id: string,
    child_partition_id: string,
    output?: unknown
  ): ChildResultPackage;
}

function toDate(value: unknown, fallback: Date): Date {
  if (value instanceof Date) {
    return new Date(value);
  }
  if (typeof value === "string" || typeof value === "number") {
    const parsed = new Date(value);
    if (!Number.isNaN(parsed.getTime())) {
      return parsed;
    }
  }
  return new Date(fallback);
}

function cloneGoal(goal: Goal): Goal {
  return {
    ...goal,
    created_at: new Date(goal.created_at),
    updated_at: new Date(goal.updated_at),
  };
}

function cloneFact(fact: Fact): Fact {
  return {
    ...fact,
    last_updated: new Date(fact.last_updated),
  };
}

function cloneTask(task: Task): Task {
  return {
    ...task,
    created_at: new Date(task.created_at),
    updated_at: new Date(task.updated_at),
  };
}

function cloneEvent(event: Event): Event {
  return {
    ...event,
    timestamp: new Date(event.timestamp),
  };
}

function cloneToolCall(record: ToolCallRecord): ToolCallRecord {
  return {
    ...record,
    parameters: { ...record.parameters },
    timestamp: new Date(record.timestamp),
  };
}

function cloneStateNode(node: StateNode): StateNode {
  const clonedSubstates: Record<string, StateNode> = {};
  for (const [id, sub] of Object.entries(node.substates)) {
    clonedSubstates[id] = cloneStateNode(sub);
  }

  const clonedFacts: Record<number, Fact> = {};
  for (const [key, fact] of Object.entries(node.facts)) {
    clonedFacts[Number(key)] = cloneFact(fact);
  }

  const clonedBarriers: Record<string, CycleBarrier> = {};
  for (const [cycleId, barrier] of Object.entries(node.cycle_barriers)) {
    clonedBarriers[cycleId] = {
      cycle_id: barrier.cycle_id,
      invoked_children: [...barrier.invoked_children],
      completed_children: [...barrier.completed_children],
      child_results: { ...barrier.child_results },
    };
  }

  return {
    partition_id: node.partition_id,
    substates: clonedSubstates,
    version: {
      version_id: node.version.version_id,
      created_at: new Date(node.version.created_at),
    },
    goals: node.goals.map((g) => cloneGoal(g)),
    facts: clonedFacts,
    tasks: node.tasks.map((t) => cloneTask(t)),
    memory: node.memory.map((e) => cloneEvent(e)),
    version_index: { ...node.version_index },
    metadata: {
      last_modified: new Date(node.metadata.last_modified),
      schema_version: node.metadata.schema_version,
    },
    logging_enabled: node.logging_enabled,
    log_file_path: node.log_file_path,
    dependencies: [...node.dependencies],
    tool_catalog: { ...node.tool_catalog },
    tool_call_log: node.tool_call_log.map((r) => cloneToolCall(r)),
    id_allocator: {
      next_goal_id: node.id_allocator.next_goal_id,
      next_fact_id: node.id_allocator.next_fact_id,
      next_task_id: node.id_allocator.next_task_id,
    },
    cycle_barriers: clonedBarriers,
  };
}

function collectNodes(root: StateNode): StateNode[] {
  const out: StateNode[] = [];
  const walk = (node: StateNode): void => {
    out.push(node);
    for (const child of Object.values(node.substates)) {
      walk(child);
    }
  };
  walk(root);
  return out;
}

function findNodeByPartitionId(root: StateNode, partitionId: string): StateNode | null {
  if (root.partition_id === partitionId) {
    return root;
  }
  for (const child of Object.values(root.substates)) {
    const found = findNodeByPartitionId(child, partitionId);
    if (found) {
      return found;
    }
  }
  return null;
}

function partitionExists(root: StateNode, partitionId: string): boolean {
  return findNodeByPartitionId(root, partitionId) !== null;
}

function collectMaxIds(root: StateNode): { goal: number; fact: number; task: number } {
  let maxGoal = 0;
  let maxFact = 0;
  let maxTask = 0;

  for (const node of collectNodes(root)) {
    for (const goal of node.goals) {
      if (goal.id > maxGoal) {
        maxGoal = goal.id;
      }
    }

    for (const key of Object.keys(node.facts)) {
      const id = Number(key);
      if (Number.isInteger(id) && id > maxFact) {
        maxFact = id;
      }
    }

    for (const task of node.tasks) {
      if (task.id > maxTask) {
        maxTask = task.id;
      }
    }
  }

  return {
    goal: maxGoal,
    fact: maxFact,
    task: maxTask,
  };
}

function ensureAllocator(root: StateNode): void {
  const maxIds = collectMaxIds(root);
  root.id_allocator.next_goal_id = Math.max(root.id_allocator.next_goal_id, maxIds.goal + 1);
  root.id_allocator.next_fact_id = Math.max(root.id_allocator.next_fact_id, maxIds.fact + 1);
  root.id_allocator.next_task_id = Math.max(root.id_allocator.next_task_id, maxIds.task + 1);
}

function normalizeNode(input: Partial<StateNode>, fallbackPartitionId: string): StateNode {
  const now = new Date();
  const partitionId =
    typeof input.partition_id === "string" && input.partition_id.trim().length > 0
      ? input.partition_id
      : fallbackPartitionId;

  const rawSubstates = (input.substates ?? {}) as Record<string, Partial<StateNode>>;
  const normalizedSubstates: Record<string, StateNode> = {};
  for (const [key, sub] of Object.entries(rawSubstates)) {
    const childFallback =
      typeof sub.partition_id === "string" && sub.partition_id.trim().length > 0
        ? sub.partition_id
        : key;
    normalizedSubstates[childFallback] = normalizeNode(sub, childFallback);
  }

  const normalizedFacts: Record<number, Fact> = {};
  for (const [key, raw] of Object.entries((input.facts ?? {}) as Record<string, Fact>)) {
    const id = Number(key);
    const fallbackDate = now;
    normalizedFacts[id] = {
      id,
      type: raw.type,
      value: raw.value,
      source: raw.source,
      last_updated: toDate(raw.last_updated, fallbackDate),
    };
  }

  const normalizedNode: StateNode = {
    partition_id: partitionId,
    substates: normalizedSubstates,
    version: {
      version_id: input.version?.version_id ?? 0,
      created_at: toDate(input.version?.created_at, now),
    },
    goals: (input.goals ?? []).map((goal) => ({
      id: goal.id,
      description: goal.description,
      status: goal.status,
      priority: goal.priority,
      created_at: toDate(goal.created_at, now),
      updated_at: toDate(goal.updated_at, now),
    })),
    facts: normalizedFacts,
    tasks: (input.tasks ?? []).map((task) => ({
      id: task.id,
      goal_id: task.goal_id,
      description: task.description,
      status: task.status,
      assigned_to: task.assigned_to,
      created_at: toDate(task.created_at, now),
      updated_at: toDate(task.updated_at, now),
    })),
    memory: (input.memory ?? []).map((event) => ({
      event_id: event.event_id,
      version_id: event.version_id,
      type: event.type,
      reference_id: event.reference_id,
      diff: { ...event.diff },
      result: event.result,
      metadata: event.metadata ? { ...event.metadata } : null,
      timestamp: toDate(event.timestamp, now),
    })),
    version_index: { ...(input.version_index ?? {}) },
    metadata: {
      last_modified: toDate(input.metadata?.last_modified, now),
      schema_version: input.metadata?.schema_version ?? "1.0.0",
    },
    logging_enabled: input.logging_enabled === true,
    log_file_path: input.log_file_path ?? null,
    dependencies: [...(input.dependencies ?? [])],
    tool_catalog: { ...(input.tool_catalog ?? {}) },
    tool_call_log: (input.tool_call_log ?? []).map((record) => ({
      call_id: record.call_id,
      tool_name: record.tool_name,
      parameters: { ...record.parameters },
      status: record.status,
      output: record.output ?? null,
      error: record.error ?? null,
      timestamp: toDate(record.timestamp, now),
      partition_id: record.partition_id,
    })),
    id_allocator: {
      next_goal_id: input.id_allocator?.next_goal_id ?? 1,
      next_fact_id: input.id_allocator?.next_fact_id ?? 1,
      next_task_id: input.id_allocator?.next_task_id ?? 1,
    },
    cycle_barriers: { ...(input.cycle_barriers ?? {}) },
  };

  ensureAllocator(normalizedNode);
  return normalizedNode;
}

function emitLog(node: StateNode, event: Event): void {
  if (!node.logging_enabled) {
    return;
  }

  const serialized = JSON.stringify(event);
  console.log(serialized);

  if (!node.log_file_path) {
    return;
  }

  appendFileSync?.(node.log_file_path, `${serialized}\n`, { encoding: "utf8" });
}

function priorityRank(priority: string): number {
  const normalized = priority.trim().toLowerCase();
  if (normalized === "high") {
    return 0;
  }
  if (normalized === "medium") {
    return 1;
  }
  if (normalized === "low") {
    return 2;
  }
  return 3;
}

function summarizeResult(events: Event[]): EventResult | null {
  if (events.length === 0) {
    return null;
  }

  if (events.some((event) => event.result === "error_detected")) {
    return "error_detected";
  }
  if (events.some((event) => event.result === "conflict")) {
    return "conflict";
  }
  return "success";
}

function asRecord(value: unknown, fieldName: string): Record<string, unknown> {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${fieldName} must be an object`);
  }
  return value as Record<string, unknown>;
}

function asString(value: unknown, fieldName: string): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw new Error(`${fieldName} must be a non-empty string`);
  }
  return value;
}

function asInt(value: unknown, fieldName: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new Error(`${fieldName} must be an integer`);
  }
  return value;
}

function asStringArray(value: unknown, fieldName: string): string[] {
  if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) {
    throw new Error(`${fieldName} must be a string array`);
  }
  return value;
}

function checkAllowedFields(
  params: Record<string, unknown>,
  required: string[],
  optional: string[],
  opType: string,
  requireAtLeastOneOptional = false
): void {
  const keys = Object.keys(params);
  const allowed = new Set<string>([...required, ...optional]);

  for (const key of keys) {
    if (!allowed.has(key)) {
      throw new Error(`${opType} contains unknown parameter: ${key}`);
    }
  }

  for (const key of required) {
    if (!(key in params)) {
      throw new Error(`${opType} missing required parameter: ${key}`);
    }
  }

  if (requireAtLeastOneOptional) {
    const hasAnyOptional = optional.some((key) => key in params);
    if (!hasAnyOptional) {
      throw new Error(`${opType} requires at least one updatable field`);
    }
  }
}

const allowedOperationTypes = new Set<string>([
  "add_goal",
  "update_goal",
  "add_fact",
  "update_fact",
  "add_task",
  "update_task",
  "assign_task",
  "complete_child_cycle",
  "get_tool_schema",
  "call_tool",
  "replay_state",
  "get_recent_versions_summary",
]);

function eventTypeForOperation(type: string): EventType {
  if (type === "add_goal" || type === "update_goal") {
    return "goal_update";
  }
  if (type === "add_fact" || type === "update_fact") {
    return "fact_update";
  }
  if (type === "add_task" || type === "update_task") {
    return "task_update";
  }
  if (type === "assign_task") {
    return "assignment";
  }
  if (type === "complete_child_cycle") {
    return "system_note";
  }
  if (type === "call_tool" || type === "get_tool_schema") {
    return "tool_call";
  }
  if (type === "replay_state") {
    return "rollback";
  }
  return "system_note";
}

function operationReferenceId(op: Operation): number | string | null {
  if (op.type === "add_goal" || op.type === "update_goal") {
    return (op.parameters.id ?? op.parameters.goal_id ?? null) as number | string | null;
  }
  if (op.type === "add_fact" || op.type === "update_fact") {
    return (op.parameters.id ?? op.parameters.fact_id ?? null) as number | string | null;
  }
  if (op.type === "add_task" || op.type === "update_task") {
    return (op.parameters.id ?? op.parameters.task_id ?? null) as number | string | null;
  }
  if (op.type === "assign_task") {
    return (op.parameters.task_id ?? null) as number | string | null;
  }
  if (op.type === "complete_child_cycle") {
    return (op.parameters.child_partition_id ?? null) as number | string | null;
  }
  if (op.type === "call_tool" || op.type === "get_tool_schema") {
    return (op.parameters.tool_name ?? null) as number | string | null;
  }
  return null;
}

const allowedEventTypes = new Set<EventType>([
  "fact_update",
  "goal_update",
  "task_update",
  "system_note",
  "assignment",
  "tool_call",
  "rollback",
]);

const allowedEventResults = new Set<EventResult>(["success", "conflict", "error_detected"]);

function validatePersistedEventSchema(event: Event): void {
  if (typeof event.event_id !== "string" || event.event_id.length === 0) {
    throw new Error("event.event_id is invalid");
  }
  if (!Number.isInteger(event.version_id)) {
    throw new Error("event.version_id is invalid");
  }
  if (!allowedEventTypes.has(event.type)) {
    throw new Error("event.type is invalid");
  }
  if (event.result !== null && !allowedEventResults.has(event.result)) {
    throw new Error("event.result is invalid");
  }
  if (
    event.reference_id !== null &&
    typeof event.reference_id !== "number" &&
    typeof event.reference_id !== "string"
  ) {
    throw new Error("event.reference_id is invalid");
  }
  if (event.metadata !== null) {
    asRecord(event.metadata, "event.metadata");
  }
  if (!(event.timestamp instanceof Date) || Number.isNaN(event.timestamp.getTime())) {
    throw new Error("event.timestamp is invalid");
  }
}

function extractOperationFromEvent(event: Event): Operation {
  validatePersistedEventSchema(event);

  const diff = asRecord(event.diff, "event.diff");
  const operation = asRecord(diff.operation, "event.diff.operation");
  const type = asString(operation.type, "event.diff.operation.type");
  const parameters = asRecord(operation.parameters ?? {}, "event.diff.operation.parameters");
  if (event.type !== eventTypeForOperation(type)) {
    throw new Error("event.type does not match stored operation");
  }
  return { type, parameters };
}

function mergeById<T extends { id: number }>(existing: T[], incoming: T[]): T[] {
  const byId = new Map<number, T>();
  for (const item of existing) {
    byId.set(item.id, item);
  }
  for (const item of incoming) {
    if (!byId.has(item.id)) {
      byId.set(item.id, item);
    }
  }
  return [...byId.values()];
}

export class StateRuntime implements StateOperations {
  protected state: StateNode;
  protected policyProvider: PolicyProvider | null = null;

  constructor(data: StateNode) {
    this.state = normalizeNode(data, data.partition_id ?? "root");
  }

  set_policy_provider(provider: PolicyProvider | null): void {
    this.policyProvider = provider;
  }

  get_state_snapshot(): StateNode {
    return cloneStateNode(this.state);
  }

  begin_cycle(cycle_id: string): void {
    const id = asString(cycle_id, "cycle_id");
    if (!this.state.cycle_barriers[id]) {
      this.state.cycle_barriers[id] = {
        cycle_id: id,
        invoked_children: [],
        completed_children: [],
        child_results: {},
      };
    }
  }

  mark_child_invoked(cycle_id: string, child_partition_id: string): void {
    const cycle = asString(cycle_id, "cycle_id");
    const child = asString(child_partition_id, "child_partition_id");
    this.begin_cycle(cycle);
    const barrier = this.state.cycle_barriers[cycle];
    if (!barrier.invoked_children.includes(child)) {
      barrier.invoked_children.push(child);
    }
  }

  mark_child_completed(cycle_id: string, child_partition_id: string, result: unknown): void {
    const cycle = asString(cycle_id, "cycle_id");
    const child = asString(child_partition_id, "child_partition_id");
    this.begin_cycle(cycle);
    const barrier = this.state.cycle_barriers[cycle];
    if (!barrier.completed_children.includes(child)) {
      barrier.completed_children.push(child);
    }
    barrier.child_results[child] =
      this.state.substates[child] !== undefined
        ? this.build_child_result_package(this.state, child, result)
        : result;
  }

  can_finalize_parent_cycle(cycle_id: string): boolean {
    const cycle = asString(cycle_id, "cycle_id");
    const barrier = this.state.cycle_barriers[cycle];
    if (!barrier) {
      return true;
    }
    return barrier.invoked_children.every((child) => barrier.completed_children.includes(child));
  }

  private next_id_for(object_type: "goal" | "fact" | "task", root: StateNode): number {
    ensureAllocator(root);
    if (object_type === "goal") {
      const id = root.id_allocator.next_goal_id;
      root.id_allocator.next_goal_id += 1;
      return id;
    }
    if (object_type === "fact") {
      const id = root.id_allocator.next_fact_id;
      root.id_allocator.next_fact_id += 1;
      return id;
    }

    const id = root.id_allocator.next_task_id;
    root.id_allocator.next_task_id += 1;
    return id;
  }

  private find_goal(node: StateNode, goal_id: number): Goal | null {
    return node.goals.find((goal) => goal.id === goal_id) ?? null;
  }

  private find_fact(node: StateNode, fact_id: number): Fact | null {
    return node.facts[fact_id] ?? null;
  }

  private find_task(node: StateNode, task_id: number): Task | null {
    return node.tasks.find((task) => task.id === task_id) ?? null;
  }

  private validate_structure(proposal: Proposal): void {
    if (!proposal.proposal_id || proposal.proposal_id.trim().length === 0) {
      throw new Error("proposal_id is required");
    }

    if (!Array.isArray(proposal.operations) || proposal.operations.length === 0) {
      throw new Error("operations must be a non-empty list");
    }

    for (const operation of proposal.operations) {
      if (typeof operation.type !== "string" || operation.type.trim().length === 0) {
        throw new Error("operation.type is required");
      }
      asRecord(operation.parameters, `operation.parameters(${operation.type})`);
    }
  }

  private validate_operation_types(proposal: Proposal): void {
    for (const operation of proposal.operations) {
      if (!allowedOperationTypes.has(operation.type)) {
        throw new Error(`unsupported operation type: ${operation.type}`);
      }
    }
  }

  private validate_parameters(proposal: Proposal): void {
    for (const operation of proposal.operations) {
      const params = asRecord(operation.parameters, `${operation.type}.parameters`);

      switch (operation.type) {
        case "add_goal":
          checkAllowedFields(params, ["description", "priority"], [], "add_goal");
          asString(params.description, "add_goal.description");
          asString(params.priority, "add_goal.priority");
          break;
        case "update_goal":
          checkAllowedFields(
            params,
            ["goal_id"],
            ["description", "status", "priority"],
            "update_goal",
            true
          );
          asInt(params.goal_id, "update_goal.goal_id");
          if ("description" in params) {
            asString(params.description, "update_goal.description");
          }
          if ("priority" in params) {
            asString(params.priority, "update_goal.priority");
          }
          if ("status" in params) {
            const status = asString(params.status, "update_goal.status");
            if (!["active", "completed", "abandoned"].includes(status)) {
              throw new Error("update_goal.status must be active|completed|abandoned");
            }
          }
          break;
        case "add_fact":
          checkAllowedFields(params, ["type", "value", "source"], [], "add_fact");
          asString(params.type, "add_fact.type");
          {
            const source = asString(params.source, "add_fact.source");
            if (!["user", "tool", "model", "system"].includes(source)) {
              throw new Error("add_fact.source must be user|tool|model|system");
            }
          }
          break;
        case "update_fact":
          checkAllowedFields(
            params,
            ["fact_id"],
            ["value", "source"],
            "update_fact",
            true
          );
          asInt(params.fact_id, "update_fact.fact_id");
          if ("source" in params) {
            const source = asString(params.source, "update_fact.source");
            if (!["user", "tool", "model", "system"].includes(source)) {
              throw new Error("update_fact.source must be user|tool|model|system");
            }
          }
          break;
        case "add_task":
          checkAllowedFields(
            params,
            ["goal_id", "description", "assigned_to"],
            [],
            "add_task"
          );
          asInt(params.goal_id, "add_task.goal_id");
          asString(params.description, "add_task.description");
          asString(params.assigned_to, "add_task.assigned_to");
          break;
        case "update_task":
          checkAllowedFields(
            params,
            ["task_id"],
            ["description", "status", "assigned_to"],
            "update_task",
            true
          );
          asInt(params.task_id, "update_task.task_id");
          if ("description" in params) {
            asString(params.description, "update_task.description");
          }
          if ("assigned_to" in params) {
            asString(params.assigned_to, "update_task.assigned_to");
          }
          if ("status" in params) {
            const status = asString(params.status, "update_task.status");
            if (!["pending", "in_progress", "done", "failed"].includes(status)) {
              throw new Error("update_task.status must be pending|in_progress|done|failed");
            }
          }
          break;
        case "assign_task":
          checkAllowedFields(
            params,
            ["task_id", "subagent_partition_id"],
            ["initial_goals", "initial_facts", "initial_tasks"],
            "assign_task"
          );
          asInt(params.task_id, "assign_task.task_id");
          asString(params.subagent_partition_id, "assign_task.subagent_partition_id");
          if ("initial_goals" in params) {
            if (!Array.isArray(params.initial_goals)) {
              throw new Error("assign_task.initial_goals must be an array");
            }
          }
          if ("initial_facts" in params) {
            if (!Array.isArray(params.initial_facts)) {
              throw new Error("assign_task.initial_facts must be an array");
            }
          }
          if ("initial_tasks" in params) {
            if (!Array.isArray(params.initial_tasks)) {
              throw new Error("assign_task.initial_tasks must be an array");
            }
          }
          break;
        case "complete_child_cycle":
          checkAllowedFields(
            params,
            ["cycle_id", "child_partition_id"],
            ["output"],
            "complete_child_cycle"
          );
          asString(params.cycle_id, "complete_child_cycle.cycle_id");
          asString(params.child_partition_id, "complete_child_cycle.child_partition_id");
          break;
        case "get_tool_schema":
          checkAllowedFields(params, ["tool_name"], [], "get_tool_schema");
          asString(params.tool_name, "get_tool_schema.tool_name");
          break;
        case "call_tool":
          checkAllowedFields(
            params,
            ["tool_name", "parameters"],
            ["status", "output", "error"],
            "call_tool"
          );
          asString(params.tool_name, "call_tool.tool_name");
          asRecord(params.parameters, "call_tool.parameters");
          if ("status" in params) {
            const status = asString(params.status, "call_tool.status");
            if (!["requested", "completed", "failed"].includes(status)) {
              throw new Error("call_tool.status must be requested|completed|failed");
            }
          }
          if ("error" in params && params.error !== null && typeof params.error !== "string") {
            throw new Error("call_tool.error must be string|null");
          }
          break;
        case "replay_state":
          checkAllowedFields(params, ["target_version_id"], [], "replay_state");
          asInt(params.target_version_id, "replay_state.target_version_id");
          break;
        case "get_recent_versions_summary":
          checkAllowedFields(params, ["n"], [], "get_recent_versions_summary");
          asInt(params.n, "get_recent_versions_summary.n");
          break;
      }
    }
  }

  private validate_references(proposal: Proposal, target: StateNode, contextRoot: StateNode): void {
    const currentGoalIds = new Set<number>(target.goals.map((goal) => goal.id));
    const currentTaskIds = new Set<number>(target.tasks.map((task) => task.id));
    const currentFactIds = new Set<number>(Object.keys(target.facts).map((key) => Number(key)));

    for (const operation of proposal.operations) {
      const params = operation.parameters;
      switch (operation.type) {
        case "update_goal": {
          const goalId = asInt(params.goal_id, "update_goal.goal_id");
          if (!currentGoalIds.has(goalId)) {
            throw new Error("update_goal references non-existent goal_id");
          }
          break;
        }
        case "update_fact": {
          const factId = asInt(params.fact_id, "update_fact.fact_id");
          if (!currentFactIds.has(factId)) {
            throw new Error("update_fact references non-existent fact_id");
          }
          break;
        }
        case "add_task": {
          const goalId = asInt(params.goal_id, "add_task.goal_id");
          let goalExists = currentGoalIds.has(goalId);
          if (!goalExists) {
            for (const dependencyPartition of target.dependencies) {
              const dep = findNodeByPartitionId(contextRoot, dependencyPartition);
              if (dep && dep.goals.some((goal) => goal.id === goalId)) {
                goalExists = true;
                break;
              }
            }
          }

          if (!goalExists) {
            throw new Error("add_task.goal_id must reference goal in node or dependency node");
          }
          break;
        }
        case "update_task": {
          const taskId = asInt(params.task_id, "update_task.task_id");
          if (!currentTaskIds.has(taskId)) {
            throw new Error("update_task references non-existent task_id");
          }
          break;
        }
        case "assign_task": {
          const taskId = asInt(params.task_id, "assign_task.task_id");
          if (!currentTaskIds.has(taskId)) {
            throw new Error("assign_task references non-existent task_id");
          }
          break;
        }
        case "complete_child_cycle": {
          const childPartitionId = asString(
            params.child_partition_id,
            "complete_child_cycle.child_partition_id"
          );
          if (!target.substates[childPartitionId]) {
            throw new Error("complete_child_cycle references non-existent direct child partition");
          }
          break;
        }
      }
    }
  }

  private validate_id_policy(proposal: Proposal): void {
    for (const operation of proposal.operations) {
      if (operation.type === "add_goal" || operation.type === "add_fact" || operation.type === "add_task") {
        if ("id" in operation.parameters) {
          throw new Error(`${operation.type} must not supply id; IDs are framework-owned`);
        }
      }
    }
  }

  private validate_semantics(proposal: Proposal, target: StateNode): void {
    const goalStatus = new Map<number, GoalStatus>(target.goals.map((goal) => [goal.id, goal.status]));
    const taskGoal = new Map<number, number>(target.tasks.map((task) => [task.id, task.goal_id]));
    const seenFieldValue = new Map<string, unknown>();

    const track = (key: string, value: unknown): void => {
      if (!seenFieldValue.has(key)) {
        seenFieldValue.set(key, value);
        return;
      }
      if (seenFieldValue.get(key) !== value) {
        throw new Error("contradictory updates in same proposal");
      }
    };

    for (const operation of proposal.operations) {
      const p = operation.parameters;
      if (operation.type === "update_goal") {
        const goalId = asInt(p.goal_id, "update_goal.goal_id");
        if ("status" in p) {
          const status = asString(p.status, "update_goal.status") as GoalStatus;
          track(`goal:${goalId}:status`, status);
          goalStatus.set(goalId, status);
        }
        if ("description" in p) {
          track(`goal:${goalId}:description`, p.description);
        }
        if ("priority" in p) {
          track(`goal:${goalId}:priority`, p.priority);
        }
      }

      if (operation.type === "add_task") {
        const goalId = asInt(p.goal_id, "add_task.goal_id");
        const status = goalStatus.get(goalId);
        if (status === "completed" || status === "abandoned") {
          throw new Error("cannot add new pending task to completed/abandoned goal");
        }
      }

      if (operation.type === "update_task") {
        const taskId = asInt(p.task_id, "update_task.task_id");
        if ("description" in p) {
          track(`task:${taskId}:description`, p.description);
        }
        if ("assigned_to" in p) {
          track(`task:${taskId}:assigned_to`, p.assigned_to);
        }
        if ("status" in p) {
          const status = asString(p.status, "update_task.status") as TaskStatus;
          track(`task:${taskId}:status`, status);
          if (status === "done") {
            const goalId = taskGoal.get(taskId);
            if (goalId !== undefined && goalStatus.get(goalId) === "abandoned") {
              throw new Error("task cannot be done when its goal is abandoned");
            }
          }
        }
      }

      if (operation.type === "complete_child_cycle") {
        const cycleId = asString(p.cycle_id, "complete_child_cycle.cycle_id");
        const childPartitionId = asString(
          p.child_partition_id,
          "complete_child_cycle.child_partition_id"
        );
        const barrier = target.cycle_barriers[cycleId];
        if (!barrier) {
          throw new Error("complete_child_cycle requires an existing cycle barrier");
        }
        if (!barrier.invoked_children.includes(childPartitionId)) {
          throw new Error("complete_child_cycle requires the child to be invoked first");
        }
        if (barrier.completed_children.includes(childPartitionId)) {
          throw new Error("complete_child_cycle cannot be applied twice for the same child");
        }
      }
    }
  }

  private validate_ordering(proposal: Proposal, target: StateNode, contextRoot: StateNode): void {
    const simRoot = cloneStateNode(contextRoot);
    const simTarget = findNodeByPartitionId(simRoot, target.partition_id);
    if (!simTarget) {
      throw new Error("ordering validation failed: target partition missing in simulation");
    }

    for (const operation of proposal.operations) {
      try {
        this.execute_operation(operation, simTarget, simRoot);
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        throw new Error(`invalid operation ordering for ${operation.type}: ${message}`);
      }
    }
  }

  private validate_policy(
    proposal: Proposal,
    actor_id: string,
    target_partition_id: string | null
  ): PolicyDecision {
    if (actor_id.trim().length === 0) {
      throw new Error("actor_id must be non-empty");
    }

    if (!this.policyProvider) {
      return { decision: "allow" };
    }

    const decision = this.policyProvider({
      actor_id,
      proposal,
      target_partition_id,
    });

    if (decision.decision === "deny") {
      throw new Error(decision.reason ?? "operation denied by policy provider");
    }

    return decision;
  }

  private append_event(
    target: StateNode,
    operation: Operation,
    result: EventResult,
    versionId: number,
    metadata: Record<string, unknown> | null
  ): void {
    const eventIndex = target.memory.length;
    const event: Event = {
      event_id: `evt_${target.partition_id}_${versionId}_${eventIndex}`,
      version_id: versionId,
      type: eventTypeForOperation(operation.type),
      reference_id: operationReferenceId(operation),
      diff: {
        operation,
      },
      result,
      metadata,
      timestamp: new Date(),
    };

    target.memory.push(event);
    emitLog(target, event);
  }

  private apply_add_goal(target: StateNode, id: number, description: string, priority: string): void {
    const now = new Date();
    target.goals.push({
      id,
      description,
      status: "active",
      priority,
      created_at: now,
      updated_at: now,
    });
  }

  private apply_update_goal(
    target: StateNode,
    goal_id: number,
    description?: string,
    status?: GoalStatus,
    priority?: string
  ): void {
    const goal = this.find_goal(target, goal_id);
    if (!goal) {
      throw new Error("goal not found");
    }

    if (description !== undefined) {
      goal.description = description;
    }
    if (status !== undefined) {
      goal.status = status;
    }
    if (priority !== undefined) {
      goal.priority = priority;
    }
    goal.updated_at = new Date();
  }

  private apply_add_fact(target: StateNode, id: number, type: string, value: unknown, source: FactSource): void {
    target.facts[id] = {
      id,
      type,
      value,
      source,
      last_updated: new Date(),
    };
  }

  private apply_update_fact(
    target: StateNode,
    fact_id: number,
    value?: unknown,
    source?: FactSource
  ): void {
    const fact = this.find_fact(target, fact_id);
    if (!fact) {
      throw new Error("fact not found");
    }

    if (value !== undefined) {
      fact.value = value;
    }
    if (source !== undefined) {
      fact.source = source;
    }
    fact.last_updated = new Date();
  }

  private apply_add_task(
    target: StateNode,
    id: number,
    goal_id: number,
    description: string,
    assigned_to: string
  ): void {
    const now = new Date();
    target.tasks.push({
      id,
      goal_id,
      description,
      status: "pending",
      assigned_to,
      created_at: now,
      updated_at: now,
    });
  }

  private apply_update_task(
    target: StateNode,
    task_id: number,
    description?: string,
    status?: TaskStatus,
    assigned_to?: string
  ): void {
    const task = this.find_task(target, task_id);
    if (!task) {
      throw new Error("task not found");
    }

    if (description !== undefined) {
      task.description = description;
    }
    if (status !== undefined) {
      task.status = status;
    }
    if (assigned_to !== undefined) {
      task.assigned_to = assigned_to;
    }
    task.updated_at = new Date();
  }

  private get_version_summary_for_node(node: StateNode, version_id: number): Record<string, unknown> | null {
    const range = node.version_index[version_id];
    if (!range) {
      return null;
    }

    const [start, end] = range;
    const events = node.memory.slice(start, end + 1);

    return {
      version_id,
      actions: events.map((event) => ({
        event_id: event.event_id,
        type: event.type,
        reference_id: event.reference_id,
        diff: event.diff,
      })),
      result: summarizeResult(events),
      metadata: {
        timestamp: events.length > 0 ? events[events.length - 1].timestamp : null,
        event_count: events.length,
      },
    };
  }

  private get_recent_versions_summary_for_node(
    node: StateNode,
    n: number
  ): Array<Record<string, unknown>> {
    const count = asInt(n, "n");
    if (count <= 0) {
      return [];
    }

    const versionIds = Object.keys(node.version_index)
      .map((value) => Number(value))
      .filter((value) => Number.isInteger(value))
      .sort((a, b) => b - a)
      .slice(0, count);

    return versionIds
      .map((versionId) => this.get_version_summary_for_node(node, versionId))
      .filter((summary): summary is Record<string, unknown> => summary !== null);
  }

  private build_child_result_package(
    parent: StateNode,
    child_partition_id: string,
    output?: unknown
  ): ChildResultPackage {
    const child = parent.substates[child_partition_id];
    if (!child) {
      throw new Error("child partition not found");
    }

    const goals = [...child.goals].sort((a, b) => a.id - b.id).map((goal) => cloneGoal(goal));
    const facts = Object.values(child.facts)
      .sort((a, b) => a.id - b.id)
      .map((fact) => cloneFact(fact));
    const tasks = [...child.tasks].sort((a, b) => a.id - b.id).map((task) => cloneTask(task));

    return {
      partition_id: child.partition_id,
      version_id: child.version.version_id,
      summary: {
        active_goal_count: goals.filter((goal) => goal.status === "active").length,
        completed_goal_count: goals.filter((goal) => goal.status === "completed").length,
        abandoned_goal_count: goals.filter((goal) => goal.status === "abandoned").length,
        fact_count: facts.length,
        queued_task_count: tasks.filter(
          (task) => task.status === "pending" || task.status === "in_progress"
        ).length,
        recent_versions_summary: this.get_recent_versions_summary_for_node(child, 5),
      },
      data: {
        goals,
        facts,
        tasks,
      },
      outputs: {
        tool_calls: child.tool_call_log.map((record) => cloneToolCall(record)),
        result: output ?? null,
      },
    };
  }

  private create_child_node(
    parent: StateNode,
    subagent_partition_id: string,
    contextRoot: StateNode
  ): StateNode {
    if (partitionExists(contextRoot, subagent_partition_id)) {
      const existing = findNodeByPartitionId(contextRoot, subagent_partition_id);
      if (existing) {
        return existing;
      }
    }

    const now = new Date();
    const child: StateNode = {
      partition_id: subagent_partition_id,
      substates: {},
      version: {
        version_id: 0,
        created_at: now,
      },
      goals: [],
      facts: {},
      tasks: [],
      memory: [],
      version_index: {},
      metadata: {
        last_modified: now,
        schema_version: parent.metadata.schema_version,
      },
      logging_enabled: parent.logging_enabled,
      log_file_path: parent.log_file_path,
      dependencies: [],
      tool_catalog: { ...parent.tool_catalog },
      tool_call_log: [],
      id_allocator: {
        next_goal_id: contextRoot.id_allocator.next_goal_id,
        next_fact_id: contextRoot.id_allocator.next_fact_id,
        next_task_id: contextRoot.id_allocator.next_task_id,
      },
      cycle_barriers: {},
    };

    parent.substates[subagent_partition_id] = child;
    return child;
  }

  private apply_assign_task(
    target: StateNode,
    task_id: number,
    subagent_partition_id: string,
    initial_goals: Goal[],
    initial_facts: Fact[],
    initial_tasks: Task[],
    contextRoot: StateNode
  ): void {
    const task = this.find_task(target, task_id);
    if (!task) {
      throw new Error("task not found");
    }

    let child = target.substates[subagent_partition_id];
    if (!child) {
      child = this.create_child_node(target, subagent_partition_id, contextRoot);
    }

    task.assigned_to = subagent_partition_id;
    task.updated_at = new Date();

    // Reassign fresh globally-unique IDs so the child can evolve independently.
    // Track the old->new goal ID mapping so task.goal_id references stay consistent.
    const goalIdMap = new Map<number, number>();
    const seededGoals: Goal[] = initial_goals.map((goal) => {
      const newId = this.next_id_for("goal", contextRoot);
      goalIdMap.set(goal.id, newId);
      return { ...cloneGoal(goal), id: newId };
    });

    const seededFacts: Fact[] = initial_facts.map((fact) => {
      const newId = this.next_id_for("fact", contextRoot);
      return { ...cloneFact(fact), id: newId };
    });

    const seededTasks: Task[] = initial_tasks.map((taskItem) => {
      const newId = this.next_id_for("task", contextRoot);
      const remappedGoalId = goalIdMap.get(taskItem.goal_id) ?? taskItem.goal_id;
      return { ...cloneTask(taskItem), id: newId, goal_id: remappedGoalId };
    });

    child.goals = mergeById(child.goals, seededGoals);
    child.tasks = mergeById(child.tasks, seededTasks);
    for (const fact of seededFacts) {
      child.facts[fact.id] = fact;
    }

    child.metadata.last_modified = new Date();
    ensureAllocator(contextRoot);
  }

  private apply_complete_child_cycle(
    target: StateNode,
    cycle_id: string,
    child_partition_id: string,
    output?: unknown
  ): ChildResultPackage {
    const barrier = target.cycle_barriers[cycle_id];
    if (!barrier) {
      throw new Error("cycle barrier not found");
    }
    if (!barrier.invoked_children.includes(child_partition_id)) {
      throw new Error("child partition was not invoked for this cycle");
    }
    if (barrier.completed_children.includes(child_partition_id)) {
      throw new Error("child partition already completed for this cycle");
    }

    const childResult = this.build_child_result_package(target, child_partition_id, output);
    barrier.completed_children.push(child_partition_id);
    barrier.child_results[child_partition_id] = childResult;
    return childResult;
  }

  private apply_resolved_operation(operation: Operation, target: StateNode, contextRoot: StateNode): Record<string, unknown> | null {
    const p = operation.parameters;

    switch (operation.type) {
      case "add_goal":
        this.apply_add_goal(
          target,
          asInt(p.id, "add_goal.id"),
          asString(p.description, "add_goal.description"),
          asString(p.priority, "add_goal.priority")
        );
        return null;
      case "update_goal":
        this.apply_update_goal(
          target,
          asInt(p.goal_id, "update_goal.goal_id"),
          (p.description as string | undefined),
          (p.status as GoalStatus | undefined),
          (p.priority as string | undefined)
        );
        return null;
      case "add_fact":
        this.apply_add_fact(
          target,
          asInt(p.id, "add_fact.id"),
          asString(p.type, "add_fact.type"),
          p.value,
          asString(p.source, "add_fact.source") as FactSource
        );
        return null;
      case "update_fact":
        this.apply_update_fact(
          target,
          asInt(p.fact_id, "update_fact.fact_id"),
          p.value,
          (p.source as FactSource | undefined)
        );
        return null;
      case "add_task":
        this.apply_add_task(
          target,
          asInt(p.id, "add_task.id"),
          asInt(p.goal_id, "add_task.goal_id"),
          asString(p.description, "add_task.description"),
          asString(p.assigned_to, "add_task.assigned_to")
        );
        return null;
      case "update_task":
        this.apply_update_task(
          target,
          asInt(p.task_id, "update_task.task_id"),
          (p.description as string | undefined),
          (p.status as TaskStatus | undefined),
          (p.assigned_to as string | undefined)
        );
        return null;
      case "assign_task": {
        const goals = (Array.isArray(p.initial_goals) ? p.initial_goals : []) as Goal[];
        const facts = (Array.isArray(p.initial_facts) ? p.initial_facts : []) as Fact[];
        const tasks = (Array.isArray(p.initial_tasks) ? p.initial_tasks : []) as Task[];

        this.apply_assign_task(
          target,
          asInt(p.task_id, "assign_task.task_id"),
          asString(p.subagent_partition_id, "assign_task.subagent_partition_id"),
          goals,
          facts,
          tasks,
          contextRoot
        );

        return {
          assigned_task_id: p.task_id,
          subagent_partition_id: p.subagent_partition_id,
          seeded_counts: {
            goals: goals.length,
            facts: facts.length,
            tasks: tasks.length,
          },
        };
      }
      case "complete_child_cycle": {
        const childResult = this.apply_complete_child_cycle(
          target,
          asString(p.cycle_id, "complete_child_cycle.cycle_id"),
          asString(p.child_partition_id, "complete_child_cycle.child_partition_id"),
          p.output
        );
        return {
          child_result: childResult,
        };
      }
      case "get_tool_schema": {
        const toolName = asString(p.tool_name, "get_tool_schema.tool_name");
        return {
          schema: target.tool_catalog[toolName] ?? null,
        };
      }
      case "call_tool": {
        const toolName = asString(p.tool_name, "call_tool.tool_name");
        const toolParams = asRecord(p.parameters, "call_tool.parameters");
        const status = (p.status ?? "requested") as ToolCallStatus;
        const callRecord: ToolCallRecord = {
          call_id: `tc_${target.partition_id}_${target.tool_call_log.length + 1}`,
          tool_name: toolName,
          parameters: { ...toolParams },
          status,
          output: p.output ?? null,
          error: (p.error as string | null | undefined) ?? null,
          timestamp: new Date(),
          partition_id: target.partition_id,
        };

        target.tool_call_log.push(callRecord);
        return {
          tool_call_record: callRecord,
          schema: target.tool_catalog[toolName] ?? null,
        };
      }
      case "replay_state": {
        const targetVersion = asInt(p.target_version_id, "replay_state.target_version_id");
        return {
          replay_preview: this.replay_node_state(target, targetVersion),
        };
      }
      case "get_recent_versions_summary": {
        const n = asInt(p.n, "get_recent_versions_summary.n");
        return {
          versions: this.get_recent_versions_summary_for_node(target, n),
        };
      }
      default:
        throw new Error(`unsupported operation: ${operation.type}`);
    }
  }

  private execute_operation(
    operation: Operation,
    target: StateNode,
    contextRoot: StateNode
  ): { resolvedOperation: Operation; executionResult: Record<string, unknown> | null } {
    const p = asRecord(operation.parameters, `${operation.type}.parameters`);

    if (operation.type === "add_goal") {
      const resolved: Operation = {
        type: operation.type,
        parameters: {
          id: this.next_id_for("goal", contextRoot),
          description: asString(p.description, "add_goal.description"),
          priority: asString(p.priority, "add_goal.priority"),
        },
      };
      const result = this.apply_resolved_operation(resolved, target, contextRoot);
      return { resolvedOperation: resolved, executionResult: result };
    }

    if (operation.type === "add_fact") {
      const resolved: Operation = {
        type: operation.type,
        parameters: {
          id: this.next_id_for("fact", contextRoot),
          type: asString(p.type, "add_fact.type"),
          value: p.value,
          source: asString(p.source, "add_fact.source"),
        },
      };
      const result = this.apply_resolved_operation(resolved, target, contextRoot);
      return { resolvedOperation: resolved, executionResult: result };
    }

    if (operation.type === "add_task") {
      const resolved: Operation = {
        type: operation.type,
        parameters: {
          id: this.next_id_for("task", contextRoot),
          goal_id: asInt(p.goal_id, "add_task.goal_id"),
          description: asString(p.description, "add_task.description"),
          assigned_to: asString(p.assigned_to, "add_task.assigned_to"),
        },
      };
      const result = this.apply_resolved_operation(resolved, target, contextRoot);
      return { resolvedOperation: resolved, executionResult: result };
    }

    const resolved: Operation = {
      type: operation.type,
      parameters: { ...p },
    };
    const result = this.apply_resolved_operation(resolved, target, contextRoot);
    return { resolvedOperation: resolved, executionResult: result };
  }

  private finalize_version(target: StateNode, newVersionId: number, start: number, end: number): void {
    const now = new Date();
    target.version.version_id = newVersionId;
    target.version.created_at = now;
    target.metadata.last_modified = now;
    if (end >= start) {
      target.version_index[newVersionId] = [start, end];
    }
  }

  private run_proposal(
    proposal: Proposal,
    actor_id: string
  ): { root: StateNode; target: StateNode; executionResults: Array<Record<string, unknown> | null> } {
    this.validate_structure(proposal);
    this.validate_operation_types(proposal);
    this.validate_parameters(proposal);

    const workingRoot = cloneStateNode(this.state);
    ensureAllocator(workingRoot);

    const target =
      proposal.target_partition_id === null
        ? workingRoot
        : findNodeByPartitionId(workingRoot, proposal.target_partition_id);

    if (!target) {
      throw new Error("target_partition_id not found");
    }

    this.validate_references(proposal, target, workingRoot);
    this.validate_id_policy(proposal);
    this.validate_semantics(proposal, target);
    this.validate_ordering(proposal, target, workingRoot);
    const policyDecision = this.validate_policy(proposal, actor_id, proposal.target_partition_id);

    const newVersionId = target.version.version_id + 1;
    const eventStart = target.memory.length;
    const executionResults: Array<Record<string, unknown> | null> = [];

    for (const operation of proposal.operations) {
      const { resolvedOperation, executionResult } = this.execute_operation(operation, target, workingRoot);
      executionResults.push(executionResult);
      this.append_event(target, resolvedOperation, "success", newVersionId, {
        actor_id,
        proposal_id: proposal.proposal_id,
        policy_decision: policyDecision.decision,
        policy_reason: policyDecision.reason ?? null,
        execution_result: executionResult,
      });
    }

    const eventEnd = target.memory.length - 1;
    this.finalize_version(target, newVersionId, eventStart, eventEnd);

    return {
      root: workingRoot,
      target,
      executionResults,
    };
  }

  apply_proposal(proposal: Proposal, actor_id = "system"): RootState | Substate {
    const { root, target } = this.run_proposal(proposal, actor_id);
    this.state = root;
    return target;
  }

  private apply_single_operation(operation: Operation): Array<Record<string, unknown> | null> {
    const proposal: Proposal = {
      proposal_id: `single_${operation.type}_${this.state.version.version_id + 1}`,
      target_partition_id: null,
      operations: [operation],
      timestamp: new Date(),
    };

    const { root, executionResults } = this.run_proposal(proposal, "system");
    this.state = root;
    return executionResults;
  }

  add_goal(description: string, priority: string): null {
    this.apply_single_operation({
      type: "add_goal",
      parameters: { description, priority },
    });
    return null;
  }

  update_goal(
    goal_id: number,
    description?: string,
    status?: GoalStatus,
    priority?: string
  ): null {
    const parameters: Record<string, unknown> = { goal_id };
    if (description !== undefined) {
      parameters.description = description;
    }
    if (status !== undefined) {
      parameters.status = status;
    }
    if (priority !== undefined) {
      parameters.priority = priority;
    }

    this.apply_single_operation({
      type: "update_goal",
      parameters,
    });
    return null;
  }

  add_fact(type: string, value: unknown, source: FactSource): null {
    this.apply_single_operation({
      type: "add_fact",
      parameters: { type, value, source },
    });
    return null;
  }

  update_fact(fact_id: number, value?: unknown, source?: FactSource): null {
    const parameters: Record<string, unknown> = { fact_id };
    if (value !== undefined) {
      parameters.value = value;
    }
    if (source !== undefined) {
      parameters.source = source;
    }

    this.apply_single_operation({
      type: "update_fact",
      parameters,
    });
    return null;
  }

  add_task(goal_id: number, description: string, assigned_to: string): null {
    this.apply_single_operation({
      type: "add_task",
      parameters: { goal_id, description, assigned_to },
    });
    return null;
  }

  update_task(
    task_id: number,
    description?: string,
    status?: TaskStatus,
    assigned_to?: string
  ): null {
    const parameters: Record<string, unknown> = { task_id };
    if (description !== undefined) {
      parameters.description = description;
    }
    if (status !== undefined) {
      parameters.status = status;
    }
    if (assigned_to !== undefined) {
      parameters.assigned_to = assigned_to;
    }

    this.apply_single_operation({
      type: "update_task",
      parameters,
    });
    return null;
  }

  assign_task(
    task_id: number,
    subagent_partition_id: string,
    initial_goals: Goal[],
    initial_facts: Fact[],
    initial_tasks: Task[]
  ): null {
    this.apply_single_operation({
      type: "assign_task",
      parameters: {
        task_id,
        subagent_partition_id,
        initial_goals,
        initial_facts,
        initial_tasks,
      },
    });
    return null;
  }

  get_tool_schema(tool_name: string): ToolDescriptor | null {
    const key = asString(tool_name, "tool_name");
    return this.state.tool_catalog[key] ?? null;
  }

  call_tool(tool_name: string, parameters: Record<string, unknown>): ToolCallRecord {
    const results = this.apply_single_operation({
      type: "call_tool",
      parameters: {
        tool_name,
        parameters,
      },
    });

    const record = (results[0] ?? {}) as Record<string, unknown>;
    const toolCallRecord = record.tool_call_record as ToolCallRecord | undefined;
    if (!toolCallRecord) {
      throw new Error("call_tool did not produce a tool call record");
    }
    return toolCallRecord;
  }

  query_tool(tool_name: string, parameters: Record<string, unknown>): unknown | null {
    const schema = this.get_tool_schema(tool_name);
    return {
      tool_name,
      parameters,
      schema,
      mode: "metadata_query",
    };
  }

  complete_child_cycle(
    cycle_id: string,
    child_partition_id: string,
    output?: unknown
  ): ChildResultPackage {
    const parameters: Record<string, unknown> = {
      cycle_id,
      child_partition_id,
    };
    if (output !== undefined) {
      parameters.output = output;
    }

    const results = this.apply_single_operation({
      type: "complete_child_cycle",
      parameters,
    });

    const record = (results[0] ?? {}) as Record<string, unknown>;
    const childResult = record.child_result as ChildResultPackage | undefined;
    if (!childResult) {
      throw new Error("complete_child_cycle did not produce a child result package");
    }
    return childResult;
  }

  list_available_partitions(): string[] | null {
    const all = collectNodes(this.state)
      .map((node) => node.partition_id)
      .filter((id) => id !== this.state.partition_id)
      .sort();
    return all;
  }

  get_version_summary(version_id: number): Record<string, unknown> | null {
    const vid = asInt(version_id, "version_id");
    return this.get_version_summary_for_node(this.state, vid);
  }

  get_recent_versions_summary(n: number): Array<Record<string, unknown>> | null {
    return this.get_recent_versions_summary_for_node(this.state, n);
  }

  private apply_event_diff(target: StateNode, operation: Operation, replayRoot: StateNode): void {
    this.apply_resolved_operation(operation, target, replayRoot);

    if (operation.type === "add_goal" && "id" in operation.parameters) {
      const id = asInt(operation.parameters.id, "event add_goal.id");
      replayRoot.id_allocator.next_goal_id = Math.max(replayRoot.id_allocator.next_goal_id, id + 1);
    }
    if (operation.type === "add_fact" && "id" in operation.parameters) {
      const id = asInt(operation.parameters.id, "event add_fact.id");
      replayRoot.id_allocator.next_fact_id = Math.max(replayRoot.id_allocator.next_fact_id, id + 1);
    }
    if (operation.type === "add_task" && "id" in operation.parameters) {
      const id = asInt(operation.parameters.id, "event add_task.id");
      replayRoot.id_allocator.next_task_id = Math.max(replayRoot.id_allocator.next_task_id, id + 1);
    }
  }

  private replay_node_state(node: StateNode, target_version_id: number): StateNode | null {
    const targetVersion = asInt(target_version_id, "target_version_id");
    if (!node.version_index[targetVersion]) {
      return null;
    }

    const baseline: StateNode = normalizeNode(
      {
        partition_id: node.partition_id,
        substates: {},
        version: {
          version_id: 0,
          created_at: node.version.created_at,
        },
        goals: [],
        facts: {},
        tasks: [],
        memory: [],
        version_index: {},
        metadata: {
          last_modified: node.metadata.last_modified,
          schema_version: node.metadata.schema_version,
        },
        logging_enabled: node.logging_enabled,
        log_file_path: node.log_file_path,
        dependencies: [...node.dependencies],
        tool_catalog: { ...node.tool_catalog },
        tool_call_log: [],
        id_allocator: {
          next_goal_id: 1,
          next_fact_id: 1,
          next_task_id: 1,
        },
        cycle_barriers: {},
      },
      node.partition_id
    );

    const events = node.memory.filter((event) => event.version_id <= targetVersion);

    for (const event of events) {
      const operation = extractOperationFromEvent(event);
      this.apply_event_diff(baseline, operation, baseline);

      const eventIndex = baseline.memory.length;
      baseline.memory.push(cloneEvent(event));

      if (!baseline.version_index[event.version_id]) {
        baseline.version_index[event.version_id] = [eventIndex, eventIndex];
      } else {
        baseline.version_index[event.version_id][1] = eventIndex;
      }

      baseline.version.version_id = event.version_id;
      baseline.version.created_at = new Date(event.timestamp);
      baseline.metadata.last_modified = new Date(event.timestamp);
    }

    ensureAllocator(baseline);
    return baseline;
  }

  replay_state(target_version_id: number): RootState | Substate | null {
    return this.replay_node_state(this.state, target_version_id);
  }

  build_prompt_view(options: PromptRenderOptions = {}): PromptView {
    const recentN = options.recent_versions_n ?? 5;

    if (options.cycle_id && !this.can_finalize_parent_cycle(options.cycle_id)) {
      throw new Error("parent prompt cannot be finalized before invoked children complete");
    }

    const activeGoals = [...this.state.goals]
      .filter((goal) => goal.status === "active")
      .sort((a, b) => {
        const rankDelta = priorityRank(a.priority) - priorityRank(b.priority);
        if (rankDelta !== 0) {
          return rankDelta;
        }
        return a.id - b.id;
      });

    const relevantFacts = Object.values(this.state.facts).sort((a, b) => a.id - b.id);
    const queuedTasks = [...this.state.tasks]
      .filter((task) => task.status === "pending" || task.status === "in_progress")
      .sort((a, b) => a.id - b.id);

    let subagentResults: Array<{ partition_id: string; result: unknown }> | undefined;
    if (options.cycle_id) {
      const barrier = this.state.cycle_barriers[options.cycle_id];
      if (barrier) {
        const entries = barrier.invoked_children
          .filter((child) => barrier.completed_children.includes(child))
          .filter((child) => child in barrier.child_results)
          .map((child) => ({
            partition_id: child,
            result: barrier.child_results[child],
          }));

        if (entries.length > 0) {
          subagentResults = entries;
        }
      }
    }

    const toolNames = new Set<string>(Object.keys(this.state.tool_catalog));
    for (const extra of options.external_context?.available_tools ?? []) {
      toolNames.add(extra);
    }

    const availableTools = [...toolNames].sort();

    return {
      current_version: this.state.version.version_id,
      active_goals: activeGoals,
      relevant_facts: relevantFacts,
      queued_tasks: queuedTasks,
      recent_versions_summary: this.get_recent_versions_summary(recentN) ?? [],
      subagent_results: subagentResults,
      available_tools: availableTools.length > 0 ? availableTools : undefined,
    };
  }

  render_prompt_text(options: PromptRenderOptions = {}): string {
    const view = this.build_prompt_view(options);
    const lines: string[] = [];

    lines.push("SYSTEM STATE");
    lines.push(`Current Version: ${view.current_version}`);
    lines.push("");

    lines.push("ACTIVE GOALS");
    if (view.active_goals.length === 0) {
      lines.push("(none)");
    } else {
      for (const goal of view.active_goals) {
        lines.push(`Goal (ID: ${goal.id}, Priority: ${goal.priority}): ${goal.description}`);
      }
    }
    lines.push("");

    lines.push("RELEVANT FACTS");
    if (view.relevant_facts.length === 0) {
      lines.push("(none)");
    } else {
      for (const fact of view.relevant_facts) {
        lines.push(`Fact (ID: ${fact.id}, source: ${fact.source}): ${String(fact.value)}`);
      }
    }
    lines.push("");

    lines.push("QUEUED TASKS");
    if (view.queued_tasks.length === 0) {
      lines.push("(none)");
    } else {
      for (const task of view.queued_tasks) {
        lines.push(
          `Task (ID: ${task.id}, Goal ID: ${task.goal_id}, assigned to ${task.assigned_to}, status: ${task.status}): ${task.description}`
        );
      }
    }
    lines.push("");

    lines.push("RECENT APPLIED OPERATIONS (Summary)");
    if (view.recent_versions_summary.length === 0) {
      lines.push("(none)");
    } else {
      for (const summary of view.recent_versions_summary) {
        lines.push(`- version ${String(summary.version_id)} result: ${String(summary.result)}`);
      }
    }
    lines.push("");

    if (view.subagent_results && view.subagent_results.length > 0) {
      lines.push("SUBAGENT RESULTS (Awaiting Integration)");
      for (const result of view.subagent_results) {
        lines.push(`Partition: ${result.partition_id}`);
        lines.push(`Summary: ${JSON.stringify(result.result)}`);
      }
      lines.push("");
    }

    if (view.available_tools && view.available_tools.length > 0) {
      lines.push("AVAILABLE TOOLS / DATA");
      for (const toolName of view.available_tools) {
        lines.push(`- ${toolName}`);
      }
      lines.push("");
    }

    return lines.join("\n").trim();
  }
}


