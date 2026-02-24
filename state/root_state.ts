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

export interface RootState {
  version: StateVersion;
  substates?: Record<string, Substate>;
  goals: Goal[];
  facts: Record<number, Fact>;
  tasks: Task[];
  memory: Event[];
  version_index: VersionIndex;
  metadata: StateMetadata;
  logging_enabled: boolean;
  log_file_path: string | null;
}

export interface Substate
  extends Omit<RootState, "substates" | "logging_enabled"> {
  partition_id: string;
  dependencies: string[];
  logging_enabled?: boolean;
}

export interface StateOperations {
  add_goal(id: number, description: string, priority: string): null;
  update_goal(
    goal_id: number,
    description?: string,
    status?: GoalStatus,
    priority?: string
  ): null;
  add_fact(id: number, type: string, value: unknown, source: FactSource): null;
  update_fact(fact_id: number, value?: unknown, source?: FactSource): null;
  add_task(
    id: number,
    goal_id: number,
    description: string,
    assigned_to: string
  ): null;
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
  get_tool_schema(tool_name: string): null;
  call_tool(tool_name: string, parameters: Record<string, unknown>): null;
  replay_state(target_version_id: number): RootState | Substate | null;
  get_recent_versions_summary(n: number): Array<Record<string, unknown>> | null;
  list_available_partitions(): string[] | null;
  get_version_summary(version_id: number): Record<string, unknown> | null;
  query_tool(tool_name: string, parameters: Record<string, unknown>): unknown | null;
}

export class RootStateObject implements RootState, StateOperations {
  version: StateVersion;
  substates?: Record<string, Substate>;
  goals: Goal[];
  facts: Record<number, Fact>;
  tasks: Task[];
  memory: Event[];
  version_index: VersionIndex;
  metadata: StateMetadata;
  logging_enabled: boolean;
  log_file_path: string | null;

  constructor(data: RootState) {
    this.version = data.version;
    this.substates = data.substates;
    this.goals = data.goals;
    this.facts = data.facts;
    this.tasks = data.tasks;
    this.memory = data.memory;
    this.version_index = data.version_index;
    this.metadata = data.metadata;
    this.logging_enabled = data.logging_enabled;
    this.log_file_path = data.log_file_path;
  }

  add_goal(id: number, description: string, priority: string): null {
    return null;
  }

  update_goal(
    goal_id: number,
    description?: string,
    status?: GoalStatus,
    priority?: string
  ): null {
    return null;
  }

  add_fact(id: number, type: string, value: unknown, source: FactSource): null {
    return null;
  }

  update_fact(fact_id: number, value?: unknown, source?: FactSource): null {
    return null;
  }

  add_task(
    id: number,
    goal_id: number,
    description: string,
    assigned_to: string
  ): null {
    return null;
  }

  update_task(
    task_id: number,
    description?: string,
    status?: TaskStatus,
    assigned_to?: string
  ): null {
    return null;
  }

  assign_task(
    task_id: number,
    subagent_partition_id: string,
    initial_goals: Goal[],
    initial_facts: Fact[],
    initial_tasks: Task[]
  ): null {
    return null;
  }

  get_tool_schema(tool_name: string): null {
    return null;
  }

  call_tool(tool_name: string, parameters: Record<string, unknown>): null {
    return null;
  }

  replay_state(target_version_id: number): RootState | Substate | null {
    return null;
  }

  get_recent_versions_summary(n: number): Array<Record<string, unknown>> | null {
    return null;
  }

  list_available_partitions(): string[] | null {
    return null;
  }

  get_version_summary(version_id: number): Record<string, unknown> | null {
    return null;
  }

  query_tool(tool_name: string, parameters: Record<string, unknown>): unknown | null {
    return null;
  }
}

export class SubstateObject implements Substate, StateOperations {
  partition_id: string;
  version: StateVersion;
  goals: Goal[];
  facts: Record<number, Fact>;
  tasks: Task[];
  memory: Event[];
  dependencies: string[];
  version_index: VersionIndex;
  metadata: StateMetadata;
  logging_enabled?: boolean;
  log_file_path: string | null;

  constructor(data: Substate) {
    this.partition_id = data.partition_id;
    this.version = data.version;
    this.goals = data.goals;
    this.facts = data.facts;
    this.tasks = data.tasks;
    this.memory = data.memory;
    this.dependencies = data.dependencies;
    this.version_index = data.version_index;
    this.metadata = data.metadata;
    this.logging_enabled = data.logging_enabled;
    this.log_file_path = data.log_file_path;
  }

  add_goal(id: number, description: string, priority: string): null {
    return null;
  }

  update_goal(
    goal_id: number,
    description?: string,
    status?: GoalStatus,
    priority?: string
  ): null {
    return null;
  }

  add_fact(id: number, type: string, value: unknown, source: FactSource): null {
    return null;
  }

  update_fact(fact_id: number, value?: unknown, source?: FactSource): null {
    return null;
  }

  add_task(
    id: number,
    goal_id: number,
    description: string,
    assigned_to: string
  ): null {
    return null;
  }

  update_task(
    task_id: number,
    description?: string,
    status?: TaskStatus,
    assigned_to?: string
  ): null {
    return null;
  }

  assign_task(
    task_id: number,
    subagent_partition_id: string,
    initial_goals: Goal[],
    initial_facts: Fact[],
    initial_tasks: Task[]
  ): null {
    return null;
  }

  get_tool_schema(tool_name: string): null {
    return null;
  }

  call_tool(tool_name: string, parameters: Record<string, unknown>): null {
    return null;
  }

  replay_state(target_version_id: number): RootState | Substate | null {
    return null;
  }

  get_recent_versions_summary(n: number): Array<Record<string, unknown>> | null {
    return null;
  }

  list_available_partitions(): string[] | null {
    return null;
  }

  get_version_summary(version_id: number): Record<string, unknown> | null {
    return null;
  }

  query_tool(tool_name: string, parameters: Record<string, unknown>): unknown | null {
    return null;
  }
}
