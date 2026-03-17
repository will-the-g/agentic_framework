import {
  Proposal,
  StateNode,
  StateRuntime,
  ToolDescriptor,
} from "./root_state";

function assertCondition(condition: unknown, message: string): asserts condition {
  if (!condition) {
    throw new Error(`Assertion failed: ${message}`);
  }
}

function createInitialState(toolCatalog: Record<string, ToolDescriptor>): StateNode {
  const now = new Date();
  return {
    partition_id: "root",
    substates: {},
    version: {
      version_id: 0,
      created_at: now,
    },
    goals: [
      {
        id: 1,
        description: "Prepare a product launch brief",
        status: "active",
        priority: "high",
        created_at: now,
        updated_at: now,
      },
    ],
    facts: {
      1: {
        id: 1,
        type: "user_context",
        value: "Audience is small businesses in North America",
        source: "user",
        last_updated: now,
      },
    },
    tasks: [
      {
        id: 1,
        goal_id: 1,
        description: "Draft the first version of the launch brief",
        status: "pending",
        assigned_to: "planner",
        created_at: now,
        updated_at: now,
      },
    ],
    memory: [],
    version_index: {},
    metadata: {
      last_modified: now,
      schema_version: "1.0.0",
    },
    logging_enabled: false,
    log_file_path: null,
    dependencies: [],
    tool_catalog: toolCatalog,
    tool_call_log: [],
    id_allocator: {
      next_goal_id: 2,
      next_fact_id: 2,
      next_task_id: 2,
    },
    cycle_barriers: {},
  };
}

function proposalOne(): Proposal {
  return {
    proposal_id: "proposal_1",
    target_partition_id: null,
    timestamp: new Date(),
    operations: [
      {
        type: "add_fact",
        parameters: {
          type: "market_signal",
          value: "Segment is growing quickly in Q2",
          source: "model",
        },
      },
      {
        type: "add_task",
        parameters: {
          goal_id: 1,
          description: "Collect 3 competitor positioning examples",
          assigned_to: "planner",
        },
      },
    ],
  };
}

function proposalTwo(): Proposal {
  return {
    proposal_id: "proposal_2",
    target_partition_id: null,
    timestamp: new Date(),
    operations: [
      {
        type: "update_task",
        parameters: {
          task_id: 1,
          status: "in_progress",
        },
      },
      {
        type: "call_tool",
        parameters: {
          tool_name: "market_data_api",
          parameters: {
            query: "SMB collaboration tool benchmarks",
          },
          status: "completed",
          output: {
            avg_trial_to_paid_percent: 11,
            avg_sales_cycle_days: 24,
          },
          error: null,
        },
      },
      {
        type: "add_fact",
        parameters: {
          type: "benchmark",
          value: "Observed conversion range is 8-14%",
          source: "tool",
        },
      },
    ],
  };
}

function printPrompt(label: string, runtime: StateRuntime): string {
  const prompt = runtime.render_prompt_text({
    external_context: {
      available_tools: ["market_data_api"],
      additional_data: ["Keep recommendations pragmatic and short."],
    },
  });

  console.log(`\n=== ${label} ===`);
  console.log(prompt);
  return prompt;
}

function main(): void {
  const toolCatalog: Record<string, ToolDescriptor> = {
    market_data_api: {
      name: "market_data_api",
      description: "Returns market benchmark data",
      required_params: ["query"],
      optional_params: [],
      returns: "JSON benchmark payload",
    },
  };

  const runtime = new StateRuntime(createInitialState(toolCatalog));

  const promptBefore = printPrompt("Prompt Before Proposals", runtime);
  assertCondition(promptBefore.includes("ACTIVE GOALS"), "Initial prompt should include active goals");

  runtime.apply_proposal(proposalOne(), "planner_model");
  const promptAfterProposalOne = printPrompt("Prompt After Proposal 1", runtime);
  assertCondition(
    promptAfterProposalOne.includes("Collect 3 competitor positioning examples"),
    "Prompt after proposal 1 should include the new task"
  );

  runtime.apply_proposal(proposalTwo(), "planner_model");
  const promptAfterProposalTwo = printPrompt("Prompt After Proposal 2", runtime);
  assertCondition(
    promptAfterProposalTwo.includes("benchmark") || promptAfterProposalTwo.includes("Observed conversion range"),
    "Prompt after proposal 2 should include new benchmark fact"
  );

  const snapshot = runtime.get_state_snapshot();
  console.log("\nSimulation complete.");
  console.log(
    JSON.stringify(
      {
        final_version: snapshot.version.version_id,
        total_goals: snapshot.goals.length,
        total_facts: Object.keys(snapshot.facts).length,
        total_tasks: snapshot.tasks.length,
        tool_calls_recorded: snapshot.tool_call_log.length,
      },
      null,
      2
    )
  );
}

main();
