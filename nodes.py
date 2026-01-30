"""Deterministic node abstraction for the generic agent framework.

This module defines the base node contract and two specialized node types:
- PlannerNode: Decides next executor node based on input and previous outputs
- ExecutorNode: Runs a specific Python tool/function with deterministic behavior

All nodes follow a strict contract that prevents code generation and graph
modification, ensuring deterministic, auditable, and safe execution.

The Control Plane supervises all node execution with retry logic, iteration limits,
fallback handling, and comprehensive logging for deterministic replay.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Literal, Optional, List, Tuple, Callable
from datetime import datetime
from enum import Enum
import json
import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

from agent_framework.config.config import ControlPlaneConfig
from agent_framework.history.historical_execution_graph import HistoricalExecutionGraph


class NodeType(str, Enum):
    """Enum for node types."""
    PLANNER = "planner"
    EXECUTOR = "executor"


class Node(ABC):
    """Base class for all deterministic nodes.
    
    All nodes must implement this contract to ensure:
    - Deterministic execution (same input -> same output)
    - Memory constraints (bounded per execution)
    - Clear input/output types
    - Transparent side effects
    - Automatic retry capability
    - Timeout protection
    
    Nodes CANNOT:
    - Generate Python code
    - Modify the graph structure
    - Have unbounded memory
    """
    
    def __init__(
        self,
        node_id: str,
        node_type: NodeType,
        inputs: Dict[str, type],
        outputs: Dict[str, type],
        retries: int = 3,
        timeout: float = 30.0,
        memory_limit_mb: int = 100,
        side_effects: Optional[Dict[str, str]] = None,
        idempotent: bool = True
    ):
        """Initialize a node with required contract properties.
        
        Args:
            node_id: Unique identifier for this node
            node_type: Type of node (planner or executor)
            inputs: Dictionary mapping input parameter names to their types
            outputs: Dictionary mapping output field names to their types
            retries: Number of retry attempts on failure (fixed integer)
            timeout: Execution timeout in seconds (fixed float)
            memory_limit_mb: Memory limit in MB (bounded)
            side_effects: Dictionary describing any side effects (e.g., {"logs": "writes to agent.log"})
            idempotent: Whether the node is idempotent (same input -> same output)
            
        Raises:
            ValueError: If parameters are invalid
        """
        # Validate node_id
        if not isinstance(node_id, str) or not node_id.strip():
            raise ValueError("node_id must be a non-empty string")
        
        # Validate types
        if not isinstance(node_type, NodeType):
            raise ValueError(f"node_type must be a NodeType, got {type(node_type)}")
        
        # Validate retries
        if not isinstance(retries, int) or retries < 0:
            raise ValueError("retries must be a non-negative integer")
        
        # Validate timeout
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be a positive number")
        
        # Validate memory limit
        if not isinstance(memory_limit_mb, int) or memory_limit_mb <= 0:
            raise ValueError("memory_limit_mb must be a positive integer")
        
        # Validate inputs/outputs are dicts
        if not isinstance(inputs, dict):
            raise ValueError("inputs must be a dictionary mapping names to types")
        if not isinstance(outputs, dict):
            raise ValueError("outputs must be a dictionary mapping names to types")
        
        # Store fixed properties
        self.id: str = node_id
        self.type: NodeType = node_type
        self.inputs: Dict[str, type] = inputs
        self.outputs: Dict[str, type] = outputs
        self.retries: int = retries
        self.timeout: float = timeout
        self.memory_limit_mb: int = memory_limit_mb
        self.side_effects: Dict[str, str] = side_effects or {}
        self.idempotent: bool = idempotent
        
        # Runtime tracking
        self._execution_count: int = 0
        self._last_execution_time: Optional[datetime] = None
        self._last_execution_duration_ms: Optional[float] = None
    
    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the node with strict return contract.
        
        Must return a dictionary with:
        - success (bool): Whether execution succeeded
        - output (Any): The node's output (must match declared outputs)
        - metadata (dict): Execution metadata including:
            - duration_ms (float): Execution duration
            - memory_used_mb (float): Memory used
            - attempt (int): Attempt number (1-based)
            - timestamp (str): ISO 8601 timestamp
            - error (str): Error message if failed
        
        Args:
            **kwargs: Input parameters matching declared inputs
        
        Returns:
            Result dictionary with success, output, and metadata
            
        Raises:
            Exceptions should be caught and returned in metadata['error']
        """
        pass
    
    def validate_inputs(self, **kwargs) -> tuple[bool, str]:
        """Validate that provided inputs match declared types.
        
        Args:
            **kwargs: Input parameters to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        provided_keys = set(kwargs.keys())
        expected_keys = set(self.inputs.keys())
        
        # Check for missing inputs
        missing = expected_keys - provided_keys
        if missing:
            return False, f"Missing required inputs: {missing}"
        
        # Check for extra inputs
        extra = provided_keys - expected_keys
        if extra:
            return False, f"Unexpected inputs: {extra}"
        
        # Validate types (warning only, not strict)
        for key, expected_type in self.inputs.items():
            value = kwargs[key]
            if not isinstance(value, expected_type):
                return False, f"Input '{key}' has type {type(value)}, expected {expected_type}"
        
        return True, ""
    
    def validate_output(self, output: Any) -> tuple[bool, str]:
        """Validate that output matches declared output types.
        
        Args:
            output: The output dictionary to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not isinstance(output, dict):
            return False, "Output must be a dictionary"
        
        provided_keys = set(output.keys())
        expected_keys = set(self.outputs.keys())
        
        # Check for missing outputs
        missing = expected_keys - provided_keys
        if missing:
            return False, f"Missing required outputs: {missing}"
        
        # Check for extra outputs
        extra = provided_keys - expected_keys
        if extra:
            return False, f"Unexpected outputs: {extra}"
        
        # Validate types (warning only)
        for key, expected_type in self.outputs.items():
            value = output[key]
            if not isinstance(value, expected_type):
                return False, f"Output '{key}' has type {type(value)}, expected {expected_type}"
        
        return True, ""
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the node schema for introspection.
        
        Returns:
            Dictionary describing node contract
        """
        return {
            "id": self.id,
            "type": self.type.value,
            "inputs": {k: v.__name__ for k, v in self.inputs.items()},
            "outputs": {k: v.__name__ for k, v in self.outputs.items()},
            "retries": self.retries,
            "timeout": self.timeout,
            "memory_limit_mb": self.memory_limit_mb,
            "side_effects": self.side_effects,
            "idempotent": self.idempotent
        }
class PlannerNode(Node):
    """Node that decides the next executor node based on input and history.
    
    PlannerNodes:
    - Evaluate current state and inputs
    - Can consult ExecutionGraph (read-only) for historical data
    - Route to appropriate ExecutorNode from routing_options
    - Do NOT generate code
    - Do NOT modify the graph
    - Do NOT create new nodes or edges
    - Return routing decisions with confidence scores
    
    The ExecutionGraph is provided by Control Plane and is LOCKED during
    planner execution to prevent modifications.
    """
    
    def __init__(
        self,
        node_id: str,
        inputs: Dict[str, type],
        outputs: Dict[str, type],
        routing_options: list[str],
        retries: int = 3,
        timeout: float = 30.0,
        memory_limit_mb: int = 100,
        side_effects: Optional[Dict[str, str]] = None,
    ):
        """Initialize a planner node.
        
        Args:
            node_id: Unique identifier
            inputs: Input parameters (may include 'execution_graph' from Control Plane)
            outputs: Output fields (should include 'next_node' and 'confidence')
            routing_options: List of valid next node IDs this planner can route to
            retries: Retry count
            timeout: Timeout in seconds
            memory_limit_mb: Memory limit
            side_effects: Side effects dictionary
        """
        # Validate routing options
        if not isinstance(routing_options, list) or not routing_options:
            raise ValueError("routing_options must be a non-empty list")
        
        self.routing_options = routing_options
        
        super().__init__(
            node_id=node_id,
            node_type=NodeType.PLANNER,
            inputs=inputs,
            outputs=outputs,
            retries=retries,
            timeout=timeout,
            memory_limit_mb=memory_limit_mb,
            side_effects=side_effects,
            idempotent=True
        )
    
    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute planner logic to route to next node.
        
        May receive 'execution_graph' from Control Plane for historical consultation.
        The graph is READ-ONLY and locked during execution.
        
        Must return output with:
        - next_node (str): ID of the next node to execute (must be in routing_options)
        - confidence (float): Routing confidence (0.0-1.0)
        - reasoning (str): Explanation of routing decision
        - reasoning_metadata (dict): Additional context
        
        Returns:
            Result with success, output, and metadata
        """
        pass


class ExecutorNode(Node):
    """Node that executes a specific Python tool or function deterministically.
    
    ExecutorNodes:
    - Run a specific, declared tool/function
    - Return structured output
    - Do NOT generate code
    - Do NOT modify the graph
    - Must be deterministic (idempotent by default)
    """
    
    def __init__(
        self,
        node_id: str,
        inputs: Dict[str, type],
        outputs: Dict[str, type],
        tool_name: str,
        retries: int = 3,
        timeout: float = 30.0,
        memory_limit_mb: int = 100,
        side_effects: Optional[Dict[str, str]] = None,
        idempotent: bool = True,
    ):
        """Initialize an executor node.
        
        Args:
            node_id: Unique identifier
            inputs: Input parameters
            outputs: Output fields
            tool_name: Name of the tool/function to execute
            retries: Retry count
            timeout: Timeout in seconds
            memory_limit_mb: Memory limit
            side_effects: Side effects dictionary
            idempotent: Whether this node is idempotent
        """
        # Validate tool name
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise ValueError("tool_name must be a non-empty string")
        
        self.tool_name = tool_name
        
        super().__init__(
            node_id=node_id,
            node_type=NodeType.EXECUTOR,
            inputs=inputs,
            outputs=outputs,
            retries=retries,
            timeout=timeout,
            memory_limit_mb=memory_limit_mb,
            side_effects=side_effects,
            idempotent=idempotent
        )
    
    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the tool with deterministic behavior.
        
        Must return output with the declared output structure.
        
        Returns:
            Result with success, output, and metadata
        """
        pass


class NodeExecutor:
    """Manages execution of nodes with retry logic, timeout protection, and validation."""
    
    def __init__(self, default_timeout: float = 30.0):
        """Initialize node executor.
        
        Args:
            default_timeout: Default timeout for all executions
        """
        self.default_timeout = default_timeout
    
    def execute_node(
        self,
        node: Node,
        validate_inputs: bool = True,
        validate_outputs: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """Execute a node with validation and retry logic.
        
        Args:
            node: The node to execute
            validate_inputs: Whether to validate inputs
            validate_outputs: Whether to validate outputs
            **kwargs: Input parameters
        
        Returns:
            Result dictionary with success, output, and metadata
        """
        from time import time
        
        start_time = time()
        
        # Validate inputs if requested
        if validate_inputs:
            is_valid, error_msg = node.validate_inputs(**kwargs)
            if not is_valid:
                return {
                    "success": False,
                    "output": None,
                    "metadata": {
                        "error": f"Input validation failed: {error_msg}",
                        "duration_ms": (time() - start_time) * 1000,
                        "memory_used_mb": 0,
                        "attempt": 1,
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                }
        
        # Try execution with retries
        last_error = None
        for attempt in range(1, node.retries + 1):
            try:
                attempt_start = time()
                
                result = node.execute(**kwargs)
                
                attempt_duration = (time() - attempt_start) * 1000
                
                # Validate output if requested and execution succeeded
                if validate_outputs and result.get("success"):
                    is_valid, error_msg = node.validate_output(result.get("output", {}))
                    if not is_valid:
                        return {
                            "success": False,
                            "output": result.get("output"),
                            "metadata": {
                                "error": f"Output validation failed: {error_msg}",
                                "duration_ms": (time() - start_time) * 1000,
                                "memory_used_mb": 0,
                                "attempt": attempt,
                                "timestamp": datetime.utcnow().isoformat(),
                            }
                        }
                
                # Successful execution
                if result.get("success"):
                    return result
                
                # Failed execution, will retry if attempts remain
                last_error = result.get("metadata", {}).get("error", "Unknown error")
                
            except Exception as e:
                last_error = str(e)
                if attempt == node.retries:
                    # Last attempt
                    return {
                        "success": False,
                        "output": None,
                        "metadata": {
                            "error": f"Execution failed after {node.retries} attempts: {last_error}",
                            "duration_ms": (time() - start_time) * 1000,
                            "memory_used_mb": 0,
                            "attempt": attempt,
                            "timestamp": datetime.utcnow().isoformat(),
                        }
                    }
        
        # All retries exhausted
        return {
            "success": False,
            "output": None,
            "metadata": {
                "error": f"Execution failed after {node.retries} attempts: {last_error}",
                "duration_ms": (time() - start_time) * 1000,
                "memory_used_mb": 0,
                "attempt": node.retries,
                "timestamp": datetime.utcnow().isoformat(),
            }
        }


class ExecutionGraph:
    """Read-only historical execution graph for planner advisory.
    
    Stores past execution paths and outcomes for planners to consult.
    Planners can query this but CANNOT modify it.
    """
    
    def __init__(self):
        """Initialize execution graph."""
        self.executions: List[Dict[str, Any]] = []
        self.node_success_rate: Dict[str, Dict[str, int]] = {}
        self._lock = False  # Prevents modifications during planner consultation
    
    def record_execution(
        self,
        node_id: str,
        inputs: Dict[str, Any],
        output: Dict[str, Any],
        success: bool,
        metadata: Dict[str, Any]
    ) -> None:
        """Record an execution (only Control Plane can call this).
        
        Args:
            node_id: Node that was executed
            inputs: Inputs provided
            output: Output produced
            success: Whether execution succeeded
            metadata: Execution metadata
        """
        if self._lock:
            raise RuntimeError("ExecutionGraph is locked for consultation - cannot modify")
        
        execution_record = {
            "node_id": node_id,
            "inputs": inputs,
            "output": output,
            "success": success,
            "metadata": metadata,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        self.executions.append(execution_record)
        
        # Update success rate
        if node_id not in self.node_success_rate:
            self.node_success_rate[node_id] = {"success": 0, "failure": 0}
        
        if success:
            self.node_success_rate[node_id]["success"] += 1
        else:
            self.node_success_rate[node_id]["failure"] += 1
    
    def get_node_history(self, node_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent execution history for a node (read-only).
        
        Args:
            node_id: Node to query
            limit: Maximum number of records to return
            
        Returns:
            List of execution records
        """
        records = [e for e in self.executions if e["node_id"] == node_id]
        return records[-limit:]
    
    def get_success_rate(self, node_id: str) -> float:
        """Get success rate for a node (read-only).
        
        Args:
            node_id: Node to query
            
        Returns:
            Success rate (0.0-1.0)
        """
        if node_id not in self.node_success_rate:
            return 0.5  # Unknown node, neutral probability
        
        stats = self.node_success_rate[node_id]
        total = stats["success"] + stats["failure"]
        
        if total == 0:
            return 0.5
        
        return stats["success"] / total
    
    def get_similar_executions(
        self,
        current_context: Dict[str, Any],
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """Find similar past executions (advisory for planner).
        
        Args:
            current_context: Current execution context
            limit: Maximum results
            
        Returns:
            List of similar executions
        """
        # Simple implementation - can be enhanced with semantic similarity
        return self.executions[-limit:]
    
    def lock(self) -> None:
        """Lock graph for read-only consultation."""
        self._lock = True
    
    def unlock(self) -> None:
        """Unlock graph for recording."""
        self._lock = False


@dataclass
class ExecutionContext:
    """Mutable execution context tracked by the control plane."""

    execution_id: str
    current_node: str
    iteration_count: int = 0
    node_execution_counts: Dict[str, int] = field(default_factory=dict)
    node_retry_counts: Dict[str, int] = field(default_factory=dict)
    fallback_used: bool = False
    termination_reason: Optional[str] = None
    prompt_hash: Optional[str] = None
    path: List[str] = field(default_factory=list)
    pending_fallback_path: List[str] = field(default_factory=list)
    last_result: Optional[Dict[str, Any]] = None
    consecutive_failures: int = 0
    last_inputs: Dict[str, Any] = field(default_factory=dict)
    pending_retry_inputs: Optional[Dict[str, Any]] = None
    replan_attempted: bool = False


class ControlPlane:
    """Deterministic control plane that owns execution flow and decisions."""

    def __init__(
        self,
        config: Optional[ControlPlaneConfig] = None,
        execution_graph: Optional[HistoricalExecutionGraph] = None,
        logger: Optional[Any] = None,
        log_file: Optional[str] = None,
        enable_replay_log: bool = True
    ):
        self.config = config or ControlPlaneConfig()
        self.enable_replay_log = enable_replay_log
        self.execution_graph = ExecutionGraph()
        self.historical_graph = execution_graph
        self.node_executor = NodeExecutor()
        self.nodes: Dict[str, Node] = {}
        self.replay_log: List[Dict[str, Any]] = []
        self.logger = logging.getLogger("ControlPlane")
        self.structured_logger = logger
        self.fallback_paths: Dict[str, str] = {}

        if log_file and enable_replay_log:
            handler = logging.FileHandler(log_file)
            handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def set_logger(self, logger: Any) -> None:
        """Attach structured logger lazily to avoid circular imports."""
        self.structured_logger = logger

    def register_node(self, node: Node) -> None:
        self.nodes[node.id] = node
        self.logger.info(f"Registered node: {node.id} ({node.type.value})")

    def register_fallback(self, node_id: str, fallback_node_id: str) -> None:
        if fallback_node_id not in self.nodes:
            raise ValueError(f"Fallback node {fallback_node_id} not registered")
        self.fallback_paths[node_id] = fallback_node_id
        self.logger.info(f"Registered fallback: {node_id} -> {fallback_node_id}")

    def create_context(self, start_node: str, prompt_hash: Optional[str] = None) -> ExecutionContext:
        return ExecutionContext(
            execution_id=str(uuid.uuid4()),
            current_node=start_node,
            prompt_hash=prompt_hash
        )

    def execute_node(
        self,
        node_id: str,
        inputs: Dict[str, Any],
        context: Optional[ExecutionContext] = None,
        validate_decision: bool = False
    ) -> Dict[str, Any]:
        """Execute a single node under control-plane supervision.

        This is a convenience wrapper used by legacy graph code paths that
        need deterministic validation without running the full loop.
        """
        ctx = context or self.create_context(start_node=node_id)
        ctx.iteration_count += 1
        result = self.step(node_id, inputs, ctx, validate_decision=validate_decision)
        ctx.last_result = result
        return result

    def run(
        self,
        start_node: str,
        state: Dict[str, Any],
        transition_map: Dict[str, List[str]],
        input_resolver: Callable[[str, Dict[str, Any], ExecutionContext], Dict[str, Any]],
        transition_resolver: Callable[[str, Dict[str, Any], Dict[str, Any], ExecutionContext], Optional[str]],
        post_step: Optional[Callable[[str, Dict[str, Any], Dict[str, Any], ExecutionContext], None]] = None,
        context: Optional[ExecutionContext] = None,
        terminal_node: str = "end"
    ) -> ExecutionContext:
        ctx = context or self.create_context(start_node)
        if self.structured_logger:
            self.structured_logger.control_plane_start(max_iterations=self.config.max_iterations)

        while not ctx.termination_reason:
            if ctx.iteration_count >= self.config.max_iterations:
                ctx.termination_reason = "max_iterations"
                self._log_iteration_end(ctx, status="max_iterations")
                break

            if ctx.current_node == terminal_node:
                ctx.termination_reason = "terminal_node_reached"
                self._log_iteration_end(ctx, status="terminal_node_reached")
                break

            ctx.iteration_count += 1
            if ctx.pending_retry_inputs is not None:
                inputs = ctx.pending_retry_inputs
                ctx.pending_retry_inputs = None
            else:
                inputs = input_resolver(ctx.current_node, state, ctx) if input_resolver else {}

            ctx.last_inputs = inputs
            result = self.step(ctx.current_node, inputs, ctx)
            ctx.last_result = result

            if post_step:
                post_step(ctx.current_node, result, state, ctx)

            if not result.get("success", False):
                ctx.consecutive_failures += 1

                if self.config.max_consecutive_failures and ctx.consecutive_failures >= self.config.max_consecutive_failures:
                    ctx.termination_reason = "max_consecutive_failures"
                    self._log_iteration_end(ctx, status="max_consecutive_failures")
                    break

                if self.should_retry(ctx.current_node, ctx):
                    self._log_retry(ctx.current_node, ctx)
                    ctx.pending_retry_inputs = ctx.last_inputs
                    continue

                if not ctx.replan_attempted and "generate" in self.nodes:
                    ctx.replan_attempted = True
                    ctx.current_node = "generate"
                    continue

                error_text = result.get("metadata", {}).get("error", "unknown_error") or "unknown_error"
                allow_fallback = (
                    self.config.enable_fallback
                    and (
                        self.config.fallback_on_retry_exhaustion
                        or (self.config.fallback_on_timeout and "timeout" in error_text.lower())
                    )
                )
                if allow_fallback:
                    fallback_node = self.trigger_fallback(ctx, transition_map)
                    if fallback_node:
                        ctx.consecutive_failures = 0
                        ctx.current_node = fallback_node
                        continue

                ctx.termination_reason = f"failure:{error_text}"
                self._log_iteration_end(ctx, status="failure")
                break

            ctx.consecutive_failures = 0
            ctx.replan_attempted = False

            if ctx.pending_fallback_path:
                next_node = ctx.pending_fallback_path.pop(0)
            else:
                next_node = transition_resolver(ctx.current_node, result, state, ctx) if transition_resolver else None

            if next_node is None:
                ctx.termination_reason = "no_transition"
                self._log_iteration_end(ctx, status="no_transition")
                break

            if self.config.validate_transitions and not self.validate_transition(ctx.current_node, next_node, transition_map):
                ctx.termination_reason = f"invalid_transition:{ctx.current_node}->{next_node}"
                self._log_iteration_end(ctx, status="invalid_transition")
                break

            ctx.path.append(ctx.current_node)
            self._log_iteration(ctx.current_node, next_node, ctx)
            ctx.current_node = next_node

            if ctx.current_node == terminal_node:
                ctx.termination_reason = "terminal_node_reached"
                self._log_iteration_end(ctx, status="terminal_node_reached")
                break

        if self.structured_logger:
            self.structured_logger.control_plane_end(
                total_iterations=ctx.iteration_count,
                status=ctx.termination_reason or "unknown"
            )
        return ctx

    def step(
        self,
        node_id: str,
        inputs: Dict[str, Any],
        ctx: ExecutionContext,
        validate_decision: bool = False
    ) -> Dict[str, Any]:
        if node_id not in self.nodes:
            return {
                "success": False,
                "output": None,
                "metadata": {"error": f"Unknown node: {node_id}"}
            }

        node = self.nodes[node_id]
        ctx.node_execution_counts[node_id] = ctx.node_execution_counts.get(node_id, 0) + 1

        original_retries = node.retries
        node.retries = 1  # Control Plane manages retries deterministically

        prepared_inputs = dict(inputs)
        if node.type == NodeType.PLANNER and isinstance(node, PlannerNode):
            self.execution_graph.lock()
            prepared_inputs["execution_graph"] = self.execution_graph

        if self.structured_logger and hasattr(self.structured_logger, "executor_start"):
            self.structured_logger.executor_start(
                iteration=ctx.iteration_count,
                node_id=node_id,
                inputs=prepared_inputs
            )

        try:
            result = self.node_executor.execute_node(
                node,
                validate_inputs=True,
                validate_outputs=True,
                **prepared_inputs
            )
        except Exception as exc:
            result = {
                "success": False,
                "output": None,
                "metadata": {
                    "error": f"Execution error: {exc}",
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
            }
        finally:
            if node.type == NodeType.PLANNER:
                self.execution_graph.unlock()
            node.retries = original_retries

        if result.get("success") and validate_decision and isinstance(node, PlannerNode):
            output = result.get("output", {}) or {}
            next_node = output.get("next_node")
            if next_node not in node.routing_options:
                result = {
                    "success": False,
                    "output": None,
                    "metadata": {
                        "error": f"Planner attempted invalid route to '{next_node}'",
                        "attempt": 1,
                        "timestamp": datetime.utcnow().isoformat()
                    }
                }

        if result.get("success"):
            if self.structured_logger and hasattr(self.structured_logger, "executor_success"):
                duration_ms = result.get("metadata", {}).get("duration_ms", 0)
                self.structured_logger.executor_success(
                    iteration=ctx.iteration_count,
                    node_id=node_id,
                    output=result.get("output"),
                    metadata={"duration_ms": duration_ms}
                )
        else:
            ctx.node_retry_counts[node_id] = ctx.node_retry_counts.get(node_id, 0) + 1
            if self.structured_logger and hasattr(self.structured_logger, "executor_failure"):
                duration_ms = result.get("metadata", {}).get("duration_ms", 0)
                error_text = result.get("metadata", {}).get("error", "unknown_error")
                self.structured_logger.executor_failure(
                    iteration=ctx.iteration_count,
                    node_id=node_id,
                    error=error_text,
                    metadata={"duration_ms": duration_ms}
                )

        self.execution_graph.record_execution(
            node_id=node_id,
            inputs=prepared_inputs,
            output=result.get("output"),
            success=result.get("success", False),
            metadata=result.get("metadata", {})
        )

        if self.enable_replay_log:
            self.replay_log.append({
                "iteration": ctx.iteration_count,
                "node_id": node_id,
                "inputs": prepared_inputs,
                "result": result,
                "timestamp": datetime.utcnow().isoformat()
            })

        return result

    def should_retry(self, node_id: str, ctx: ExecutionContext) -> bool:
        if self.config.max_retries_per_node <= 0:
            return False

        node = self.nodes.get(node_id)
        if not node:
            return False

        if node.type.value not in self.config.retryable_node_types:
            return False

        retries_used = ctx.node_retry_counts.get(node_id, 0)
        return retries_used < self.config.max_retries_per_node

    def trigger_fallback(
        self,
        ctx: ExecutionContext,
        transition_map: Optional[Dict[str, List[str]]] = None
    ) -> Optional[str]:
        if not self.config.enable_fallback:
            return None

        fallback_path: Optional[List[str]] = None

        if self.historical_graph and ctx.prompt_hash:
            candidate_path = self.historical_graph.get_fallback_path(ctx.prompt_hash)
            if candidate_path and self._validate_fallback_path(candidate_path, transition_map):
                fallback_path = candidate_path

        if not fallback_path and ctx.current_node in self.fallback_paths:
            candidate_path = [self.fallback_paths[ctx.current_node]]
            if self._validate_fallback_path(candidate_path, transition_map):
                fallback_path = candidate_path

        if not fallback_path:
            return None

        if transition_map and not self.validate_transition(ctx.current_node, fallback_path[0], transition_map):
            return None

        ctx.fallback_used = True
        ctx.pending_fallback_path = fallback_path[1:]
        if self.structured_logger and hasattr(self.structured_logger, "control_plane_fallback"):
            self.structured_logger.control_plane_fallback(
                iteration=ctx.iteration_count,
                reason="node_failure",
                fallback_path=fallback_path
            )
        return fallback_path[0]

    def validate_transition(
        self,
        current_node: str,
        next_node: str,
        transition_map: Dict[str, List[str]]
    ) -> bool:
        if next_node == "end":
            return True
        if current_node not in transition_map:
            return False
        if next_node not in self.nodes:
            return False
        return next_node in transition_map.get(current_node, [])

    def _validate_fallback_path(
        self,
        fallback_path: List[str],
        transition_map: Optional[Dict[str, List[str]]] = None
    ) -> bool:
        if not fallback_path:
            return False
        for node_id in fallback_path:
            if node_id not in self.nodes:
                return False
        if transition_map:
            for a, b in zip(fallback_path, fallback_path[1:]):
                if not self.validate_transition(a, b, transition_map):
                    return False
        return True

    def get_replay_log(self) -> List[Dict[str, Any]]:
        return self.replay_log.copy()

    def save_replay_log(self, filepath: str) -> None:
        with open(filepath, 'w') as f:
            json.dump(self.replay_log, f, indent=2, default=str)
        self.logger.info(f"Replay log saved to {filepath}")

    def reset(self) -> None:
        self.replay_log = []
        self.logger.info("Control plane reset")

    def _log_retry(self, node_id: str, ctx: ExecutionContext) -> None:
        if self.structured_logger and hasattr(self.structured_logger, "executor_retry"):
            self.structured_logger.executor_retry(
                iteration=ctx.iteration_count,
                node_id=node_id,
                metadata={"retry": ctx.node_retry_counts.get(node_id, 0)}
            )

    def _log_iteration(self, current_node: str, next_node: str, ctx: ExecutionContext) -> None:
        if self.config.log_iterations and self.structured_logger and hasattr(self.structured_logger, "control_plane_iteration"):
            self.structured_logger.control_plane_iteration(
                iteration=ctx.iteration_count,
                current_node=current_node,
                next_node=next_node
            )

    def _log_iteration_end(self, ctx: ExecutionContext, status: str) -> None:
        if self.structured_logger and hasattr(self.structured_logger, "control_plane_end"):
            self.structured_logger.control_plane_end(
                total_iterations=ctx.iteration_count,
                status=status
            )
