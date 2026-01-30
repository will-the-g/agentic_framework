"""Centralized structured logging for agent framework.

This module provides deterministic, queryable logging for:
- Node executions and results
- Planner decisions
- Control plane actions
- Retries and fallback triggers
- Metadata and context

Logs are structured for easy client inspection, auditing, and deterministic replay.
Same inputs → same logged sequence enables full execution reproducibility.
"""

import json
import os
from typing import List, Dict, Any, Optional, Literal
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, asdict, field


class EventType(Enum):
    """Types of events that can be logged."""
    
    # Planner events
    PLANNER_START = "planner_start"
    PLANNER_DECISION = "planner_decision"
    PLANNER_END = "planner_end"
    
    # Executor events
    EXECUTOR_START = "executor_start"
    EXECUTOR_SUCCESS = "executor_success"
    EXECUTOR_FAILURE = "executor_failure"
    EXECUTOR_TIMEOUT = "executor_timeout"
    EXECUTOR_RETRY = "executor_retry"
    
    # Control plane events
    CONTROL_PLANE_START = "control_plane_start"
    CONTROL_PLANE_END = "control_plane_end"
    CONTROL_PLANE_ITERATION = "control_plane_iteration"
    CONTROL_PLANE_FALLBACK = "control_plane_fallback"
    
    # Tool events
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_SUCCESS = "tool_call_success"
    TOOL_CALL_FAILURE = "tool_call_failure"
    
    # State events
    STATE_UPDATE = "state_update"
    STATE_CHECKPOINT = "state_checkpoint"
    CONFIG_UPDATE = "config_update"
    
    # Session events
    SESSION_START = "session_start"
    SESSION_END = "session_end"


@dataclass
class LogEntry:
    """Single log entry with structured data.
    
    Attributes:
        timestamp: ISO 8601 timestamp of event
        event_type: Type of event (see EventType)
        node_id: ID of node being executed (if applicable)
        session_id: Session identifier for grouping
        iteration: Control plane iteration number
        level: "info", "warning", "error", "debug"
        message: Human-readable message
        data: Event-specific structured data
        metadata: Additional context (duration, memory, attempt count, etc.)
        parent_event_id: ID of parent event (for nesting)
        event_id: Unique event identifier
    """
    
    timestamp: str
    event_type: str
    session_id: str
    node_id: Optional[str] = None
    iteration: int = 0
    level: str = "info"
    message: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    parent_event_id: Optional[str] = None
    event_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LogEntry":
        """Create from dictionary."""
        return cls(**data)


class LogFormatter:
    """Base class for log formatters."""
    
    def format(self, entry: LogEntry) -> str:
        """Format a log entry for output."""
        raise NotImplementedError


class JSONFormatter(LogFormatter):
    """Format logs as JSON."""
    
    def format(self, entry: LogEntry) -> str:
        """Return JSON string."""
        return json.dumps(entry.to_dict(), indent=2)


class ConsoleFormatter(LogFormatter):
    """Format logs for console output."""
    
    def format(self, entry: LogEntry) -> str:
        """Return formatted console string."""
        timestamp = entry.timestamp[-12:-4]  # HH:MM:SS
        node = f"[{entry.node_id}]" if entry.node_id else ""
        level = entry.level.upper()
        
        # Color codes
        colors = {
            "info": "\033[0m",
            "warning": "\033[33m",
            "error": "\033[31m",
            "debug": "\033[36m"
        }
        color = colors.get(entry.level, "")
        reset = "\033[0m"
        
        parts = [
            f"{color}{timestamp}{reset}",
            f"{level}",
            node,
            f"[iter {entry.iteration}]" if entry.iteration > 0 else "",
            entry.message
        ]
        
        line = " ".join(p for p in parts if p)
        
        # Add data if present
        if entry.data:
            line += f" {json.dumps(entry.data)}"
        
        return line


class CompactFormatter(LogFormatter):
    """Compact single-line format."""
    
    def format(self, entry: LogEntry) -> str:
        """Return compact line."""
        # Handle both EventType enum and string values
        event_str = entry.event_type.value if hasattr(entry.event_type, 'value') else entry.event_type
        parts = [
            entry.timestamp[-8:],  # HH:MM:SS
            event_str.split("_")[0][:3].upper(),  # EVT → PLN, EXE, CTL, etc
            entry.node_id or "-",
            entry.message[:40].ljust(40),
            str(entry.metadata.get("duration_ms", "-"))
        ]
        return " | ".join(parts)


class AgentLogger:
    """Centralized logger for agent framework.
    
    Collects structured logs from all components with optional
    persistence and replay support.
    """
    
    def __init__(
        self,
        session_id: str,
        storage_dir: Optional[str] = None,
        enable_console: bool = True,
        console_formatter: Optional[LogFormatter] = None,
        enable_persistence: bool = True
    ):
        """Initialize agent logger.
        
        Args:
            session_id: Unique session identifier
            storage_dir: Directory for persistent logs (if enable_persistence)
            enable_console: Whether to print logs to console
            console_formatter: Custom formatter for console output
            enable_persistence: Whether to persist logs to disk
        """
        self.session_id = session_id
        self.storage_dir = storage_dir
        self.enable_console = enable_console
        self.enable_persistence = enable_persistence
        self.console_formatter = console_formatter or CompactFormatter()
        
        # Log storage
        self.entries: List[LogEntry] = []
        self.event_counter = 0
        
        # Create storage directory if needed
        if self.enable_persistence and storage_dir:
            os.makedirs(storage_dir, exist_ok=True)
            self.log_file = os.path.join(storage_dir, f"session_{session_id}.jsonl")
        else:
            self.log_file = None
        
        print(f"Logger initialized for session {session_id[:8]}...")
    
    def _generate_event_id(self) -> str:
        """Generate unique event ID."""
        self.event_counter += 1
        return f"{self.session_id}_{self.event_counter:05d}"
    
    def _log(
        self,
        event_type: str,
        message: str = "",
        node_id: Optional[str] = None,
        level: str = "info",
        data: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        iteration: int = 0,
        parent_event_id: Optional[str] = None
    ) -> str:
        """Internal method to create and store log entry.
        
        Returns:
            Event ID for linking child events
        """
        event_id = self._generate_event_id()
        
        entry = LogEntry(
            timestamp=datetime.utcnow().isoformat(),
            event_type=event_type,
            session_id=self.session_id,
            node_id=node_id,
            iteration=iteration,
            level=level,
            message=message,
            data=data or {},
            metadata=metadata or {},
            parent_event_id=parent_event_id,
            event_id=event_id
        )
        
        # Store in memory
        self.entries.append(entry)
        
        # Output to console
        if self.enable_console:
            formatted = self.console_formatter.format(entry)
            print(formatted)
        
        # Persist to disk
        if self.enable_persistence and self.log_file:
            try:
                with open(self.log_file, "a") as f:
                    f.write(json.dumps(entry.to_dict()) + "\n")
            except Exception as e:
                print(f"Warning: Could not write log to disk: {e}")
        
        return event_id
    
    # ========================================================================
    # Session lifecycle
    # ========================================================================
    
    def session_start(
        self,
        user_id: str,
        prompt: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log session start."""
        return self._log(
            event_type=EventType.SESSION_START.value,
            message=f"Session started for user {user_id}",
            level="info",
            data={"user_id": user_id, "prompt": prompt[:100]},
            metadata=metadata or {}
        )
    
    def session_end(
        self,
        status: str,
        result: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log session end."""
        return self._log(
            event_type=EventType.SESSION_END.value,
            message=f"Session ended with status: {status}",
            level="info",
            data={"status": status},
            metadata=metadata or {}
        )
    
    # ========================================================================
    # Control plane events
    # ========================================================================
    
    def control_plane_start(
        self,
        max_iterations: int,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log control plane execution start."""
        return self._log(
            event_type=EventType.CONTROL_PLANE_START.value,
            message=f"Control plane starting execution (max {max_iterations} iterations)",
            level="info",
            data={"max_iterations": max_iterations},
            metadata=metadata or {}
        )
    
    def control_plane_end(
        self,
        total_iterations: int,
        status: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log control plane execution end."""
        return self._log(
            event_type=EventType.CONTROL_PLANE_END.value,
            message=f"Control plane finished after {total_iterations} iterations",
            level="info",
            data={"total_iterations": total_iterations, "status": status},
            metadata=metadata or {}
        )
    
    def control_plane_iteration(
        self,
        iteration: int,
        current_node: str,
        next_node: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log control plane iteration."""
        return self._log(
            event_type=EventType.CONTROL_PLANE_ITERATION.value,
            message=f"Iteration {iteration}: {current_node} → {next_node}",
            node_id=current_node,
            iteration=iteration,
            level="debug",
            data={"current_node": current_node, "next_node": next_node},
            metadata=metadata or {}
        )
    
    def control_plane_fallback(
        self,
        iteration: int,
        reason: str,
        fallback_path: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log fallback trigger."""
        return self._log(
            event_type=EventType.CONTROL_PLANE_FALLBACK.value,
            message=f"Fallback triggered: {reason}",
            iteration=iteration,
            level="warning",
            data={
                "reason": reason,
                "fallback_path": fallback_path or []
            },
            metadata=metadata or {}
        )
    
    # ========================================================================
    # Planner events
    # ========================================================================
    
    def planner_start(
        self,
        iteration: int,
        state_summary: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log planner execution start."""
        return self._log(
            event_type=EventType.PLANNER_START.value,
            message=f"Planner starting iteration {iteration}",
            node_id="generate",
            iteration=iteration,
            level="debug",
            data=state_summary or {},
            metadata=metadata or {}
        )
    
    def planner_decision(
        self,
        iteration: int,
        next_node: str,
        confidence: float,
        reasoning: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log planner decision."""
        return self._log(
            event_type=EventType.PLANNER_DECISION.value,
            message=f"Planner decided: {next_node} (confidence {confidence:.2f})",
            node_id="generate",
            iteration=iteration,
            level="info",
            data={
                "next_node": next_node,
                "confidence": confidence,
                "reasoning": reasoning[:200]
            },
            metadata=metadata or {}
        )
    
    def planner_end(
        self,
        iteration: int,
        success: bool,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log planner execution end."""
        level = "info" if success else "error"
        return self._log(
            event_type=EventType.PLANNER_END.value,
            message=f"Planner finished iteration {iteration}",
            node_id="generate",
            iteration=iteration,
            level=level,
            data={"success": success},
            metadata=metadata or {}
        )
    
    # ========================================================================
    # Executor events
    # ========================================================================
    
    def executor_start(
        self,
        iteration: int,
        node_id: str,
        inputs: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log executor start."""
        return self._log(
            event_type=EventType.EXECUTOR_START.value,
            message=f"Executing node: {node_id}",
            node_id=node_id,
            iteration=iteration,
            level="debug",
            data={"inputs_keys": list(inputs.keys()) if inputs else []},
            metadata=metadata or {}
        )
    
    def executor_success(
        self,
        iteration: int,
        node_id: str,
        output: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log executor success."""
        return self._log(
            event_type=EventType.EXECUTOR_SUCCESS.value,
            message=f"Node {node_id} succeeded",
            node_id=node_id,
            iteration=iteration,
            level="info",
            data={"output_keys": list(output.keys()) if output else []},
            metadata=metadata or {}
        )
    
    def executor_failure(
        self,
        iteration: int,
        node_id: str,
        error: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log executor failure."""
        return self._log(
            event_type=EventType.EXECUTOR_FAILURE.value,
            message=f"Node {node_id} failed: {error[:100]}",
            node_id=node_id,
            iteration=iteration,
            level="error",
            data={"error": error},
            metadata=metadata or {}
        )
    
    def executor_timeout(
        self,
        iteration: int,
        node_id: str,
        timeout_seconds: float,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log executor timeout."""
        return self._log(
            event_type=EventType.EXECUTOR_TIMEOUT.value,
            message=f"Node {node_id} timed out after {timeout_seconds}s",
            node_id=node_id,
            iteration=iteration,
            level="error",
            data={"timeout_seconds": timeout_seconds},
            metadata=metadata or {}
        )
    
    def executor_retry(
        self,
        iteration: int,
        node_id: str,
        attempt: int,
        previous_error: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log executor retry."""
        return self._log(
            event_type=EventType.EXECUTOR_RETRY.value,
            message=f"Retrying {node_id} (attempt {attempt})",
            node_id=node_id,
            iteration=iteration,
            level="warning",
            data={
                "attempt": attempt,
                "previous_error": previous_error[:100]
            },
            metadata=metadata or {}
        )
    
    # ========================================================================
    # Tool events
    # ========================================================================
    
    def tool_call_start(
        self,
        iteration: int,
        tool_name: str,
        parameters: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log tool call start."""
        return self._log(
            event_type=EventType.TOOL_CALL_START.value,
            message=f"Calling tool: {tool_name}",
            node_id="execute_tool",
            iteration=iteration,
            level="debug",
            data={
                "tool_name": tool_name,
                "param_keys": list(parameters.keys()) if parameters else []
            },
            metadata=metadata or {}
        )
    
    def tool_call_success(
        self,
        iteration: int,
        tool_name: str,
        result: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log tool call success."""
        return self._log(
            event_type=EventType.TOOL_CALL_SUCCESS.value,
            message=f"Tool {tool_name} succeeded",
            node_id="execute_tool",
            iteration=iteration,
            level="info",
            data={"tool_name": tool_name},
            metadata=metadata or {}
        )
    
    def tool_call_failure(
        self,
        iteration: int,
        tool_name: str,
        error: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log tool call failure."""
        return self._log(
            event_type=EventType.TOOL_CALL_FAILURE.value,
            message=f"Tool {tool_name} failed: {error[:100]}",
            node_id="execute_tool",
            iteration=iteration,
            level="error",
            data={"tool_name": tool_name, "error": error},
            metadata=metadata or {}
        )
    
    # ========================================================================
    # State events
    # ========================================================================
    
    def state_update(
        self,
        iteration: int,
        updates: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log state update."""
        return self._log(
            event_type=EventType.STATE_UPDATE.value,
            message=f"State updated with {len(updates)} changes",
            iteration=iteration,
            level="debug",
            data={"update_keys": list(updates.keys())},
            metadata=metadata or {}
        )
    
    def state_checkpoint(
        self,
        iteration: int,
        checkpoint_id: str,
        state_keys: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """Log state checkpoint."""
        return self._log(
            event_type=EventType.STATE_CHECKPOINT.value,
            message=f"Checkpoint saved: {checkpoint_id}",
            iteration=iteration,
            level="info",
            data={"checkpoint_id": checkpoint_id, "state_keys": state_keys},
            metadata=metadata or {}
        )
    
    # ========================================================================
    # Query and analysis
    # ========================================================================
    
    def get_entries(
        self,
        event_type: Optional[str] = None,
        node_id: Optional[str] = None,
        level: Optional[str] = None,
        iteration: Optional[int] = None
    ) -> List[LogEntry]:
        """Query logs by filters.
        
        Args:
            event_type: Filter by event type
            node_id: Filter by node ID
            level: Filter by log level
            iteration: Filter by iteration number
            
        Returns:
            Filtered list of log entries
        """
        results = self.entries
        
        if event_type:
            results = [e for e in results if e.event_type == event_type]
        if node_id:
            results = [e for e in results if e.node_id == node_id]
        if level:
            results = [e for e in results if e.level == level]
        if iteration is not None:
            results = [e for e in results if e.iteration == iteration]
        
        return results
    
    def get_execution_sequence(self) -> List[str]:
        """Get sequence of nodes that executed.
        
        Returns:
            List of node IDs in execution order
        """
        executed = set()
        sequence = []
        
        for entry in self.entries:
            if entry.event_type == EventType.EXECUTOR_SUCCESS.value:
                if entry.node_id and entry.node_id not in executed:
                    sequence.append(entry.node_id)
                    executed.add(entry.node_id)
        
        return sequence
    
    def get_iteration_summary(self, iteration: int) -> Dict[str, Any]:
        """Get summary of a single iteration.
        
        Args:
            iteration: Iteration number
            
        Returns:
            Summary with nodes executed, decisions, results
        """
        entries = self.get_entries(iteration=iteration)
        
        summary = {
            "iteration": iteration,
            "planner_decision": None,
            "nodes_executed": [],
            "tools_called": [],
            "errors": [],
            "duration_ms": 0
        }
        
        start_time = None
        end_time = None
        
        for entry in entries:
            if entry.event_type == EventType.PLANNER_DECISION.value:
                summary["planner_decision"] = entry.data.get("next_node")
            elif entry.event_type == EventType.EXECUTOR_SUCCESS.value:
                summary["nodes_executed"].append(entry.node_id)
            elif entry.event_type == EventType.TOOL_CALL_SUCCESS.value:
                summary["tools_called"].append(entry.data.get("tool_name"))
            elif entry.event_type in (
                EventType.EXECUTOR_FAILURE.value,
                EventType.EXECUTOR_TIMEOUT.value
            ):
                summary["errors"].append({
                    "node": entry.node_id,
                    "error": entry.data.get("error")
                })
            
            # Track timing
            if start_time is None:
                start_time = entry.timestamp
            end_time = entry.timestamp
        
        # Calculate duration (rough estimate from timestamps)
        if "duration_ms" in summary and summary["duration_ms"] > 0:
            pass  # Use metadata duration if available
        
        return summary
    
    def get_node_execution_log(self, node_id: str) -> List[Dict[str, Any]]:
        """Get all events related to a specific node.
        
        Args:
            node_id: Node ID to query
            
        Returns:
            List of events for that node
        """
        entries = self.get_entries(node_id=node_id)
        return [e.to_dict() for e in entries]
    
    def get_errors(self) -> List[Dict[str, Any]]:
        """Get all errors and failures from log.
        
        Returns:
            List of error entries
        """
        error_types = {
            EventType.EXECUTOR_FAILURE.value,
            EventType.EXECUTOR_TIMEOUT.value,
            EventType.TOOL_CALL_FAILURE.value
        }
        
        entries = [e for e in self.entries if e.event_type in error_types]
        return [e.to_dict() for e in entries]
    
    def to_dict(self) -> Dict[str, Any]:
        """Export all logs as dictionary.
        
        Returns:
            Dictionary with all entries
        """
        return {
            "session_id": self.session_id,
            "entries": [e.to_dict() for e in self.entries],
            "entry_count": len(self.entries),
            "execution_sequence": self.get_execution_sequence()
        }
    
    def to_json(self, pretty: bool = False) -> str:
        """Export all logs as JSON.
        
        Args:
            pretty: Whether to pretty-print
            
        Returns:
            JSON string
        """
        return json.dumps(self.to_dict(), indent=2 if pretty else None)
    
    def save_report(self, filepath: str) -> bool:
        """Save full log report to file.
        
        Args:
            filepath: Where to save the report
            
        Returns:
            True if successful
        """
        try:
            with open(filepath, "w") as f:
                f.write(self.to_json(pretty=True))
            print(f"✓ Log report saved to {filepath}")
            return True
        except Exception as e:
            print(f"Error saving log report: {e}")
            return False
    
    @staticmethod
    def load_session_logs(filepath: str) -> Dict[str, Any]:
        """Load session logs from file.
        
        Args:
            filepath: Path to log file
            
        Returns:
            Dictionary with session data
        """
        try:
            with open(filepath, "r") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading logs: {e}")
            return {}

    def framework_config_loaded(self, filepath: str) -> None:
        """Log framework configuration loaded from file.
        
        Args:
            filepath: Path to loaded config file
        """
        self._log(
            event_type=EventType.CONFIG_UPDATE,
            node_id="CONFIG",
            message="Configuration loaded from file",
            data={"filepath": filepath},
            level="INFO"
        )

    def framework_config_saved(self, filepath: str) -> None:
        """Log framework configuration saved to file.
        
        Args:
            filepath: Path where config was saved
        """
        self._log(
            event_type=EventType.CONFIG_UPDATE,
            node_id="CONFIG",
            message="Configuration saved to file",
            data={"filepath": filepath},
            level="INFO"
        )

    def framework_config_updated(self, section: str, changes: Dict[str, Any]) -> None:
        """Log framework configuration updated.
        
        Args:
            section: Config section that was updated (executor, control_plane, logger, etc.)
            changes: Dictionary of changes made
        """
        self._log(
            event_type=EventType.CONFIG_UPDATE,
            node_id="CONFIG",
            message=f"Configuration updated: {section}",
            data={"section": section, "changes": changes},
            level="INFO"
        )

    def framework_config_validated(self, is_valid: bool) -> None:
        """Log framework configuration validation result.
        
        Args:
            is_valid: Whether configuration passed validation
        """
        self._log(
            event_type=EventType.CONFIG_UPDATE,
            node_id="CONFIG",
            message="Configuration validation " + ("passed" if is_valid else "failed"),
            data={"is_valid": is_valid},
            level="WARNING" if not is_valid else "INFO"
        )

    def framework_exception_logged(
        self,
        exception_type: str,
        message: str,
        context: Optional[Any] = None
    ) -> None:
        """Log framework exception.
        
        Args:
            exception_type: Exception class name
            message: Exception message
            context: ExceptionContext with execution state
        """
        self._log(
            event_type=EventType.EXECUTOR_FAILURE,
            node_id=context.node_id if context else "FRAMEWORK",
            message=f"Exception: {exception_type}",
            data={
                "exception_type": exception_type,
                "exception_message": message,
                "context": context.to_dict() if hasattr(context, 'to_dict') else None
            },
            level="ERROR"
        )

    def framework_exception_retry(
        self,
        exception_type: str,
        message: str,
        context: Optional[Any] = None
    ) -> None:
        """Log that exception triggered retry.
        
        Args:
            exception_type: Exception class name
            message: Exception message
            context: ExceptionContext with execution state
        """
        self._log(
            event_type=EventType.EXECUTOR_RETRY,
            node_id=context.node_id if context else "FRAMEWORK",
            message=f"Retrying after {exception_type}",
            data={
                "exception_type": exception_type,
                "recovery_action": "RETRY",
                "context": context.to_dict() if hasattr(context, 'to_dict') else None
            },
            level="WARNING"
        )

    def framework_exception_fallback(
        self,
        exception_type: str,
        message: str,
        context: Optional[Any] = None
    ) -> None:
        """Log that exception triggered fallback.
        
        Args:
            exception_type: Exception class name
            message: Exception message
            context: ExceptionContext with execution state
        """
        self._log(
            event_type=EventType.CONTROL_PLANE_FALLBACK,
            node_id=context.node_id if context else "FRAMEWORK",
            message=f"Fallback triggered: {exception_type}",
            data={
                "exception_type": exception_type,
                "recovery_action": "FALLBACK",
                "fallback_path": context.metadata.get("fallback_path") if context else None,
                "context": context.to_dict() if hasattr(context, 'to_dict') else None
            },
            level="WARNING"
        )

    def framework_exception_terminating(
        self,
        exception_type: str,
        message: str,
        context: Optional[Any] = None
    ) -> None:
        """Log that exception triggered termination.
        
        Args:
            exception_type: Exception class name
            message: Exception message
            context: ExceptionContext with execution state
        """
        self._log(
            event_type=EventType.EXECUTOR_FAILURE,
            node_id=context.node_id if context else "FRAMEWORK",
            message=f"Execution terminating: {exception_type}",
            data={
                "exception_type": exception_type,
                "recovery_action": "TERMINATE",
                "context": context.to_dict() if hasattr(context, 'to_dict') else None
            },
            level="ERROR"
        )
