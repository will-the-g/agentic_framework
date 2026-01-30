"""
Framework-specific exceptions for deterministic execution control.

These exceptions provide client-facing reliability guarantees by clearly defining
failure modes that the control plane can catch, handle, and log. Each exception
includes context data for debugging and recovery decisions.

Exception Hierarchy:
    FrameworkException (base)
        ├── NodeExecutionException (node-level failures)
        │   ├── NodeFailure (node failed all retries)
        │   ├── MaxRetriesExceeded (retry limit reached)
        │   └── ToolExecutionError (tool invocation failed)
        ├── ControlPlaneException (control plane violations)
        │   ├── MaxIterationsExceeded (iteration limit reached)
        │   ├── ExecutionTerminated (terminated by policy)
        │   └── InvalidExecutionSequence (invalid node transition)
        └── FallbackException (fallback recovery)
            └── FallbackTriggered (fallback path activated)
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class ExceptionContext:
    """Context data for exception handling and recovery.
    
    Attributes:
        node_id: ID of the node that failed
        iteration: Current iteration number
        attempt: Current attempt number
        error_message: Original error message
        timestamp: When exception occurred
        metadata: Additional context (error code, logs, etc.)
    """
    node_id: str
    iteration: int
    attempt: int
    error_message: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert context to dictionary for logging.
        
        Returns:
            Dictionary representation of context
        """
        return {
            "node_id": self.node_id,
            "iteration": self.iteration,
            "attempt": self.attempt,
            "error_message": self.error_message,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata
        }


class FrameworkException(Exception):
    """Base exception for all framework-specific errors.
    
    All framework exceptions inherit from this to allow unified catching.
    Includes context data for deterministic error handling.
    """

    def __init__(
        self,
        message: str,
        context: Optional[ExceptionContext] = None,
        recovery_suggestion: Optional[str] = None
    ):
        """Initialize framework exception.
        
        Args:
            message: Human-readable error message
            context: ExceptionContext with execution state
            recovery_suggestion: Hint for recovery (retry, fallback, etc.)
        """
        super().__init__(message)
        self.message = message
        self.context = context
        self.recovery_suggestion = recovery_suggestion

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for logging.
        
        Returns:
            Dictionary representation with all details
        """
        return {
            "exception_type": self.__class__.__name__,
            "message": self.message,
            "context": self.context.to_dict() if self.context else None,
            "recovery_suggestion": self.recovery_suggestion,
            "timestamp": datetime.now().isoformat()
        }


# ============================================================================
# NODE EXECUTION EXCEPTIONS
# ============================================================================

class NodeExecutionException(FrameworkException):
    """Base exception for node-level execution failures.
    
    Used when a node fails to execute successfully. Subclasses distinguish
    between different failure modes (retry exhaustion, tool errors, etc.).
    """
    pass


class NodeFailure(NodeExecutionException):
    """Raised when a node fails all retry attempts.
    
    This is the final failure state for a node execution - all retries have
    been exhausted and the node cannot proceed. The control plane will use
    this to decide whether to trigger fallback, terminate, or try replanning.
    
    Attributes:
        message: Human-readable failure description
        context: Execution context (node_id, iteration, attempt count)
        recovery_suggestion: Hint for recovery (fallback, skip, terminate)
    """

    def __init__(
        self,
        node_id: str,
        iteration: int,
        max_retries: int,
        error_message: str,
        recovery_suggestion: Optional[str] = None
    ):
        """Initialize NodeFailure exception.
        
        Args:
            node_id: ID of the failed node
            iteration: Current iteration number
            max_retries: Number of retries attempted
            error_message: Description of the failure
            recovery_suggestion: Optional hint for recovery
        """
        context = ExceptionContext(
            node_id=node_id,
            iteration=iteration,
            attempt=max_retries,
            error_message=error_message,
            metadata={"max_retries": max_retries}
        )

        message = (
            f"Node '{node_id}' failed after {max_retries} retries "
            f"at iteration {iteration}: {error_message}"
        )

        if recovery_suggestion is None:
            recovery_suggestion = "Consider triggering fallback path or terminal node"

        super().__init__(message, context, recovery_suggestion)
        self.node_id = node_id
        self.iteration = iteration
        self.max_retries = max_retries


class MaxRetriesExceeded(NodeExecutionException):
    """Raised when retry count is exhausted before success.
    
    Similar to NodeFailure but occurs earlier in the retry loop. Used when
    the control plane detects that retry count has been reached before the
    node succeeded. This allows the control plane to decide on fallback vs
    termination before final failure is logged.
    
    Attributes:
        message: Descriptive message about retry exhaustion
        context: Execution context with retry count
        recovery_suggestion: Try fallback, skip, or terminate
    """

    def __init__(
        self,
        node_id: str,
        iteration: int,
        current_retry: int,
        max_retries: int,
        last_error: str
    ):
        """Initialize MaxRetriesExceeded exception.
        
        Args:
            node_id: ID of the node hitting retry limit
            iteration: Current iteration number
            current_retry: Which retry attempt failed
            max_retries: Maximum retries allowed
            last_error: Last error message from execution
        """
        context = ExceptionContext(
            node_id=node_id,
            iteration=iteration,
            attempt=current_retry,
            error_message=last_error,
            metadata={
                "max_retries": max_retries,
                "current_retry": current_retry
            }
        )

        message = (
            f"Node '{node_id}' exceeded max retries ({max_retries}) "
            f"at iteration {iteration}: {last_error}"
        )
        recovery_suggestion = "Fallback path available" if node_id else "No fallback"

        super().__init__(message, context, recovery_suggestion)
        self.node_id = node_id
        self.iteration = iteration
        self.max_retries = max_retries
        self.current_retry = current_retry


class ToolExecutionError(NodeExecutionException):
    """Raised when a tool invocation fails.
    
    Occurs when a deterministic tool (within a node) fails during execution.
    This is distinct from node failure - it's the immediate cause that may
    trigger retries or fallback. The control plane uses this to decide whether
    to retry the node or give up.
    
    Attributes:
        tool_name: Name of the failed tool
        tool_args: Arguments passed to the tool
        error_message: Error from tool execution
    """

    def __init__(
        self,
        tool_name: str,
        node_id: str,
        iteration: int,
        tool_args: Dict[str, Any],
        error_message: str,
        is_retryable: bool = True
    ):
        """Initialize ToolExecutionError exception.
        
        Args:
            tool_name: Name of the tool that failed
            node_id: ID of node executing the tool
            iteration: Current iteration number
            tool_args: Arguments passed to tool
            error_message: Error message from tool
            is_retryable: Whether tool failure can be retried
        """
        context = ExceptionContext(
            node_id=node_id,
            iteration=iteration,
            attempt=1,
            error_message=error_message,
            metadata={
                "tool_name": tool_name,
                "tool_args": tool_args,
                "is_retryable": is_retryable
            }
        )

        message = (
            f"Tool '{tool_name}' failed in node '{node_id}' "
            f"at iteration {iteration}: {error_message}"
        )
        recovery_suggestion = "Retry node" if is_retryable else "Skip node"

        super().__init__(message, context, recovery_suggestion)
        self.tool_name = tool_name
        self.node_id = node_id
        self.is_retryable = is_retryable


# ============================================================================
# CONTROL PLANE EXCEPTIONS
# ============================================================================

class ControlPlaneException(FrameworkException):
    """Base exception for control plane policy violations.
    
    Raised when control plane constraints are violated (iteration limits,
    invalid transitions, etc.). These exceptions enforce deterministic
    execution contracts and enable safe termination.
    """
    pass


class MaxIterationsExceeded(ControlPlaneException):
    """Raised when iteration count reaches maximum.
    
    This is the hard stop enforced by the control plane. When max iterations
    is reached, execution must terminate immediately. This exception is
    raised by the control plane to enforce this policy.
    
    Attributes:
        current_iteration: Iteration count when limit was hit
        max_iterations: Maximum allowed iterations
        last_node: Node that was executing when limit hit
    """

    def __init__(
        self,
        current_iteration: int,
        max_iterations: int,
        last_node: Optional[str] = None
    ):
        """Initialize MaxIterationsExceeded exception.
        
        Args:
            current_iteration: Current iteration count
            max_iterations: Maximum allowed
            last_node: Node executing when limit was hit
        """
        context = ExceptionContext(
            node_id=last_node or "CONTROL_PLANE",
            iteration=current_iteration,
            attempt=0,
            error_message=f"Iteration limit {max_iterations} reached"
        )

        message = (
            f"Execution exceeded maximum iterations ({max_iterations}) "
            f"at iteration {current_iteration}"
        )
        if last_node:
            message += f" while executing node '{last_node}'"

        recovery_suggestion = "Terminating execution (hard stop)"

        super().__init__(message, context, recovery_suggestion)
        self.current_iteration = current_iteration
        self.max_iterations = max_iterations
        self.last_node = last_node


class ExecutionTerminated(ControlPlaneException):
    """Raised when execution is terminated by policy.
    
    Execution can be terminated for various policy reasons: terminal node
    reached, unrecoverable failure, resource exhaustion, etc. This exception
    signals intentional termination by the control plane.
    
    Attributes:
        reason: Why execution was terminated
        iteration: Iteration when terminated
        node_id: Node that triggered termination
    """

    def __init__(
        self,
        reason: str,
        iteration: int,
        node_id: Optional[str] = None
    ):
        """Initialize ExecutionTerminated exception.
        
        Args:
            reason: Why execution is terminating
            iteration: Current iteration
            node_id: Node that triggered termination
        """
        context = ExceptionContext(
            node_id=node_id or "CONTROL_PLANE",
            iteration=iteration,
            attempt=0,
            error_message=reason
        )

        message = f"Execution terminated at iteration {iteration}: {reason}"

        recovery_suggestion = "Execution ended (intentional)"

        super().__init__(message, context, recovery_suggestion)
        self.reason = reason
        self.iteration = iteration
        self.node_id = node_id


class InvalidExecutionSequence(ControlPlaneException):
    """Raised when an invalid node transition is attempted.
    
    The control plane enforces a valid execution contract. If a node tries
    to transition to an invalid next node (due to planner error, etc.),
    this exception is raised. This prevents execution from entering invalid
    states.
    
    Attributes:
        current_node: Node attempting transition
        next_node: Invalid node being requested
        valid_transitions: List of valid next nodes
    """

    def __init__(
        self,
        current_node: str,
        next_node: str,
        valid_transitions: List[str],
        iteration: int
    ):
        """Initialize InvalidExecutionSequence exception.
        
        Args:
            current_node: Node attempting transition
            next_node: Invalid target node
            valid_transitions: Allowed next nodes
            iteration: Current iteration
        """
        context = ExceptionContext(
            node_id=current_node,
            iteration=iteration,
            attempt=0,
            error_message=f"Invalid transition to '{next_node}'",
            metadata={
                "current_node": current_node,
                "attempted_next": next_node,
                "valid_transitions": valid_transitions
            }
        )

        message = (
            f"Invalid node transition at iteration {iteration}: "
            f"'{current_node}' → '{next_node}'. "
            f"Valid transitions: {valid_transitions}"
        )

        recovery_suggestion = f"Retry from {current_node} with valid transition"

        super().__init__(message, context, recovery_suggestion)
        self.current_node = current_node
        self.next_node = next_node
        self.valid_transitions = valid_transitions


# ============================================================================
# FALLBACK EXCEPTIONS
# ============================================================================

class FallbackException(FrameworkException):
    """Base exception for fallback-related errors.
    
    Used when fallback recovery mechanisms are triggered. These exceptions
    provide context about why fallback was needed and what path was used.
    """
    pass


class FallbackTriggered(FallbackException):
    """Raised when a fallback path is activated.
    
    When a node fails and a fallback path is available, this exception is
    raised to signal the transition. It's not an error state - it's the
    intended recovery mechanism. The control plane catches this and switches
    to the fallback execution path.
    
    This exception is part of the client-facing reliability guarantee:
    execution can recover automatically from single-node failures using
    previously successful paths.
    
    Attributes:
        failed_node: Node that triggered fallback
        fallback_path: New execution path to follow
        context: Execution context at failure point
    """

    def __init__(
        self,
        failed_node: str,
        fallback_path: List[str],
        iteration: int,
        failure_reason: str
    ):
        """Initialize FallbackTriggered exception.
        
        Args:
            failed_node: Node that failed, triggering fallback
            fallback_path: New execution path to use
            iteration: Iteration when fallback triggered
            failure_reason: Why fallback was needed
        """
        context = ExceptionContext(
            node_id=failed_node,
            iteration=iteration,
            attempt=0,
            error_message=failure_reason,
            metadata={
                "fallback_path": fallback_path,
                "fallback_path_length": len(fallback_path)
            }
        )

        message = (
            f"Fallback triggered at iteration {iteration} due to "
            f"node '{failed_node}' failure: {failure_reason}. "
            f"Switching to fallback path: {' → '.join(fallback_path)}"
        )

        recovery_suggestion = f"Executing fallback path: {' → '.join(fallback_path)}"

        super().__init__(message, context, recovery_suggestion)
        self.failed_node = failed_node
        self.fallback_path = fallback_path
        self.iteration = iteration
        self.is_recovery = True  # Mark this as recovery, not failure


# ============================================================================
# EXCEPTION UTILITIES
# ============================================================================

class ExceptionHandler:
    """Utility for handling framework exceptions with control plane policy.
    
    Provides methods to catch, categorize, and respond to framework exceptions
    according to control plane policy (retry, fallback, terminate, log).
    """

    @staticmethod
    def is_retryable(exception: Exception) -> bool:
        """Check if exception should trigger retry.
        
        Args:
            exception: Exception to check
            
        Returns:
            True if exception indicates retryable failure
        """
        if isinstance(exception, (ToolExecutionError, MaxRetriesExceeded)):
            if isinstance(exception, ToolExecutionError):
                return exception.is_retryable
            return True
        return False

    @staticmethod
    def should_fallback(exception: Exception) -> bool:
        """Check if exception should trigger fallback.
        
        Args:
            exception: Exception to check
            
        Returns:
            True if exception indicates need for fallback
        """
        return isinstance(exception, (NodeFailure, MaxRetriesExceeded))

    @staticmethod
    def should_terminate(exception: Exception) -> bool:
        """Check if exception should trigger termination.
        
        Args:
            exception: Exception to check
            
        Returns:
            True if exception indicates execution should terminate
        """
        return isinstance(exception, (MaxIterationsExceeded, ExecutionTerminated, InvalidExecutionSequence))

    @staticmethod
    def extract_context(exception: FrameworkException) -> Optional[ExceptionContext]:
        """Extract execution context from exception.
        
        Args:
            exception: Framework exception
            
        Returns:
            ExceptionContext if available
        """
        if isinstance(exception, FrameworkException):
            return exception.context
        return None

    @staticmethod
    def get_recovery_suggestion(exception: FrameworkException) -> str:
        """Get recovery suggestion from exception.
        
        Args:
            exception: Framework exception
            
        Returns:
            Recovery suggestion text
        """
        if isinstance(exception, FrameworkException):
            return exception.recovery_suggestion or "Unknown recovery"
        return "Unexpected error - check logs"
