"""Core generic agent implementation.

BaseAgent provides a domain-agnostic framework for building agentic systems
with LangGraph, supporting multi-language execution, tool management, and
dynamic resource handling.

This implementation uses deterministic node abstraction with PlannerNode and
ExecutorNode types to ensure safe, auditable execution without code generation
or graph modification.
"""

import os
import re
import json
import inspect
import traceback
import hashlib
from datetime import datetime
from time import time
from typing import Dict, List, Any, Optional, Literal, Callable
from abc import ABC, abstractmethod

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from agent_framework.state import AgentState
from agent_framework.tools import ToolRegistry, ToolRetriever
from agent_framework.tools import (
    run_with_timeout,
    run_python_repl,
    run_r_code,
    run_bash_script
)
from agent_framework.old_state.user_state import UserState
from agent_framework.state.state_manager import StateManager
from agent_framework.tools import DeterministicToolRegistry
from agent_framework.history import HistoricalExecutionGraph
from agent_framework.logging import AgentLogger, CompactFormatter
from agent_framework.config import ConfigManager, get_config
from agent_framework.exceptions import (
    FrameworkException,
    NodeFailure,
    MaxRetriesExceeded,
    FallbackTriggered,
    MaxIterationsExceeded,
    ExceptionHandler
)
from agent_framework.nodes import (
    PlannerNode,
    ExecutorNode,
    NodeType,
    NodeExecutor,
    ControlPlane,
    ExecutionGraph
)


class GeneratePlannerNode(PlannerNode):
    """LLM-based planner that decides next executor node (execute, end, or retry)."""
    
    def __init__(self, llm: Any = None, system_prompt: str = "", tools_folder: str = None, schema_folder: str = None):
        """Initialize the generate planner node.
        
        Args:
            llm: Language model to use for planning
            system_prompt: System prompt for the LLM
        """
        self.llm = llm
        self.system_prompt = system_prompt
        
        # ...existing code...
        # Auto-register tools if folders provided
        if tools_folder and schema_folder:
            self._auto_register_tools(tools_folder, schema_folder)
    
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute LLM-based planning logic.
        
        Returns:
            Result with next_node routing decision
        """
        start_time = time()
        try:
            messages = kwargs.get("messages", [])
            
            # Prepare messages for LLM
            llm_messages = [SystemMessage(content=self.system_prompt)] + messages
            response = self.llm.invoke(llm_messages)
            msg = str(response.content)
            
            # Auto-close tags if needed
            if "<execute>" in msg and "</execute>" not in msg:
                msg += "</execute>"
            if "<solution>" in msg and "</solution>" not in msg:
                msg += "</solution>"
            if "<tool_call>" in msg and "</tool_call>" not in msg:
                msg += "</tool_call>"
            
            # Parse tags to determine routing
            execute_match = re.search(r"<execute>(.*?)</execute>", msg, re.DOTALL)
            answer_match = re.search(r"<solution>(.*?)</solution>", msg, re.DOTALL)
            tool_call_match = re.search(r"<tool_call>(.*?)</tool_call>", msg, re.DOTALL)
            
            # Determine next node
            if answer_match:
                next_node = "end"
                confidence = 0.95
                reasoning = "LLM provided final solution"
            elif execute_match:
                next_node = "execute"
                confidence = 0.95
                reasoning = "LLM requested code execution"
            elif tool_call_match:
                next_node = "execute_tool"
                confidence = 0.95
                reasoning = "LLM requested deterministic tool call"
            else:
                next_node = "end"
                confidence = 0.5
                reasoning = "No valid tags found, terminating"
            
            duration_ms = (time() - start_time) * 1000
            
            return {
                "success": True,
                "output": {
                    "next_node": next_node,
                    "confidence": confidence,
                    "reasoning": reasoning,
                    "raw_message": msg,
                    "reasoning_metadata": {
                        "llm_response_length": len(msg),
                        "tags_found": {
                            "execute": bool(execute_match),
                            "solution": bool(answer_match),
                            "tool_call": bool(tool_call_match)
                        }
                    }
                },
                "metadata": {
                    "duration_ms": duration_ms,
                    "memory_used_mb": 0,
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
            }
        
        except Exception as e:
            duration_ms = (time() - start_time) * 1000
            return {
                "success": False,
                "output": None,
                "metadata": {
                    "error": f"Planning failed: {str(e)}",
                    "duration_ms": duration_ms,
                    "memory_used_mb": 0,
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
            }


# Code execution node removed - system only supports predefined tools
# class ExecuteCodeExecutorNode(ExecutorNode):
#     """Executor node for running Python, R, and Bash code safely."""
#     ... (removed for security - no arbitrary code execution allowed)


class ExecuteToolExecutorNode(ExecutorNode):
    """Executor node for calling deterministic tools."""
    
    def __init__(self, deterministic_tools: Any = None):
        """Initialize the tool execution node.
        
        Args:
            deterministic_tools: Registry of deterministic tools
        """
        self.deterministic_tools = deterministic_tools
        
        super().__init__(
            node_id="execute_tool",
            inputs={"tool_name": str, "parameters": dict},
            outputs={"success": bool, "result": Any, "explanation": str},
            tool_name="deterministic_tool_executor",
            retries=2,
            timeout=30.0,
            memory_limit_mb=100,
            side_effects={"state_update": "may update agent state"},
            idempotent=True
        )
    
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute a deterministic tool.
        
        Args:
            tool_name: Name of the deterministic tool
            parameters: Parameters for the tool
            
        Returns:
            Result with tool execution output
        """
        start_time = time()
        try:
            tool_name = kwargs.get("tool_name", "")
            parameters = kwargs.get("parameters", {})
            
            if not self.deterministic_tools:
                raise ValueError("Deterministic tools registry not initialized")
            
            # Execute the tool
            tool_result = self.deterministic_tools.execute(tool_name, **parameters)
            
            duration_ms = (time() - start_time) * 1000
            
            return {
                "success": tool_result.get("success", False),
                "output": {
                    "success": tool_result.get("success", False),
                    "result": tool_result.get("result"),
                    "explanation": tool_result.get("explanation", "")
                },
                "metadata": {
                    "duration_ms": duration_ms,
                    "memory_used_mb": 0,
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat(),
                    "tool_name": tool_name
                }
            }
        
        except Exception as e:
            duration_ms = (time() - start_time) * 1000
            return {
                "success": False,
                "output": None,
                "metadata": {
                    "error": f"Tool execution failed: {str(e)}",
                    "duration_ms": duration_ms,
                    "memory_used_mb": 0,
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
            }



class BaseAgent(ABC):
    def _auto_register_tools(self, tools_folder: str, schema_folder: str):
        """Auto-register all tools with matching schemas and functions."""
        import importlib.util
        import os
        import json
        registry = self.tool_registry if hasattr(self, 'tool_registry') else None
        if not registry:
            return
        for fname in os.listdir(schema_folder):
            if not fname.endswith('.json'):
                continue
            schema_path = os.path.join(schema_folder, fname)
            with open(schema_path, 'r') as f:
                schemas = json.load(f)
                # Support both single schema and list of schemas per file
                if isinstance(schemas, dict):
                    schemas = [schemas]
            py_file = os.path.join(tools_folder, fname.replace('.json', '.py'))
            if not os.path.exists(py_file):
                continue
            spec = importlib.util.spec_from_file_location(fname.replace('.json',''), py_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for schema in schemas:
                func_name = schema['name']
                if not hasattr(module, func_name):
                    continue
                func = getattr(module, func_name)
                # Create dynamic ExecutorNode
                class DynamicToolNode(ExecutorNode):
                    def __init__(self):
                        super().__init__(
                            node_id=func_name,
                            inputs=schema['inputs'],
                            outputs=schema['outputs'],
                            tool_name=func_name,
                            retries=schema.get('retries', 1),
                            timeout=schema.get('timeout', 10.0),
                            memory_limit_mb=schema.get('memory_limit_mb', 50),
                            side_effects=schema.get('side_effects', {}),
                            idempotent=schema.get('idempotent', False)
                        )
                    def execute(self, **kwargs):
                        valid, err = self.validate_inputs(**kwargs)
                        if not valid:
                            return {"success": False, "output": {}, "metadata": {"error": err}}
                        result = func(**kwargs)
                        valid_out, err_out = self.validate_output(result)
                        if not valid_out:
                            return {"success": False, "output": {}, "metadata": {"error": err_out}}
                        return {"success": True, "output": result, "metadata": {}}
                # Register tool schema and node instance
                registry.register_tool({
                    "name": func_name,
                    "description": schema.get('description', ''),
                    "inputs": schema['inputs'],
                    "outputs": schema['outputs'],
                    "module": py_file
                })
                registry.tool_name_to_id[func_name] = DynamicToolNode()
    """Base class for domain-agnostic agentic systems.
    
    This class provides:
    - LangGraph workflow with generate/execute/routing nodes
    - Multi-language code execution (Python, R, Bash)
    - Dynamic tool/data/software management
    - Tool retrieval (vector or LLM-based)
    - System prompt generation
    - Self-critic capability
    
    Subclass this to create domain-specific agents by:
    1. Implementing _get_domain_prompt() for domain-specific instructions
    2. Providing initial tools via module2api parameter
    3. Setting up data_dict and software_dict for your domain
    """
    
    def __init__(
        self,
        path: str = "./data",
        llm: Any = None,
        module2api: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        data_dict: Optional[Dict[str, str]] = None,
        software_dict: Optional[Dict[str, str]] = None,
        use_tool_retriever: bool = True,
        use_vector_search: bool = True,
        timeout_seconds: int = 600,
        state_dir: str = "./user_states",
        enable_state_persistence: bool = True,
    ):
        """Initialize the base agent.
        
        Args:
            path: Working directory path
            llm: Language model instance
            module2api: Dictionary mapping module names to tool schemas
            data_dict: Dictionary of data files with descriptions
            software_dict: Dictionary of software/libraries with descriptions
            use_tool_retriever: Whether to use tool retrieval
            use_vector_search: Whether to use vector-based search
            timeout_seconds: Timeout for code execution
            state_dir: Directory for persistent user state
            enable_state_persistence: Whether to enable state persistence
        """
        self.path = path
        self.llm = llm
        self.use_tool_retriever = use_tool_retriever
        self.timeout_seconds = timeout_seconds
        
        # Initialize data and software dictionaries
        self.data_dict = data_dict or {}
        self.software_dict = software_dict or {}
        
        # Initialize state management
        self.enable_state_persistence = enable_state_persistence
        if self.enable_state_persistence:
            self.state_manager = StateManager(state_dir)
        else:
            self.state_manager = None
        
        # Initialize deterministic tools
        self.deterministic_tools = DeterministicToolRegistry()
        
        # Current user context (loaded per request)
        self.current_user_id: Optional[str] = None
        self.current_user_state: Optional[UserState] = None
        
        # Initialize logger (will be created per session)
        self.logger: Optional[AgentLogger] = None
        self.state_dir = state_dir
        
        # Initialize ConfigManager for global parameters
        self.config_manager = ConfigManager()

        # Initialize historical execution graph for client reliability
        self.execution_graph = HistoricalExecutionGraph(
            storage_dir=os.path.join(state_dir, "execution_paths"),
            advisor_type="simple"  # Use GNN advisor when available
        )
        
        # Initialize deterministic nodes (will be configured in configure())
        self.generate_node: Optional[GeneratePlannerNode] = None
        # Code execution removed - only predefined tools allowed
        # self.execute_node: Optional[ExecuteCodeExecutorNode] = None
        self.execute_tool_node: Optional[ExecuteToolExecutorNode] = None
        self.node_executor = NodeExecutor(default_timeout=timeout_seconds)
        
        # Initialize Control Plane for supervision
        self.control_plane = ControlPlane(
            config=self.config_manager.config.control_plane,
            execution_graph=self.execution_graph,
            log_file=f"{state_dir}/control_plane.log" if enable_state_persistence else None,
            enable_replay_log=enable_state_persistence
        )
        
        # Initialize custom resource storage
        self._custom_functions: Dict[str, Callable] = {}
        self._custom_tools: Dict[str, Dict[str, Any]] = {}
        self._custom_data: Dict[str, Dict[str, str]] = {}
        self._custom_software: Dict[str, Dict[str, str]] = {}
        
        # Create directory if needed
        if not os.path.exists(path):
            os.makedirs(path)
        
        # Initialize tool registry and retriever
        self.module2api = module2api or {}
        if self.use_tool_retriever:
            self.tool_registry = ToolRegistry(self.module2api)
            self.retriever = ToolRetriever(use_vector_search=use_vector_search)
        
        # Configure the agent
        self.configure()
    
    @abstractmethod
    def _get_domain_prompt(self) -> str:
        """Get domain-specific system prompt instructions.
        
        Returns:
            Domain-specific prompt text
        """
        pass
    
    def add_tool(self, api: Callable) -> Dict[str, Any]:
        """Add a new tool to the agent.
        
        Args:
            api: A callable function to add as a tool
            
        Returns:
            Tool schema dictionary
        """
        try:
            function_name = api.__name__ if hasattr(api, "__name__") else str(api)
            module_name = api.__module__ if hasattr(api, "__module__") else "custom_tools"
            
            # Create basic schema (you may want to enhance this with LLM-based generation)
            schema = {
                "name": function_name,
                "description": api.__doc__ or f"Custom tool: {function_name}",
                "module": module_name,
                "required_parameters": []
            }
            
            # Store the function
            self._custom_functions[function_name] = api
            self._custom_tools[function_name] = {
                "name": function_name,
                "description": schema["description"],
                "module": module_name,
            }
            
            # Add to tool registry
            if hasattr(self, "tool_registry"):
                self.tool_registry.register_tool(schema)
            
            # Add to module2api
            if module_name not in self.module2api:
                self.module2api[module_name] = []
            self.module2api[module_name].append(schema)
            
            print(f"Tool '{function_name}' added successfully")
            self.configure()
            return schema
            
        except Exception as e:
            print(f"Error adding tool: {e}")
            traceback.print_exc()
            raise
    
    def add_data(self, data: Dict[str, str]) -> bool:
        """Add data items to the agent's data lake.
        
        Args:
            data: Dictionary with filename as key and description as value
            
        Returns:
            True if successful
        """
        try:
            for filename, description in data.items():
                self._custom_data[filename] = {
                    "path": filename,
                    "description": description,
                }
                self.data_dict[filename] = description
                print(f"Added data '{filename}'")
            
            self.configure()
            return True
        except Exception as e:
            print(f"Error adding data: {e}")
            return False
    
    def add_software(self, software: Dict[str, str]) -> bool:
        """Add software/libraries to the agent's environment.
        
        Args:
            software: Dictionary with software name as key and description as value
            
        Returns:
            True if successful
        """
        try:
            for name, description in software.items():
                self._custom_software[name] = {
                    "name": name,
                    "description": description,
                }
                self.software_dict[name] = description
                print(f"Added software '{name}'")
            
            self.configure()
            return True
        except Exception as e:
            print(f"Error adding software: {e}")
            return False
    
    # ========================================================================
    # Logger integration methods
    # ========================================================================
    
    def init_logger(self, session_id: str) -> AgentLogger:
        """Initialize logger for a new session.
        
        Args:
            session_id: Unique session identifier
            
        Returns:
            AgentLogger instance
        """
        log_dir = None
        if self.enable_state_persistence:
            log_dir = os.path.join(self.state_dir, "logs")
            os.makedirs(log_dir, exist_ok=True)
        
        self.logger = AgentLogger(
            session_id=session_id,
            storage_dir=log_dir,
            enable_console=True,
            console_formatter=CompactFormatter(),
            enable_persistence=self.enable_state_persistence
        )
        
        return self.logger
    
    def get_logger(self) -> Optional[AgentLogger]:
        """Get current session logger.
        
        Returns:
            AgentLogger if initialized, None otherwise
        """
        return self.logger
    
    def log_session_start(
        self,
        user_id: str,
        prompt: str
    ) -> None:
        """Log the start of a session.
        
        Args:
            user_id: User identifier
            prompt: User's input prompt
        """
        if self.logger:
            self.logger.session_start(
                user_id=user_id,
                prompt=prompt,
                metadata={"timestamp": datetime.utcnow().isoformat()}
            )
    
    def log_session_end(
        self,
        status: str,
        result: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log the end of a session.
        
        Args:
            status: Final status ("success", "error", "timeout", etc)
            result: Optional result data
        """
        if self.logger:
            self.logger.session_end(
                status=status,
                result=result,
                metadata={"timestamp": datetime.utcnow().isoformat()}
            )
    
    def log_control_plane_start(self, max_iterations: int) -> None:
        """Log control plane execution start.
        
        Args:
            max_iterations: Maximum iterations for control plane
        """
        if self.logger:
            self.logger.control_plane_start(
                max_iterations=max_iterations,
                metadata={"timestamp": datetime.utcnow().isoformat()}
            )
    
    def log_control_plane_end(
        self,
        total_iterations: int,
        status: str
    ) -> None:
        """Log control plane execution end.
        
        Args:
            total_iterations: Number of iterations completed
            status: Final status
        """
        if self.logger:
            self.logger.control_plane_end(
                total_iterations=total_iterations,
                status=status,
                metadata={"timestamp": datetime.utcnow().isoformat()}
            )
    
    def log_control_plane_iteration(
        self,
        iteration: int,
        current_node: str,
        next_node: str
    ) -> None:
        """Log a control plane iteration.
        
        Args:
            iteration: Iteration number
            current_node: Currently executing node
            next_node: Next node to execute
        """
        if self.logger:
            self.logger.control_plane_iteration(
                iteration=iteration,
                current_node=current_node,
                next_node=next_node
            )
    
    def log_control_plane_fallback(
        self,
        iteration: int,
        reason: str,
        fallback_path: Optional[List[str]] = None
    ) -> None:
        """Log fallback trigger.
        
        Args:
            iteration: Iteration when fallback triggered
            reason: Reason for fallback
            fallback_path: Optional fallback path
        """
        if self.logger:
            self.logger.control_plane_fallback(
                iteration=iteration,
                reason=reason,
                fallback_path=fallback_path
            )
    
    def log_planner_decision(
        self,
        iteration: int,
        next_node: str,
        confidence: float,
        reasoning: str
    ) -> None:
        """Log planner decision.
        
        Args:
            iteration: Iteration number
            next_node: Decided next node
            confidence: Confidence score
            reasoning: Reasoning explanation
        """
        if self.logger:
            self.logger.planner_decision(
                iteration=iteration,
                next_node=next_node,
                confidence=confidence,
                reasoning=reasoning
            )
    
    def log_executor_start(
        self,
        iteration: int,
        node_id: str,
        inputs: Optional[Dict[str, Any]] = None
    ) -> None:
        """Log executor start.
        
        Args:
            iteration: Iteration number
            node_id: Node being executed
            inputs: Input parameters
        """
        if self.logger:
            self.logger.executor_start(
                iteration=iteration,
                node_id=node_id,
                inputs=inputs
            )
    
    def log_executor_success(
        self,
        iteration: int,
        node_id: str,
        output: Optional[Dict[str, Any]] = None,
        duration_ms: float = 0
    ) -> None:
        """Log executor success.
        
        Args:
            iteration: Iteration number
            node_id: Node that succeeded
            output: Output data
            duration_ms: Execution duration in milliseconds
        """
        if self.logger:
            self.logger.executor_success(
                iteration=iteration,
                node_id=node_id,
                output=output,
                metadata={"duration_ms": duration_ms}
            )
    
    def log_executor_failure(
        self,
        iteration: int,
        node_id: str,
        error: str,
        duration_ms: float = 0
    ) -> None:
        """Log executor failure.
        
        Args:
            iteration: Iteration number
            node_id: Node that failed
            error: Error message
            duration_ms: Execution duration
        """
        if self.logger:
            self.logger.executor_failure(
                iteration=iteration,
                node_id=node_id,
                error=error,
                metadata={"duration_ms": duration_ms}
            )
    
    def log_tool_call_success(
        self,
        iteration: int,
        tool_name: str,
        duration_ms: float = 0
    ) -> None:
        """Log successful tool call.
        
        Args:
            iteration: Iteration number
            tool_name: Name of the tool
            duration_ms: Execution duration
        """
        if self.logger:
            self.logger.tool_call_success(
                iteration=iteration,
                tool_name=tool_name,
                metadata={"duration_ms": duration_ms}
            )
    
    def log_tool_call_failure(
        self,
        iteration: int,
        tool_name: str,
        error: str,
        duration_ms: float = 0
    ) -> None:
        """Log failed tool call.
        
        Args:
            iteration: Iteration number
            tool_name: Name of the tool
            error: Error message
            duration_ms: Execution duration
        """
        if self.logger:
            self.logger.tool_call_failure(
                iteration=iteration,
                tool_name=tool_name,
                error=error,
                metadata={"duration_ms": duration_ms}
            )
    
    def get_execution_log_report(self) -> Dict[str, Any]:
        """Get structured execution log for current session.
        
        Returns:
            Dictionary with all logs and statistics
        """
        if not self.logger:
            return {}
        
        return self.logger.to_dict()
    
    def save_execution_log(self, filepath: str) -> bool:
        """Save execution log to file.
        
        Args:
            filepath: Where to save the log
            
        Returns:
            True if successful
        """
        if not self.logger:
            return False
        
        return self.logger.save_report(filepath)
    
    def _generate_system_prompt(
        self,
        tool_desc: Dict[str, List[Dict[str, Any]]],
        data_items: List[str],
        software_items: List[str],
        is_retrieval: bool = False,
    ) -> str:
        """Generate the system prompt.
        
        Args:
            tool_desc: Dictionary of tool descriptions by module
            data_items: List of data items
            software_items: List of software items
            is_retrieval: Whether this is after retrieval
            
        Returns:
            Generated system prompt
        """
        # Get domain-specific prompt
        domain_prompt = self._get_domain_prompt()
        base_prompt_modifier = ""
        if getattr(self.config_manager, "config", None) and getattr(self.config_manager.config, "prompt", None):
            base_prompt_modifier = getattr(self.config_manager.config.prompt, "base_prompt_modifier", "") or ""
        
        # Base instructions
        base_instructions = """
You are a stateful agent that improves through user interactions.

Given a task, make a plan first. Format your plan as a checklist:
1. [ ] First step
2. [ ] Second step

Update after each step:
1. [✓] First step (completed)
2. [ ] Second step

At each turn, provide your thinking and then either:

1) Call deterministic tools using <tool_call> tags:
   <tool_call>tool_name(param1=value1, param2=value2)</tool_call>
   
2) Provide final solution: <solution> Answer </solution>

IMPORTANT:
- Use deterministic tools for all operations (scoring, ranking, constraint checking, data processing)
- Accept deterministic tool outputs as authoritative (do not override)
- Update user preferences and constraints based on interactions
- Always include EITHER <tool_call> or <solution> tag in each response
- CODE EXECUTION IS DISABLED - use only predefined tools
"""
        prompt_sections = [domain_prompt.strip()]
        if base_prompt_modifier.strip():
            prompt_sections.append(base_prompt_modifier.strip())
        prompt_sections.append(base_instructions.strip())
        prompt_header = "\n\n".join(prompt_sections)
        
        # Format tools
        tools_text = self._format_tools(tool_desc)
        
        # Format data and software
        data_text = "\\n".join([f"- {item}" for item in data_items])
        software_text = "\\n".join([f"- {item}" for item in software_items])
        
        # Format deterministic tools
        det_tools_text = self.deterministic_tools.get_tool_descriptions()
        
        # Format user state context
        state_context = self._format_user_state_context()
        
        # Combine all parts
        prompt = "\n\n".join([
            prompt_header,
            state_context,
            f"Deterministic Tools (use these for scoring/ranking/constraints):\n{det_tools_text}",
            f"Available Code Execution Tools:\n{tools_text}",
            f"Available Data:\n{data_text}",
            f"Available Software:\n{software_text}",
            f"Working Directory: {self.path}",
        ])
        
        return prompt
    
    def _format_tools(self, tool_desc: Dict[str, List[Dict[str, Any]]]) -> str:
        """Format tools for the system prompt.
        
        Args:
            tool_desc: Dictionary of tools by module
            
        Returns:
            Formatted tool description string
        """
        formatted = []
        for module, tools in tool_desc.items():
            formatted.append(f"\\nModule: {module}")
            for tool in tools:
                name = tool.get("name", "unknown")
                desc = tool.get("description", "No description")
                formatted.append(f"  - {name}: {desc}")
        
        return "\\n".join(formatted)
    
    def _format_user_state_context(self) -> str:
        """Format user state context for system prompt.
        
        Returns:
            Formatted user state context
        """
        if not self.current_user_state:
            return "User State: No persistent state (first interaction or state disabled)"
        
        context = self.current_user_state.get_relevant_context()
        
        formatted = ["\\nUser State Context:"]
        formatted.append(f"  Interaction Count: {context['interaction_count']}")
        
        if context.get('preferences'):
            formatted.append(f"  Preferences: {json.dumps(context['preferences'], indent=2)}")
        
        if context.get('hard_constraints'):
            formatted.append(f"  Hard Constraints: {len(context['hard_constraints'])} active")
        
        if context.get('recent_rejections'):
            formatted.append(f"  Recent Rejections: {len(context['recent_rejections'])}")
        
        if context.get('recent_acceptances'):
            formatted.append(f"  Recent Acceptances: {len(context['recent_acceptances'])}")
        
        return "\\n".join(formatted)
    
    def configure(self, self_critic: bool = False, test_time_scale_round: int = 0):
        """Configure the agent workflow.
        
        Args:
            self_critic: Whether to enable self-critic mode
            test_time_scale_round: Number of self-critic rounds
        """
        self.self_critic = self_critic
        self.critic_count = 0
        self.test_time_scale_round = test_time_scale_round
        
        # Prepare tool descriptions
        tool_desc = {k: v for k, v in self.module2api.items()}
        
        # Prepare data and software lists
        data_items = list(self.data_dict.keys())
        software_items = list(self.software_dict.keys())
        
        # Generate system prompt
        self.system_prompt = self._generate_system_prompt(
            tool_desc=tool_desc,
            data_items=data_items,
            software_items=software_items,
            is_retrieval=False
        )
        
        # Build the workflow
        self._build_workflow()
    
    def _build_workflow(self):
        """Build the LangGraph workflow using deterministic nodes with Control Plane supervision."""
        
        # Initialize nodes with current configuration
        self.generate_node = GeneratePlannerNode(
            llm=self.llm,
            system_prompt=self.system_prompt
        )
        # Code execution disabled - only predefined tools allowed
        # self.execute_node = ExecuteCodeExecutorNode(
        #     timeout_seconds=self.timeout_seconds
        # )
        self.execute_tool_node = ExecuteToolExecutorNode(
            deterministic_tools=self.deterministic_tools
        )
        
        # Register all nodes with Control Plane
        self.control_plane.register_node(self.generate_node)
        # self.control_plane.register_node(self.execute_node)  # Code execution disabled
        self.control_plane.register_node(self.execute_tool_node)
        
        # Register fallback paths
        # If tool execution fails, fall back to generate for alternative approach
        self.control_plane.register_fallback("execute_tool", "generate")
        
        def generate(state: AgentState) -> AgentState:
            """Generate node: uses Control Plane to execute PlannerNode."""
            # Prepare inputs for planner
            inputs = {
                "messages": state["messages"],
                "current_state": {"message_count": len(state["messages"])}
            }
            
            # Execute through Control Plane (provides execution graph automatically)
            result = self.control_plane.execute_node(
                node_id="generate",
                inputs=inputs,
                validate_decision=True  # Control Plane validates routing decisions
            )
            
            # Parse LLM response (still need to invoke LLM for actual response content)
            messages = [SystemMessage(content=self.system_prompt)] + state["messages"]
            response = self.llm.invoke(messages)
            msg = str(response.content)
            
            # Auto-close tags if needed
            if "<solution>" in msg and "</solution>" not in msg:
                msg += "</solution>"
            if "<tool_call>" in msg and "</tool_call>" not in msg:
                msg += "</tool_call>"
            
            # Parse tags (code execution disabled)
            answer_match = re.search(r"<solution>(.*?)</solution>", msg, re.DOTALL)
            tool_call_match = re.search(r"<tool_call>(.*?)</tool_call>", msg, re.DOTALL)
            
            state["messages"].append(AIMessage(content=msg.strip()))
            
            # Determine next step based on Control Plane validation
            if result["success"] and result["output"]:
                # Use validated decision from Control Plane
                state["next_step"] = result["output"]["next_node"]
            elif answer_match:
                state["next_step"] = "end"
            elif tool_call_match:
                state["next_step"] = "execute_tool"
            else:
                # Error handling
                error_count = sum(
                    1 for m in state["messages"] 
                    if isinstance(m, AIMessage) and "no tags" in m.content.lower()
                )
                if error_count >= 2:
                    state["next_step"] = "end"
                else:
                    state["messages"].append(
                        HumanMessage(content="Please include either <tool_call> or <solution> tag.")
                    )
                    state["next_step"] = "generate"
            
            return state
        
        # Code execution node removed - only predefined tools allowed
        
        def execute_tool(state: AgentState) -> AgentState:
            """Execute tool node: runs deterministic tool through Control Plane."""
            last_message = state["messages"][-1].content
            tool_call_match = re.search(r"<tool_call>(.*?)</tool_call>", last_message, re.DOTALL)
            
            if tool_call_match:
                tool_call_str = tool_call_match.group(1).strip()
                
                try:
                    # Extract tool name and params
                    tool_name_match = re.match(r"(\w+)\((.*?)\)", tool_call_str, re.DOTALL)
                    if tool_name_match:
                        tool_name = tool_name_match.group(1)
                        params_str = tool_name_match.group(2)
                        
                        # Parse parameters
                        params = {}
                        if params_str.strip():
                            params = eval(f"dict({params_str})")
                        
                        # Execute through Control Plane
                        inputs = {"tool_name": tool_name, "parameters": params}
                        result = self.control_plane.execute_node(
                            node_id="execute_tool",
                            inputs=inputs,
                            validate_decision=False
                        )
                        
                        if result["success"]:
                            tool_result = result["output"]
                            observation = f"\n<tool_result>Tool: {tool_name}\nSuccess: {tool_result['success']}\nExplanation: {tool_result['explanation']}\nResult: {json.dumps(tool_result['result'], indent=2)}</tool_result>"
                        else:
                            observation = f"\n<tool_result>Error: {result['metadata'].get('error', 'Unknown error')}</tool_result>"
                        
                        state["messages"].append(AIMessage(content=observation.strip()))
                    else:
                        error_msg = f"\n<tool_result>Error: Could not parse tool call '{tool_call_str}'</tool_result>"
                        state["messages"].append(AIMessage(content=error_msg))
                except Exception as e:
                    error_msg = f"\n<tool_result>Error executing tool: {str(e)}</tool_result>"
                    state["messages"].append(AIMessage(content=error_msg))
            
            return state
        
        def routing_function(state: AgentState) -> Literal["execute_tool", "generate", "end"]:
            """Route to next node based on state (validated by Control Plane)."""
            next_step = state.get("next_step")
            if next_step in ["execute_tool", "generate", "end"]:
                return next_step
            return "end"
        
        # Build the graph (code execution disabled)
        workflow = StateGraph(AgentState)
        workflow.add_node("generate", generate)
        # workflow.add_node("execute", execute)  # Code execution disabled
        workflow.add_node("execute_tool", execute_tool)
        
        workflow.add_conditional_edges(
            "generate",
            routing_function,
            path_map={"execute_tool": "execute_tool", "generate": "generate", "end": END}
        )
        # workflow.add_edge("execute", "generate")  # Code execution disabled
        workflow.add_edge("execute_tool", "generate")
        workflow.add_edge(START, "generate")
        
        # Compile
        self.app = workflow.compile()
        self.checkpointer = MemorySaver()
        self.app.checkpointer = self.checkpointer
    
    def go(self, prompt: str, user_id: str = "default_user") -> tuple[List[str], str]:
        """Execute the agent with deterministic control-plane orchestration."""
        print(f"\n[STATE LIFECYCLE] Loading state for user: {user_id}")
        if self.enable_state_persistence and self.state_manager:
            self.current_user_state = self.state_manager.load_state(user_id)
            self.current_user_id = user_id
            print(
                f"[STATE LIFECYCLE] Loaded state (version {self.current_user_state.version}, "
                f"{self.current_user_state.history.total_interactions} interactions)"
            )
        else:
            self.current_user_state = None
            self.current_user_id = None
            print("[STATE LIFECYCLE] State persistence disabled")

        if not self.logger:
            session_id = f"{user_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
            self.init_logger(session_id=session_id)

        self.critic_count = 0

        if self.use_tool_retriever and hasattr(self, "tool_registry"):
            self._perform_retrieval(prompt)

        print("[STATE LIFECYCLE] Executing workflow (control plane)...")
        self.control_plane.set_logger(self.logger)

        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
        context = self.control_plane.create_context(start_node="generate", prompt_hash=prompt_hash)

        state: Dict[str, Any] = {
            "messages": [HumanMessage(content=prompt)],
            "last_tool_result": None,
            "prompt": prompt
        }

        transition_map = {
            "generate": ["execute_tool", "end"],
            "execute_tool": ["generate", "end"]
        }

        def input_resolver(node_id: str, state: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
            if node_id == "generate":
                return {
                    "messages": state["messages"],
                    "current_state": {"message_count": len(state["messages"])}
                }
            if node_id == "execute_tool":
                if not state.get("messages"):
                    return {}
                last_msg = state["messages"][-1].content if hasattr(state["messages"][-1], "content") else ""
                tool_call_match = re.search(r"<tool_call>(.*?)</tool_call>", last_msg, re.DOTALL)
                if not tool_call_match:
                    return {}
                tool_call_str = tool_call_match.group(1).strip()
                tool_name_match = re.match(r"(\w+)\((.*?)\)", tool_call_str, re.DOTALL)
                if not tool_name_match:
                    return {}
                tool_name = tool_name_match.group(1)
                params_str = tool_name_match.group(2)
                params = {}
                if params_str.strip():
                    params = eval(f"dict({params_str})")
                return {"tool_name": tool_name, "parameters": params}
            return {}

        def transition_resolver(
            current_node: str,
            result: Dict[str, Any],
            state: Dict[str, Any],
            ctx: Any
        ) -> Optional[str]:
            if current_node == "generate" and result.get("output"):
                return result["output"].get("next_node", "end")
            if current_node == "execute_tool":
                return "generate"
            return "end"

        def post_step(node_id: str, result: Dict[str, Any], state: Dict[str, Any], ctx: Any) -> None:
            if node_id == "generate" and result.get("output"):
                raw_message = result["output"].get("raw_message", "")
                if raw_message:
                    state["messages"].append(AIMessage(content=raw_message.strip()))
            if node_id == "execute_tool":
                tool_name = result.get("metadata", {}).get("tool_name") or "tool"
                if result.get("success"):
                    tool_output = result.get("output", {})
                    observation = (
                        f"\n<tool_result>Tool: {tool_name}\nSuccess: {tool_output.get('success', False)}\n"
                        f"Explanation: {tool_output.get('explanation', '')}\n"
                        f"Result: {json.dumps(tool_output.get('result'), indent=2)}</tool_result>"
                    )
                else:
                    observation = (
                        f"\n<tool_result>Error: {result.get('metadata', {}).get('error', 'Unknown error')}</tool_result>"
                    )
                state["messages"].append(AIMessage(content=observation.strip()))

        ctx = self.control_plane.run(
            start_node="generate",
            state=state,
            transition_map=transition_map,
            input_resolver=input_resolver,
            transition_resolver=transition_resolver,
            post_step=post_step,
            context=context,
            terminal_node="end"
        )

        self.log = [m.content for m in state["messages"] if hasattr(m, "content")]
        final_message = state["messages"][-1].content if state.get("messages") else ""

        print("\n[STATE LIFECYCLE] Extracting learnings from interaction...")
        if self.current_user_state:
            self._extract_and_update_state(prompt, self.log, final_message)

        if self.enable_state_persistence and self.state_manager and self.current_user_state:
            print(f"[STATE LIFECYCLE] Saving state (new version {self.current_user_state.version})...")
            success = self.state_manager.save_state(self.current_user_state)
            if success:
                print("[STATE LIFECYCLE] State saved successfully")
            else:
                print("[STATE LIFECYCLE] Failed to save state")

        if ctx.termination_reason == "terminal_node_reached" and ctx.path:
            self._record_execution_path(prompt, ctx.path, metadata={"termination": ctx.termination_reason})

        print("[STATE LIFECYCLE] Request complete. Agent idle.\n")

        if self.enable_state_persistence:
            replay_log_path = f"{self.state_manager.state_dir}/replay_{user_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
            self.control_plane.save_replay_log(replay_log_path)
            print(f"[CONTROL PLANE] Replay log saved: {replay_log_path}")

        return self.log, final_message
    
    def _extract_and_update_state(
        self,
        prompt: str,
        interaction_log: List[str],
        final_output: str
    ) -> None:
        """Extract learnings from interaction and update state.
        
        Args:
            prompt: Original user prompt
            interaction_log: Full interaction log
            final_output: Final output message
        """
        if not self.current_user_state:
            return
        
        # Increment interaction count
        self.current_user_state.increment_interaction_count()
        
        # Extract structured updates using deterministic tool
        result = self.deterministic_tools.execute(
            "extract_state_updates",
            interaction_log=interaction_log,
            current_state=self.current_user_state.to_dict()
        )
        
        if result["success"]:
            updates = result["result"]
            
            # Apply preference updates
            if updates.get("preferences"):
                self.current_user_state.update_preferences(updates["preferences"])
                print(f"  - Updated preferences: {list(updates['preferences'].keys())}")
            
            # Add outcomes
            for outcome in updates.get("outcomes", []):
                self.current_user_state.add_outcome(outcome)
            
            # Add session summary
            summary = {
                "prompt": prompt[:200],  # Truncate
                "outcome_type": "success" if "success" in final_output.lower() else "unknown",
                "timestamp": datetime.utcnow().isoformat(),
                "message_count": len(interaction_log)
            }
            self.current_user_state.add_session_summary(summary)
            print(f"  - Added session summary")
            
            print(f"  - Total interactions: {self.current_user_state.history.total_interactions}")
        else:
            print(f"  - State extraction failed: {result['explanation']}")
    
    def _perform_retrieval(self, prompt: str):
        """Perform tool retrieval and update system prompt.
        
        Args:
            prompt: User query
        """
        # Gather resources
        all_tools = self.tool_registry.tools if hasattr(self, "tool_registry") else []
        
        resources = {
            "tools": all_tools,
            "data_lake": [{"name": k, "description": v} for k, v in self.data_dict.items()],
            "libraries": [{"name": k, "description": v} for k, v in self.software_dict.items()],
        }
        
        # Retrieve
        if self.retriever.use_vector_search:
            selected = self.retriever.vector_based_retrieval(prompt, resources)
        else:
            selected = self.retriever.prompt_based_retrieval(prompt, resources, self.llm)
        
        # Update system prompt with selected resources
        tool_desc = {}
        for tool in selected["tools"]:
            if isinstance(tool, dict):
                module = tool.get("module", "unknown")
                if module not in tool_desc:
                    tool_desc[module] = []
                tool_desc[module].append(tool)
        
        data_items = [
            item["name"] if isinstance(item, dict) else item 
            for item in selected["data_lake"]
        ]
        software_items = [
            item["name"] if isinstance(item, dict) else item 
            for item in selected["libraries"]
        ]
        
        self.system_prompt = self._generate_system_prompt(
            tool_desc=tool_desc,
            data_items=data_items,
            software_items=software_items,
            is_retrieval=True
        )    
    def _record_execution_path(
        self,
        prompt: str,
        node_sequence: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Record a successful execution path for future replayability.
        
        This is called after an execution completes successfully.
        The recorded path can be retrieved as a fallback if a similar
        prompt fails in the future.
        
        Args:
            prompt: The original user prompt
            node_sequence: List of node IDs that executed in order
            metadata: Optional metadata (duration, memory, etc.)
            
        Returns:
            True if path was recorded successfully
        """
        try:
            # Hash the prompt for indexing
            prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
            
            # Add timing metadata
            if metadata is None:
                metadata = {}
            metadata["nodes_executed"] = len(node_sequence)
            metadata["recorded_at"] = datetime.utcnow().isoformat()
            
            # Store in historical execution graph
            success = self.execution_graph.add_path(
                prompt_hash=prompt_hash,
                node_sequence=node_sequence,
                metadata=metadata
            )
            
            if success:
                print(f"✓ Recorded execution path ({len(node_sequence)} nodes) for future reuse")
            
            return success
        except Exception as e:
            print(f"Warning: Could not record execution path: {e}")
            return False
    
    def _get_fallback_path(self, prompt: str) -> Optional[List[str]]:
        """Retrieve a fallback execution path for a prompt.
        
        If the current execution fails, this tries to find a previously
        successful node sequence that can be replayed.
        
        Args:
            prompt: The user prompt to get fallback for
            
        Returns:
            List of node IDs (execution path) or None if no fallback available
        """
        try:
            prompt_hash = hashlib.md5(prompt.encode()).hexdigest()
            fallback = self.execution_graph.get_fallback_path(prompt_hash)
            
            if fallback:
                print(f"✓ Found fallback path: {' → '.join(fallback)}")
            else:
                print(f"  No fallback path available for this prompt")
            
            return fallback
        except Exception as e:
            print(f"Warning: Could not retrieve fallback path: {e}")
            return None
    
    def _query_similar_execution_paths(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[List[str]]:
        """Query for execution paths from similar previous prompts.
        
        Uses vector-based semantic similarity to find paths from
        prompts similar to the current one. This allows bootstrapping
        from prior successful executions.
        
        Args:
            prompt: The current user prompt
            context: Optional execution context (failures, constraints)
            
        Returns:
            Recommended node sequence or None if no similar path found
        """
        try:
            # TODO: Embed prompt (requires embedding model)
            prompt_vector = None  # Would compute embedding here
            
            similar_path = self.execution_graph.query_similar_path(
                prompt_vector=prompt_vector,
                context=context,
                top_k=3
            )
            
            if similar_path:
                print(f"✓ Found similar execution path: {' → '.join(similar_path)}")
            
            return similar_path
        except Exception as e:
            print(f"Warning: Could not query similar paths: {e}")
            return None
    
    def get_execution_statistics(self) -> Dict[str, Any]:
        """Get statistics about recorded execution paths.
        
        Useful for monitoring and optimization.
        
        Returns:
            Dictionary with execution statistics
        """
        return self.execution_graph.get_statistics()

    def get_config(self) -> Dict[str, Any]:
        """Get current framework configuration.
        
        Returns:
            Dictionary with all configuration sections
        """
        return self.config_manager.get_config_dict()

    def load_config_from_file(self, filepath: str) -> None:
        """Load configuration from JSON file.
        
        Allows clients to edit config.json without code changes.
        
        Args:
            filepath: Path to JSON configuration file
        """
        self.config_manager.load_config(filepath)
        if self.logger:
            self.logger.framework_config_loaded(filepath)

    def save_config_to_file(self, filepath: str) -> None:
        """Save current configuration to JSON file.
        
        Args:
            filepath: Path where config.json will be saved
        """
        self.config_manager.save_config(filepath)
        if self.logger:
            self.logger.framework_config_saved(filepath)

    def update_executor_config(
        self, 
        max_retries: Optional[int] = None,
        timeout_seconds: Optional[int] = None,
        enable_fallback: Optional[bool] = None
    ) -> None:
        """Update executor configuration parameters.
        
        Args:
            max_retries: Maximum retry attempts for tool execution
            timeout_seconds: Timeout for executor operations
            enable_fallback: Whether to use fallback paths on failure
        """
        kwargs = {}
        if max_retries is not None:
            kwargs['max_retries'] = max_retries
        if timeout_seconds is not None:
            kwargs['timeout_seconds'] = timeout_seconds
        if enable_fallback is not None:
            kwargs['enable_fallback'] = enable_fallback
        
        if kwargs:
            executor_config = self.config_manager.get_executor_config()
            for key, value in kwargs.items():
                setattr(executor_config, key, value)
            self.config_manager.set_executor_config(executor_config)
            if self.logger:
                self.logger.framework_config_updated('executor', kwargs)

    def update_control_plane_config(
        self, 
        max_iterations: Optional[int] = None,
        enable_loop_detection: Optional[bool] = None
    ) -> None:
        """Update control plane configuration parameters.
        
        Args:
            max_iterations: Maximum iterations for execution loop
            enable_loop_detection: Whether to detect execution loops
        """
        kwargs = {}
        if max_iterations is not None:
            kwargs['max_iterations'] = max_iterations
        if enable_loop_detection is not None:
            kwargs['enable_loop_detection'] = enable_loop_detection
        
        if kwargs:
            cp_config = self.config_manager.get_control_plane_config()
            for key, value in kwargs.items():
                setattr(cp_config, key, value)
            self.config_manager.set_control_plane_config(cp_config)
            if self.logger:
                self.logger.framework_config_updated('control_plane', kwargs)

    def update_logger_config(
        self, 
        enable_persistence: Optional[bool] = None,
        format_type: Optional[str] = None
    ) -> None:
        """Update logger configuration parameters.
        
        Args:
            enable_persistence: Whether to persist logs to disk
            format_type: Log format type ('json', 'console', or 'compact')
        """
        kwargs = {}
        if enable_persistence is not None:
            kwargs['enable_persistence'] = enable_persistence
        if format_type is not None:
            kwargs['format_type'] = format_type
        
        if kwargs:
            logger_config = self.config_manager.get_logger_config()
            for key, value in kwargs.items():
                setattr(logger_config, key, value)
            self.config_manager.set_logger_config(logger_config)
            if self.logger:
                self.logger.framework_config_updated('logger', kwargs)

    def validate_config(self) -> bool:
        """Validate current configuration for consistency.
        
        Returns:
            True if configuration is valid, False otherwise
        """
        is_valid = self.config_manager.validate()
        if self.logger:
            if is_valid:
                self.logger.framework_config_validated(True)
            else:
                self.logger.framework_config_validated(False)
        return is_valid

    def handle_framework_exception(self, exception: FrameworkException) -> Dict[str, Any]:
        """Handle framework exception with control plane policy.
        
        Provides deterministic exception handling based on exception type:
        - Retryable exceptions: trigger node retry
        - Fallback exceptions: activate fallback path
        - Termination exceptions: stop execution
        - Recovery exceptions: continue with fallback
        
        Args:
            exception: Framework exception to handle
            
        Returns:
            Dictionary with handling decision and context
        """
        decision = {
            "exception_type": exception.__class__.__name__,
            "message": exception.message,
            "should_retry": ExceptionHandler.is_retryable(exception),
            "should_fallback": ExceptionHandler.should_fallback(exception),
            "should_terminate": ExceptionHandler.should_terminate(exception),
            "is_recovery": getattr(exception, 'is_recovery', False),
            "recovery_suggestion": exception.recovery_suggestion,
            "context": exception.context.to_dict() if exception.context else None
        }

        # Log exception handling
        if self.logger:
            if decision["should_terminate"]:
                self.logger.framework_exception_terminating(
                    exception.__class__.__name__,
                    exception.message,
                    exception.context
                )
            elif decision["should_fallback"]:
                self.logger.framework_exception_fallback(
                    exception.__class__.__name__,
                    exception.message,
                    exception.context
                )
            elif decision["should_retry"]:
                self.logger.framework_exception_retry(
                    exception.__class__.__name__,
                    exception.message,
                    exception.context
                )
            else:
                self.logger.framework_exception_logged(
                    exception.__class__.__name__,
                    exception.message,
                    exception.context
                )

        return decision

    def log_node_failure(
        self,
        node_id: str,
        iteration: int,
        max_retries: int,
        error_message: str
    ) -> NodeFailure:
        """Create and log a node failure exception.
        
        Used when a node has exhausted all retries. Creates the exception
        with proper context and logs it for audit trail.
        
        Args:
            node_id: ID of failed node
            iteration: Current iteration
            max_retries: Number of retries attempted
            error_message: Failure reason
            
        Returns:
            NodeFailure exception (caller decides to raise or handle)
        """
        exception = NodeFailure(
            node_id=node_id,
            iteration=iteration,
            max_retries=max_retries,
            error_message=error_message,
            recovery_suggestion="Consider fallback path or termination"
        )

        if self.logger:
            self.logger.framework_exception_logged(
                "NodeFailure",
                exception.message,
                exception.context
            )

        return exception

    def log_max_retries_exceeded(
        self,
        node_id: str,
        iteration: int,
        current_retry: int,
        max_retries: int,
        last_error: str
    ) -> MaxRetriesExceeded:
        """Create and log max retries exceeded exception.
        
        Args:
            node_id: Node that exceeded retries
            iteration: Current iteration
            current_retry: Which retry attempt failed
            max_retries: Maximum retries configured
            last_error: Last error message
            
        Returns:
            MaxRetriesExceeded exception
        """
        exception = MaxRetriesExceeded(
            node_id=node_id,
            iteration=iteration,
            current_retry=current_retry,
            max_retries=max_retries,
            last_error=last_error
        )

        if self.logger:
            self.logger.framework_exception_logged(
                "MaxRetriesExceeded",
                exception.message,
                exception.context
            )

        return exception

    def log_fallback_triggered(
        self,
        failed_node: str,
        fallback_path: List[str],
        iteration: int,
        failure_reason: str
    ) -> FallbackTriggered:
        """Create and log fallback triggered exception.
        
        Called when fallback mechanism is activated. This is a recovery
        action, not a failure. Logs it for audit trail.
        
        Args:
            failed_node: Node that triggered fallback
            fallback_path: New execution path to use
            iteration: Current iteration
            failure_reason: Why fallback was needed
            
        Returns:
            FallbackTriggered exception (recovery action)
        """
        exception = FallbackTriggered(
            failed_node=failed_node,
            fallback_path=fallback_path,
            iteration=iteration,
            failure_reason=failure_reason
        )

        if self.logger:
            self.logger.framework_exception_fallback(
                "FallbackTriggered",
                exception.message,
                exception.context
            )

        return exception

    def log_max_iterations_exceeded(
        self,
        current_iteration: int,
        max_iterations: int,
        last_node: Optional[str] = None
    ) -> MaxIterationsExceeded:
        """Create and log max iterations exceeded exception.
        
        Called when control plane enforces termination due to iteration limit.
        This triggers immediate execution termination.
        
        Args:
            current_iteration: Current iteration count
            max_iterations: Maximum allowed iterations
            last_node: Node executing when limit hit
            
        Returns:
            MaxIterationsExceeded exception (should be raised)
        """
        exception = MaxIterationsExceeded(
            current_iteration=current_iteration,
            max_iterations=max_iterations,
            last_node=last_node
        )

        if self.logger:
            self.logger.framework_exception_terminating(
                "MaxIterationsExceeded",
                exception.message,
                exception.context
            )

        return exception