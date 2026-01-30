"""Deterministic tools for constraint checking, scoring, and ranking.

These tools provide authoritative, reproducible outputs that the LLM
must accept. They handle logic-heavy operations that should not be
delegated to LLM reasoning.

All tools inherit from ExecutorNode to enforce the deterministic node contract:
- Deterministic execution (same input -> same output)
- Memory constraints
- Clear input/output types
- Transparent side effects
- No code generation
- No graph modification
"""

from typing import List, Dict, Any, Callable, Optional
from abc import ABC, abstractmethod
from datetime import datetime
from time import time
import json

from agent_framework.nodes import ExecutorNode


class DeterministicTool(ExecutorNode):
    """Base class for deterministic tools.
    
    All deterministic tools inherit from ExecutorNode and must:
    - Produce identical output for identical input (deterministic)
    - Be independently testable
    - Return structured results
    - Not rely on LLM reasoning for core logic
    - Follow the node execution contract
    """
    
    def __init__(
        self,
        tool_id: str,
        inputs: Dict[str, type],
        outputs: Dict[str, type],
        timeout: float = 10.0,
        memory_limit_mb: int = 50
    ):
        """Initialize a deterministic tool.
        
        Args:
            tool_id: Unique identifier for the tool
            inputs: Dictionary mapping input parameter names to types
            outputs: Dictionary mapping output field names to types
            timeout: Execution timeout in seconds
            memory_limit_mb: Memory limit in MB
        """
        super().__init__(
            node_id=tool_id,
            inputs=inputs,
            outputs=outputs,
            tool_name=tool_id,
            retries=1,
            timeout=timeout,
            memory_limit_mb=memory_limit_mb,
            side_effects={"state_update": "may update agent state"},
            idempotent=True
        )
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema for LLM and introspection.
        
        Returns:
            Schema describing tool name, description, parameters
        """
        # Get base node schema
        node_schema = super().get_schema()
        
        # Add tool-specific descriptions
        tool_schema = {
            "name": self.id,
            "type": "deterministic_tool",
            "description": self._get_description(),
            "node_contract": node_schema,
        }
        
        return tool_schema
    
    @abstractmethod
    def _get_description(self) -> str:
        """Get description of this tool.
        
        Returns:
            Human-readable description
        """
        pass
    
    @abstractmethod
    def execute(self, **kwargs) -> Dict[str, Any]:
        """Execute the tool following ExecutorNode contract.
        
        Must return:
        {
            "success": bool,
            "output": {...},  # matches declared outputs
            "metadata": {
                "duration_ms": float,
                "memory_used_mb": float,
                "attempt": int,
                "timestamp": str,
                "error": str (if failed)
            }
        }
        
        Args:
            **kwargs: Input parameters matching declared inputs
        
        Returns:
            Result dictionary with success, output, and metadata
        """
        pass

class ConstraintChecker(DeterministicTool):
    """Check if items satisfy constraints."""
    
    def __init__(self):
        """Initialize constraint checker."""
        super().__init__(
            tool_id="check_constraints",
            inputs={
                "items": list,
                "hard_constraints": list,
                "soft_constraints": list
            },
            outputs={
                "passed": list,
                "failed": list,
                "pass_count": int,
                "fail_count": int
            },
            timeout=5.0,
            memory_limit_mb=100
        )
    
    def _get_description(self) -> str:
        """Get tool description."""
        return "Check items against hard and soft constraints. Returns passed and failed items with violations."
    
    def execute(
        self,
        items: List[Dict[str, Any]],
        hard_constraints: List[Dict[str, Any]],
        soft_constraints: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Check items against constraints.
        
        Args:
            items: List of items to check
            hard_constraints: List of hard constraints (must satisfy)
            soft_constraints: List of soft constraints (preferences)
            
        Returns:
            Result with filtered items and violations
        """
        start_time = time()
        try:
            soft_constraints = soft_constraints or []
            
            passed_items = []
            failed_items = []
            
            for item in items:
                violations = []
                soft_violations = []
                
                # Check hard constraints
                for constraint in hard_constraints:
                    if not self._check_constraint(item, constraint):
                        violations.append(constraint)
                
                # Check soft constraints
                for constraint in soft_constraints:
                    if not self._check_constraint(item, constraint):
                        soft_violations.append(constraint)
                
                if not violations:
                    passed_items.append({
                        "item": item,
                        "soft_violations": soft_violations
                    })
                else:
                    failed_items.append({
                        "item": item,
                        "violations": violations
                    })
            
            duration_ms = (time() - start_time) * 1000
            
            return {
                "success": True,
                "output": {
                    "passed": passed_items,
                    "failed": failed_items,
                    "pass_count": len(passed_items),
                    "fail_count": len(failed_items)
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
                    "error": f"Constraint checking failed: {str(e)}",
                    "duration_ms": duration_ms,
                    "memory_used_mb": 0,
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
            }
    
    def _check_constraint(self, item: Dict[str, Any], constraint: Dict[str, Any]) -> bool:
        """Check single constraint against item.
        
        Args:
            item: Item to check
            constraint: Constraint with field, operator, value
            
        Returns:
            True if constraint satisfied
        """
        field = constraint.get("field")
        operator = constraint.get("operator")
        value = constraint.get("value")
        
        if field not in item:
            return False
        
        item_value = item[field]
        
        # Handle different operators
        if operator == "==":
            return item_value == value
        elif operator == "!=":
            return item_value != value
        elif operator == ">":
            return item_value > value
        elif operator == ">=":
            return item_value >= value
        elif operator == "<":
            return item_value < value
        elif operator == "<=":
            return item_value <= value
        elif operator == "in":
            return item_value in value
        elif operator == "not_in":
            return item_value not in value
        elif operator == "contains":
            return value in item_value
        else:
            return True  # Unknown operator, pass by default


class ItemScorer(DeterministicTool):
    """Score items based on weighted features."""
    
    def __init__(self):
        """Initialize item scorer."""
        super().__init__(
            tool_id="score_items",
            inputs={
                "items": list,
                "feature_weights": dict,
                "normalize": bool
            },
            outputs={
                "scored_items": list,
                "count": int
            },
            timeout=5.0,
            memory_limit_mb=100
        )
    
    def _get_description(self) -> str:
        """Get tool description."""
        return "Score items using weighted features. Returns items sorted by score."
    
    def execute(
        self,
        items: List[Dict[str, Any]],
        feature_weights: Dict[str, float],
        normalize: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """Score items using weighted features.
        
        Args:
            items: List of items to score
            feature_weights: Dictionary mapping feature names to weights
            normalize: Whether to normalize scores to 0-1
            
        Returns:
            Result with scored items
        """
        start_time = time()
        try:
            scored_items = []
            
            for item in items:
                score = 0.0
                feature_scores = {}
                
                for feature, weight in feature_weights.items():
                    if feature in item:
                        feature_value = item[feature]
                        # Assume feature values are already normalized 0-1
                        feature_score = float(feature_value) * weight
                        feature_scores[feature] = feature_score
                        score += feature_score
                
                scored_items.append({
                    "item": item,
                    "total_score": score,
                    "feature_scores": feature_scores
                })
            
            # Normalize if requested
            if normalize and scored_items:
                max_score = max(s["total_score"] for s in scored_items)
                if max_score > 0:
                    for item_data in scored_items:
                        item_data["normalized_score"] = item_data["total_score"] / max_score
            
            # Sort by score (descending)
            scored_items.sort(key=lambda x: x.get("normalized_score", x["total_score"]), reverse=True)
            
            duration_ms = (time() - start_time) * 1000
            
            return {
                "success": True,
                "output": {
                    "scored_items": scored_items,
                    "count": len(scored_items)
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
                    "error": f"Item scoring failed: {str(e)}",
                    "duration_ms": duration_ms,
                    "memory_used_mb": 0,
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
            }


class ItemRanker(DeterministicTool):
    """Rank items based on multiple criteria."""
    
    def __init__(self):
        """Initialize item ranker."""
        super().__init__(
            tool_id="rank_items",
            inputs={
                "items": list,
                "criteria": list,
                "acceptances": list,
                "rejections": list
            },
            outputs={
                "ranked_items": list,
                "count": int
            },
            timeout=5.0,
            memory_limit_mb=100
        )
    
    def _get_description(self) -> str:
        """Get tool description."""
        return "Rank items based on multiple criteria and user history. Returns sorted items."
    
    def execute(
        self,
        items: List[Dict[str, Any]],
        criteria: List[Dict[str, Any]],
        acceptances: Optional[List[Dict[str, Any]]] = None,
        rejections: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Rank items based on criteria and history.
        
        Args:
            items: List of items to rank
            criteria: List of ranking criteria with field and direction
            acceptances: Optional list of previously accepted items
            rejections: Optional list of previously rejected items
            
        Returns:
            Result with ranked items
        """
        start_time = time()
        try:
            acceptances = acceptances or []
            rejections = rejections or []
            
            # Apply multi-level sorting
            ranked_items = list(items)
            
            for criterion in reversed(criteria):  # Reverse to apply in correct priority
                field = criterion.get("field")
                direction = criterion.get("direction", "desc")  # "asc" or "desc"
                reverse = (direction == "desc")
                
                ranked_items.sort(
                    key=lambda x: x.get(field, 0),
                    reverse=reverse
                )
            
            # Boost/penalize based on history
            if acceptances or rejections:
                ranked_items = self._apply_history_bias(ranked_items, acceptances, rejections)
            
            duration_ms = (time() - start_time) * 1000
            
            return {
                "success": True,
                "output": {
                    "ranked_items": ranked_items,
                    "count": len(ranked_items)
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
                    "error": f"Item ranking failed: {str(e)}",
                    "duration_ms": duration_ms,
                    "memory_used_mb": 0,
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
            }
    
    def _apply_history_bias(
        self,
        items: List[Dict[str, Any]],
        acceptances: List[Dict[str, Any]],
        rejections: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Apply bias based on acceptance/rejection history.
        
        Args:
            items: Items to bias
            acceptances: Previously accepted items
            rejections: Previously rejected items
            
        Returns:
            Reordered items
        """
        # Simple implementation: move similar-to-accepted up, similar-to-rejected down
        # This can be enhanced with semantic similarity
        
        accepted_ids = {a["item"].get("id") for a in acceptances if "item" in a}
        rejected_ids = {r["item"].get("id") for r in rejections if "item" in r}
        
        preferred = []
        neutral = []
        dispreferred = []
        
        for item in items:
            item_id = item.get("id")
            if item_id in accepted_ids:
                preferred.append(item)
            elif item_id in rejected_ids:
                dispreferred.append(item)
            else:
                neutral.append(item)
        
        return preferred + neutral + dispreferred
    
    def get_schema(self) -> Dict[str, Any]:
        """Get tool schema."""
        return super().get_schema()


class StateExtractor(DeterministicTool):
    """Extract structured state updates from interaction."""
    
    def __init__(self):
        """Initialize state extractor."""
        super().__init__(
            tool_id="extract_state_updates",
            inputs={
                "interaction_log": list,
                "current_state": dict
            },
            outputs={
                "preferences": dict,
                "constraints": dict,
                "outcomes": list,
                "patterns": dict
            },
            timeout=5.0,
            memory_limit_mb=100
        )
    
    def _get_description(self) -> str:
        """Get tool description."""
        return "Extract structured state updates from interaction log."
    
    def execute(
        self,
        interaction_log: List[str],
        current_state: Dict[str, Any],
        **kwargs
    ) -> Dict[str, Any]:
        """Extract state updates from interaction.
        
        This is a deterministic extraction that can be enhanced with LLM,
        but the final decision on what to update is deterministic.
        
        Args:
            interaction_log: List of interaction messages
            current_state: Current user state
            
        Returns:
            Structured state updates
        """
        start_time = time()
        try:
            updates = {
                "preferences": {},
                "constraints": {},
                "outcomes": [],
                "patterns": {}
            }
            
            # Deterministic rule-based extraction
            # This can be enhanced with LLM-based extraction
            
            for message in interaction_log:
                message_lower = message.lower()
                
                # Extract preference signals
                if "prefer" in message_lower or "like" in message_lower:
                    updates["preferences"]["extracted_from_interaction"] = True
                
                # Extract constraint signals
                if "must" in message_lower or "require" in message_lower or "need" in message_lower:
                    updates["constraints"]["extracted_from_interaction"] = True
                
                # Extract outcome signals
                if "success" in message_lower or "complete" in message_lower:
                    updates["outcomes"].append({
                        "type": "success",
                        "message": message[:200]  # Truncate
                    })
            
            duration_ms = (time() - start_time) * 1000
            
            return {
                "success": True,
                "output": updates,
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
                    "error": f"State extraction failed: {str(e)}",
                    "duration_ms": duration_ms,
                    "memory_used_mb": 0,
                    "attempt": 1,
                    "timestamp": datetime.utcnow().isoformat()
                }
            }


class DeterministicToolRegistry:
    """Registry for deterministic tools.
    
    Manages all deterministic tools that inherit from ExecutorNode.
    All tools in the registry must follow the node execution contract.
    """
    
    def __init__(self):
        """Initialize tool registry."""
        self.tools: Dict[str, DeterministicTool] = {}
        
        # Register default tools
        self.register(ConstraintChecker())
        self.register(ItemScorer())
        self.register(ItemRanker())
        self.register(StateExtractor())
    
    def register(self, tool: DeterministicTool) -> None:
        """Register a tool.
        
        Args:
            tool: Tool to register (must inherit from DeterministicTool/ExecutorNode)
        """
        tool_name = tool.id
        self.tools[tool_name] = tool
        print(f"Registered deterministic tool: {tool_name}")
    
    def execute(self, tool_name: str, **kwargs) -> Dict[str, Any]:
        """Execute a tool following the execution contract.
        
        Args:
            tool_name: Name of tool to execute
            **kwargs: Tool parameters
            
        Returns:
            Tool execution result with success, output, and metadata
        """
        if tool_name not in self.tools:
            return {
                "success": False,
                "result": None,
                "explanation": f"Tool '{tool_name}' not found"
            }
        
        try:
            tool = self.tools[tool_name]
            result = tool.execute(**kwargs)
            
            # Ensure result follows contract
            if "output" in result:
                # New contract format
                return result
            elif "result" in result and "explanation" in result:
                # Legacy format - convert to new format
                return {
                    "success": result.get("success", True),
                    "result": result.get("result"),
                    "explanation": result.get("explanation", "")
                }
            else:
                return result
        
        except Exception as e:
            return {
                "success": False,
                "result": None,
                "explanation": f"Error executing {tool_name}: {str(e)}"
            }
    
    def get_all_schemas(self) -> List[Dict[str, Any]]:
        """Get schemas for all registered tools.
        
        Returns:
            List of tool schemas
        """
        return [tool.get_schema() for tool in self.tools.values()]
    
    def get_tool_descriptions(self) -> str:
        """Get formatted tool descriptions.
        
        Returns:
            Formatted string of tool descriptions
        """
        descriptions = []
        for tool in self.tools.values():
            schema = tool.get_schema()
            description = schema.get("description", "No description")
            descriptions.append(f"- {schema['name']}: {description}")
        return "\n".join(descriptions)
