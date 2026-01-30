"""Configuration module for agent framework.

Centralized configuration for global parameters and thresholds.
All modules reference this config for enforcement.
Clients can edit configuration without changing code.
"""

import json
import os
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, asdict, field


@dataclass
class ExecutorConfig:
    """Configuration for executor nodes."""
    
    max_retries: int = 2
    timeout_seconds: float = 30.0
    memory_limit_mb: int = 100
    enable_timeout_recovery: bool = True
    retry_backoff_ms: int = 100


@dataclass
class ControlPlaneConfig:
    """Configuration for control plane."""
    
    max_iterations: int = 100
    max_retries_per_node: int = 2
    retryable_node_types: List[str] = field(default_factory=lambda: ["planner", "executor"])
    enable_fallback: bool = True
    fallback_on_timeout: bool = True
    fallback_on_retry_exhaustion: bool = True
    log_iterations: bool = True
    validate_transitions: bool = True
    max_consecutive_failures: int = 3


@dataclass
class HistoricalGraphConfig:
    """Configuration for historical execution graph."""
    
    enable_recording: bool = True
    max_paths_per_prompt: int = 5
    enable_vector_search: bool = False
    enable_gnn_advisor: bool = False
    fallback_strategy: str = "most_recent"  # "most_recent", "highest_success_rate"


@dataclass
class LoggerConfig:
    """Configuration for agent logger."""
    
    enable_console_logging: bool = True
    enable_persistence: bool = True
    log_level: str = "info"  # "debug", "info", "warning", "error"
    max_log_file_size_mb: int = 100
    log_format: str = "compact"  # "json", "console", "compact"


@dataclass
class ToolsConfig:
    """Configuration for deterministic tools."""
    
    enable_constraint_checker: bool = True
    enable_item_scorer: bool = True
    enable_item_ranker: bool = True
    enable_state_extractor: bool = True
    tool_timeout_seconds: float = 10.0


@dataclass
class PlannerConfig:
    """Configuration for planner node."""
    
    timeout_seconds: float = 60.0
    max_retries: int = 1
    enable_confidence_threshold: bool = True
    confidence_threshold: float = 0.5
    require_solution_tag: bool = True


@dataclass
class PromptConfig:
    """Configuration for prompt customization."""
    
    base_prompt_modifier: str = ""


@dataclass
class AgentConfig:
    """Complete agent configuration."""
    
    executor: ExecutorConfig = field(default_factory=ExecutorConfig)
    control_plane: ControlPlaneConfig = field(default_factory=ControlPlaneConfig)
    historical_graph: HistoricalGraphConfig = field(default_factory=HistoricalGraphConfig)
    logger: LoggerConfig = field(default_factory=LoggerConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)


class ConfigManager:
    """Manages agent framework configuration.
    
    Handles loading, validation, and access to configuration.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize config manager.
        
        Args:
            config_path: Path to config JSON file. If None, uses defaults.
        """
        self.config_path = config_path
        self.config = AgentConfig()
        
        if config_path and os.path.exists(config_path):
            self.load_config(config_path)
        else:
            print("Using default configuration")
    
    def load_config(self, filepath: str) -> bool:
        """Load configuration from JSON file.
        
        Args:
            filepath: Path to JSON config file
            
        Returns:
            True if successful
        """
        try:
            with open(filepath, "r") as f:
                config_dict = json.load(f)
            
            self._update_from_dict(config_dict)
            print(f"✓ Configuration loaded from {filepath}")
            self.config_path = filepath
            return True
        except Exception as e:
            print(f"Error loading config: {e}")
            return False
    
    def _update_from_dict(self, config_dict: Dict[str, Any]) -> None:
        """Update configuration from dictionary.
        
        Args:
            config_dict: Dictionary with config structure
        """
        if "executor" in config_dict:
            self.config.executor = ExecutorConfig(**config_dict["executor"])
        
        if "control_plane" in config_dict:
            self.config.control_plane = ControlPlaneConfig(**config_dict["control_plane"])
        
        if "historical_graph" in config_dict:
            self.config.historical_graph = HistoricalGraphConfig(**config_dict["historical_graph"])
        
        if "logger" in config_dict:
            self.config.logger = LoggerConfig(**config_dict["logger"])
        
        if "tools" in config_dict:
            self.config.tools = ToolsConfig(**config_dict["tools"])
        
        if "planner" in config_dict:
            self.config.planner = PlannerConfig(**config_dict["planner"])
        
        if "prompt" in config_dict:
            self.config.prompt = PromptConfig(**config_dict["prompt"])
    
    def save_config(self, filepath: str) -> bool:
        """Save current configuration to JSON file.
        
        Args:
            filepath: Where to save config
            
        Returns:
            True if successful
        """
        try:
            config_dict = {
                "executor": asdict(self.config.executor),
                "control_plane": asdict(self.config.control_plane),
                "historical_graph": asdict(self.config.historical_graph),
                "logger": asdict(self.config.logger),
                "tools": asdict(self.config.tools),
                "planner": asdict(self.config.planner),
                "prompt": asdict(self.config.prompt),
            }
            
            os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
            
            with open(filepath, "w") as f:
                json.dump(config_dict, f, indent=2)
            
            print(f"✓ Configuration saved to {filepath}")
            return True
        except Exception as e:
            print(f"Error saving config: {e}")
            return False
    
    def get_config(self) -> AgentConfig:
        """Get full configuration object.
        
        Returns:
            AgentConfig instance
        """
        return self.config
    
    def to_dict(self) -> Dict[str, Any]:
        """Export configuration as dictionary.
        
        Returns:
            Dictionary representation
        """
        return {
            "executor": asdict(self.config.executor),
            "control_plane": asdict(self.config.control_plane),
            "historical_graph": asdict(self.config.historical_graph),
            "logger": asdict(self.config.logger),
            "tools": asdict(self.config.tools),
            "planner": asdict(self.config.planner),
            "prompt": asdict(self.config.prompt),
        }
    
    def get_config_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary (alias for to_dict).
        
        Returns:
            Dictionary representation
        """
        return self.to_dict()
    
    def to_json(self, pretty: bool = True) -> str:
        """Export configuration as JSON string.
        
        Args:
            pretty: Whether to pretty-print
            
        Returns:
            JSON string
        """
        return json.dumps(self.to_dict(), indent=2 if pretty else None)
    
    def set_executor_config(self, **kwargs) -> None:
        """Update executor configuration.
        
        Args:
            **kwargs: Configuration parameters
        """
        for key, value in kwargs.items():
            if hasattr(self.config.executor, key):
                setattr(self.config.executor, key, value)
    
    def set_control_plane_config(self, **kwargs) -> None:
        """Update control plane configuration.
        
        Args:
            **kwargs: Configuration parameters
        """
        for key, value in kwargs.items():
            if hasattr(self.config.control_plane, key):
                setattr(self.config.control_plane, key, value)
    
    def set_historical_graph_config(self, **kwargs) -> None:
        """Update historical graph configuration.
        
        Args:
            **kwargs: Configuration parameters
        """
        for key, value in kwargs.items():
            if hasattr(self.config.historical_graph, key):
                setattr(self.config.historical_graph, key, value)
    
    def set_logger_config(self, **kwargs) -> None:
        """Update logger configuration.
        
        Args:
            **kwargs: Configuration parameters
        """
        for key, value in kwargs.items():
            if hasattr(self.config.logger, key):
                setattr(self.config.logger, key, value)
    
    def set_tools_config(self, **kwargs) -> None:
        """Update tools configuration.
        
        Args:
            **kwargs: Configuration parameters
        """
        for key, value in kwargs.items():
            if hasattr(self.config.tools, key):
                setattr(self.config.tools, key, value)
    
    def set_planner_config(self, **kwargs) -> None:
        """Update planner configuration.
        
        Args:
            **kwargs: Configuration parameters
        """
        for key, value in kwargs.items():
            if hasattr(self.config.planner, key):
                setattr(self.config.planner, key, value)

    def set_prompt_config(self, **kwargs) -> None:
        """Update prompt configuration.
        
        Args:
            **kwargs: Configuration parameters
        """
        for key, value in kwargs.items():
            if hasattr(self.config.prompt, key):
                setattr(self.config.prompt, key, value)
    
    def validate(self) -> List[str]:
        """Validate configuration for consistency.
        
        Returns:
            List of validation errors (empty if valid)
        """
        errors = []
        
        # Executor validation
        if self.config.executor.max_retries < 0:
            errors.append("executor.max_retries must be >= 0")
        if self.config.executor.timeout_seconds <= 0:
            errors.append("executor.timeout_seconds must be > 0")
        
        # Control plane validation
        if self.config.control_plane.max_iterations <= 0:
            errors.append("control_plane.max_iterations must be > 0")
        if self.config.control_plane.max_retries_per_node < 0:
            errors.append("control_plane.max_retries_per_node must be >= 0")
        if not self.config.control_plane.retryable_node_types:
            errors.append("control_plane.retryable_node_types must not be empty")
        if self.config.control_plane.max_consecutive_failures <= 0:
            errors.append("control_plane.max_consecutive_failures must be > 0")
        
        # Logger validation
        valid_levels = {"debug", "info", "warning", "error"}
        if self.config.logger.log_level not in valid_levels:
            errors.append(f"logger.log_level must be one of {valid_levels}")
        
        valid_formats = {"json", "console", "compact"}
        if self.config.logger.log_format not in valid_formats:
            errors.append(f"logger.log_format must be one of {valid_formats}")
        
        # Tools validation
        if self.config.tools.tool_timeout_seconds <= 0:
            errors.append("tools.tool_timeout_seconds must be > 0")
        
        # Planner validation
        if self.config.planner.timeout_seconds <= 0:
            errors.append("planner.timeout_seconds must be > 0")
        if self.config.planner.max_retries < 0:
            errors.append("planner.max_retries must be >= 0")
        if not 0 <= self.config.planner.confidence_threshold <= 1:
            errors.append("planner.confidence_threshold must be between 0 and 1")
        
        return errors


# Global configuration instance
_global_config: Optional[ConfigManager] = None


def get_config(config_path: Optional[str] = None) -> ConfigManager:
    """Get or create global config manager.
    
    Args:
        config_path: Path to config JSON (used on first call only)
        
    Returns:
        ConfigManager instance
    """
    global _global_config
    
    if _global_config is None:
        _global_config = ConfigManager(config_path)
    
    return _global_config


def reset_config() -> None:
    """Reset global config (useful for testing)."""
    global _global_config
    _global_config = None


def create_default_config_file(filepath: str) -> bool:
    """Create a default configuration file.
    
    Args:
        filepath: Where to save the default config
        
    Returns:
        True if successful
    """
    try:
        config = ConfigManager()
        return config.save_config(filepath)
    except Exception as e:
        print(f"Error creating default config: {e}")
        return False
