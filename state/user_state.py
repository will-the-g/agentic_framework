"""Structured user state for persistent, multi-turn agentic interactions.

This module provides structured memory management that goes beyond raw chat history,
enabling deterministic personalization across sessions.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional
from datetime import datetime
import json


@dataclass
class UserPreferences:
    """User preferences extracted from interactions."""
    
    # Domain-specific preferences (flexible structure)
    domain_prefs: Dict[str, Any] = field(default_factory=dict)
    
    # General interaction preferences
    verbosity_level: str = "normal"  # "concise", "normal", "detailed"
    preferred_output_format: str = "default"
    
    # Learned weights (0.0 to 1.0)
    feature_weights: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'UserPreferences':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class UserConstraints:
    """Hard and soft constraints extracted from user requirements."""
    
    # Hard constraints (must be satisfied)
    hard_constraints: List[Dict[str, Any]] = field(default_factory=list)
    
    # Soft constraints (preferences, ranked by priority)
    soft_constraints: List[Dict[str, Any]] = field(default_factory=list)
    
    # Recently rejected items (with reasons)
    rejections: List[Dict[str, Any]] = field(default_factory=list)
    
    # Recently accepted items (with reasons)
    acceptances: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'UserConstraints':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class InteractionHistory:
    """Summarized interaction history (not raw transcripts)."""
    
    # Key outcomes from past interactions
    outcomes: List[Dict[str, Any]] = field(default_factory=list)
    
    # Learned patterns
    patterns: Dict[str, Any] = field(default_factory=dict)
    
    # Session summaries (high-level only)
    session_summaries: List[Dict[str, Any]] = field(default_factory=list)
    
    # Total interaction count
    total_interactions: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'InteractionHistory':
        """Create from dictionary."""
        return cls(**data)


@dataclass
class UserState:
    """Complete user state for persistent, multi-turn interactions.
    
    This is the authoritative representation of what the system knows
    about a user. It persists across sessions and evolves through interactions.
    
    Design principles:
    - No raw chat transcripts (only extracted knowledge)
    - Structured, queryable data
    - Deterministic updates
    - Auditable changes
    """
    
    user_id: str
    preferences: UserPreferences = field(default_factory=UserPreferences)
    constraints: UserConstraints = field(default_factory=UserConstraints)
    history: InteractionHistory = field(default_factory=InteractionHistory)
    
    # Metadata
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    version: int = 1
    
    # Domain-specific context (flexible)
    domain_context: Dict[str, Any] = field(default_factory=dict)
    
    def update_preferences(self, updates: Dict[str, Any]) -> None:
        """Update user preferences (deterministic)."""
        for key, value in updates.items():
            if hasattr(self.preferences, key):
                setattr(self.preferences, key, value)
            elif key in ['domain_prefs', 'feature_weights']:
                getattr(self.preferences, key).update(value)
        self._mark_updated()
    
    def add_constraint(self, constraint: Dict[str, Any], is_hard: bool = True) -> None:
        """Add a new constraint."""
        if is_hard:
            self.constraints.hard_constraints.append(constraint)
        else:
            self.constraints.soft_constraints.append(constraint)
        self._mark_updated()
    
    def record_acceptance(self, item: Dict[str, Any], reason: str) -> None:
        """Record an accepted item."""
        self.constraints.acceptances.append({
            "item": item,
            "reason": reason,
            "timestamp": datetime.utcnow().isoformat()
        })
        # Keep only recent acceptances
        if len(self.constraints.acceptances) > 20:
            self.constraints.acceptances = self.constraints.acceptances[-20:]
        self._mark_updated()
    
    def record_rejection(self, item: Dict[str, Any], reason: str) -> None:
        """Record a rejected item."""
        self.constraints.rejections.append({
            "item": item,
            "reason": reason,
            "timestamp": datetime.utcnow().isoformat()
        })
        # Keep only recent rejections
        if len(self.constraints.rejections) > 20:
            self.constraints.rejections = self.constraints.rejections[-20:]
        self._mark_updated()
    
    def add_outcome(self, outcome: Dict[str, Any]) -> None:
        """Add an interaction outcome."""
        self.history.outcomes.append(outcome)
        # Keep only recent outcomes
        if len(self.history.outcomes) > 50:
            self.history.outcomes = self.history.outcomes[-50:]
        self._mark_updated()
    
    def add_session_summary(self, summary: Dict[str, Any]) -> None:
        """Add a session summary."""
        self.history.session_summaries.append(summary)
        # Keep only recent summaries
        if len(self.history.session_summaries) > 10:
            self.history.session_summaries = self.history.session_summaries[-10:]
        self._mark_updated()
    
    def increment_interaction_count(self) -> None:
        """Increment total interaction count."""
        self.history.total_interactions += 1
        self._mark_updated()
    
    def _mark_updated(self) -> None:
        """Mark state as updated."""
        self.updated_at = datetime.utcnow().isoformat()
        self.version += 1
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "user_id": self.user_id,
            "preferences": self.preferences.to_dict(),
            "constraints": self.constraints.to_dict(),
            "history": self.history.to_dict(),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "version": self.version,
            "domain_context": self.domain_context,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'UserState':
        """Create from dictionary."""
        return cls(
            user_id=data["user_id"],
            preferences=UserPreferences.from_dict(data.get("preferences", {})),
            constraints=UserConstraints.from_dict(data.get("constraints", {})),
            history=InteractionHistory.from_dict(data.get("history", {})),
            created_at=data.get("created_at", datetime.utcnow().isoformat()),
            updated_at=data.get("updated_at", datetime.utcnow().isoformat()),
            version=data.get("version", 1),
            domain_context=data.get("domain_context", {}),
        )
    
    def get_relevant_context(self, query: str = None) -> Dict[str, Any]:
        """Get relevant state context for current request.
        
        Args:
            query: Optional query for context filtering
            
        Returns:
            Filtered state context relevant to the query
        """
        # For now, return all context. Can be enhanced with semantic filtering.
        return {
            "preferences": self.preferences.to_dict(),
            "hard_constraints": self.constraints.hard_constraints,
            "soft_constraints": self.constraints.soft_constraints,
            "recent_rejections": self.constraints.rejections[-5:],
            "recent_acceptances": self.constraints.acceptances[-5:],
            "patterns": self.history.patterns,
            "interaction_count": self.history.total_interactions,
            "domain_context": self.domain_context,
        }
