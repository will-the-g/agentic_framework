"""State manager for persistent user state across sessions.

Handles loading and saving of UserState to disk with atomic writes.
"""

import os
import json
import fcntl
from typing import Optional, Dict, Any
from pathlib import Path

from agent_framework.state.user_state import UserState


class StateManager:
    """Manages persistent storage of user state.
    
    Features:
    - Atomic writes (write to temp, then rename)
    - File locking for concurrent access
    - JSON serialization
    - Automatic directory creation
    """
    
    def __init__(self, state_dir: str = "./user_states"):
        """Initialize state manager.
        
        Args:
            state_dir: Directory to store user state files
        """
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_state_path(self, user_id: str) -> Path:
        """Get file path for user state.
        
        Args:
            user_id: User identifier
            
        Returns:
            Path to state file
        """
        # Sanitize user_id for filename
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in user_id)
        return self.state_dir / f"{safe_id}.json"
    
    def load_state(self, user_id: str) -> UserState:
        """Load user state from disk.
        
        Args:
            user_id: User identifier
            
        Returns:
            UserState instance (creates new if doesn't exist)
        """
        state_path = self._get_state_path(user_id)
        
        if not state_path.exists():
            # Create new state
            return UserState(user_id=user_id)
        
        try:
            with open(state_path, 'r', encoding='utf-8') as f:
                # Lock file for reading
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                except (AttributeError, OSError):
                    # Windows doesn't support fcntl, skip locking
                    pass
                
                data = json.load(f)
                
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except (AttributeError, OSError):
                    pass
            
            return UserState.from_dict(data)
        
        except Exception as e:
            print(f"Error loading state for {user_id}: {e}")
            # Return new state on error
            return UserState(user_id=user_id)
    
    def save_state(self, state: UserState) -> bool:
        """Save user state to disk (atomic write).
        
        Args:
            state: UserState to save
            
        Returns:
            True if successful
        """
        state_path = self._get_state_path(state.user_id)
        temp_path = state_path.with_suffix('.tmp')
        
        try:
            # Write to temp file
            with open(temp_path, 'w', encoding='utf-8') as f:
                # Lock file for writing
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                except (AttributeError, OSError):
                    # Windows doesn't support fcntl, skip locking
                    pass
                
                json.dump(state.to_dict(), f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
                
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                except (AttributeError, OSError):
                    pass
            
            # Atomic rename
            temp_path.replace(state_path)
            return True
        
        except Exception as e:
            print(f"Error saving state for {state.user_id}: {e}")
            # Clean up temp file
            if temp_path.exists():
                temp_path.unlink()
            return False
    
    def delete_state(self, user_id: str) -> bool:
        """Delete user state.
        
        Args:
            user_id: User identifier
            
        Returns:
            True if successful
        """
        state_path = self._get_state_path(user_id)
        
        try:
            if state_path.exists():
                state_path.unlink()
            return True
        except Exception as e:
            print(f"Error deleting state for {user_id}: {e}")
            return False
    
    def list_users(self) -> list[str]:
        """List all users with saved state.
        
        Returns:
            List of user IDs
        """
        try:
            state_files = self.state_dir.glob("*.json")
            return [f.stem for f in state_files]
        except Exception as e:
            print(f"Error listing users: {e}")
            return []
    
    def export_state(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Export user state as dictionary.
        
        Args:
            user_id: User identifier
            
        Returns:
            State dictionary or None
        """
        try:
            state = self.load_state(user_id)
            return state.to_dict()
        except Exception as e:
            print(f"Error exporting state for {user_id}: {e}")
            return None
    
    def import_state(self, state_data: Dict[str, Any]) -> bool:
        """Import user state from dictionary.
        
        Args:
            state_data: State dictionary
            
        Returns:
            True if successful
        """
        try:
            state = UserState.from_dict(state_data)
            return self.save_state(state)
        except Exception as e:
            print(f"Error importing state: {e}")
            return False
