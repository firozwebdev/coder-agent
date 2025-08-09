"""Base classes for tools."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum


class ToolType(Enum):
    """Types of tools."""
    FILE_OPERATION = "file_operation"
    GIT_OPERATION = "git_operation"
    SHELL_COMMAND = "shell_command"
    TEST_RUNNER = "test_runner"
    LINTER = "linter"
    FORMATTER = "formatter"
    SEARCH = "search"


@dataclass
class ToolRequest:
    """Request to execute a tool."""
    tool_name: str
    action: str
    parameters: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class ToolResult:
    """Result from tool execution."""
    success: bool
    output: str
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    execution_time: float = 0.0


class BaseTool(ABC):
    """Base class for all tools."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.tool_type: ToolType = ToolType.FILE_OPERATION
        self.name: str = "base_tool"
        self.description: str = "Base tool"
        self.enabled: bool = True
    
    @abstractmethod
    async def execute(self, request: ToolRequest) -> ToolResult:
        """Execute the tool with given request."""
        pass
    
    @abstractmethod
    def get_available_actions(self) -> List[str]:
        """Get list of available actions for this tool."""
        pass
    
    @abstractmethod
    def validate_request(self, request: ToolRequest) -> bool:
        """Validate if the request is valid for this tool."""
        pass
    
    def is_dangerous(self, request: ToolRequest) -> bool:
        """Check if the request is potentially dangerous."""
        return False
    
    def get_info(self) -> Dict[str, Any]:
        """Get tool information."""
        return {
            'name': self.name,
            'type': self.tool_type.value,
            'description': self.description,
            'enabled': self.enabled,
            'actions': self.get_available_actions()
        }
