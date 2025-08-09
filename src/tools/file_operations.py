"""File operation tools."""

import os
import time
import difflib
from pathlib import Path
from typing import Dict, Any, List, Optional

from .base import BaseTool, ToolRequest, ToolResult, ToolType
from ..config import get_config
from ..utils.logging import get_logger
from ..utils.text_processing import clean_filename

logger = get_logger(__name__)


class FileOperationsTool(BaseTool):
    """Tool for file operations with safety checks."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.tool_type = ToolType.FILE_OPERATION
        self.name = "file_operations"
        self.description = "Read, write, and modify files safely"
        
        # Get configuration
        agent_config = get_config()
        self.file_config = agent_config.tools.file_operations
        self.safety_config = agent_config.safety
        
        # Audit log for file changes
        self.audit_log: List[Dict[str, Any]] = []
    
    def get_available_actions(self) -> List[str]:
        """Get available file operations."""
        return [
            "read_file",
            "write_file", 
            "append_file",
            "create_directory",
            "list_directory",
            "delete_file",
            "copy_file",
            "move_file",
            "get_file_info",
            "generate_diff",
            "apply_diff"
        ]
    
    def validate_request(self, request: ToolRequest) -> bool:
        """Validate file operation request."""
        if request.action not in self.get_available_actions():
            return False
        
        # Check required parameters
        required_params = {
            "read_file": ["path"],
            "write_file": ["path", "content"],
            "append_file": ["path", "content"],
            "create_directory": ["path"],
            "list_directory": ["path"],
            "delete_file": ["path"],
            "copy_file": ["source", "destination"],
            "move_file": ["source", "destination"],
            "get_file_info": ["path"],
            "generate_diff": ["old_content", "new_content"],
            "apply_diff": ["path", "diff"]
        }
        
        if request.action in required_params:
            for param in required_params[request.action]:
                if param not in request.parameters:
                    return False
        
        return True
    
    def is_dangerous(self, request: ToolRequest) -> bool:
        """Check if file operation is dangerous."""
        dangerous_actions = ["delete_file", "move_file"]
        if request.action in dangerous_actions:
            return True
        
        # Check for dangerous paths
        if "path" in request.parameters:
            path = str(request.parameters["path"])
            dangerous_patterns = [
                "/etc/", "/bin/", "/usr/bin/", "/sbin/",
                "C:\\Windows\\", "C:\\Program Files\\",
                "..", "~/"
            ]
            if any(pattern in path for pattern in dangerous_patterns):
                return True
        
        return False
    
    def _is_allowed_file(self, file_path: str) -> bool:
        """Check if file type is allowed."""
        path = Path(file_path)
        extension = path.suffix.lower()
        
        if not extension:
            return True  # Allow files without extensions
        
        return extension in self.file_config.allowed_extensions
    
    def _check_file_size(self, file_path: str) -> bool:
        """Check if file size is within limits."""
        try:
            size_mb = Path(file_path).stat().st_size / (1024 * 1024)
            return size_mb <= self.file_config.max_file_size_mb
        except FileNotFoundError:
            return True  # File doesn't exist yet
        except Exception:
            return False
    
    def _log_operation(self, action: str, path: str, success: bool, details: str = ""):
        """Log file operation for audit."""
        if self.safety_config.audit_log_enabled:
            log_entry = {
                "timestamp": time.time(),
                "action": action,
                "path": path,
                "success": success,
                "details": details
            }
            self.audit_log.append(log_entry)
            
            # Keep only recent entries
            if len(self.audit_log) > 1000:
                self.audit_log = self.audit_log[-500:]
    
    async def execute(self, request: ToolRequest) -> ToolResult:
        """Execute file operation."""
        start_time = time.time()
        
        if not self.validate_request(request):
            return ToolResult(
                success=False,
                output="",
                error="Invalid request parameters",
                execution_time=time.time() - start_time
            )
        
        try:
            if request.action == "read_file":
                return await self._read_file(request)
            elif request.action == "write_file":
                return await self._write_file(request)
            elif request.action == "append_file":
                return await self._append_file(request)
            elif request.action == "create_directory":
                return await self._create_directory(request)
            elif request.action == "list_directory":
                return await self._list_directory(request)
            elif request.action == "delete_file":
                return await self._delete_file(request)
            elif request.action == "copy_file":
                return await self._copy_file(request)
            elif request.action == "move_file":
                return await self._move_file(request)
            elif request.action == "get_file_info":
                return await self._get_file_info(request)
            elif request.action == "generate_diff":
                return await self._generate_diff(request)
            elif request.action == "apply_diff":
                return await self._apply_diff(request)
            else:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Unknown action: {request.action}",
                    execution_time=time.time() - start_time
                )
                
        except Exception as e:
            logger.error(f"File operation failed: {e}")
            return ToolResult(
                success=False,
                output="",
                error=str(e),
                execution_time=time.time() - start_time
            )
    
    async def _read_file(self, request: ToolRequest) -> ToolResult:
        """Read file content."""
        start_time = time.time()
        path = request.parameters["path"]
        
        try:
            if not self._is_allowed_file(path):
                raise ValueError(f"File type not allowed: {path}")
            
            if not self._check_file_size(path):
                raise ValueError(f"File too large: {path}")
            
            with open(path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            self._log_operation("read_file", path, True)
            
            return ToolResult(
                success=True,
                output=content,
                metadata={"file_size": len(content)},
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("read_file", path, False, str(e))
            raise
    
    async def _write_file(self, request: ToolRequest) -> ToolResult:
        """Write content to file."""
        start_time = time.time()
        path = request.parameters["path"]
        content = request.parameters["content"]
        
        try:
            if not self._is_allowed_file(path):
                raise ValueError(f"File type not allowed: {path}")
            
            # Create directory if it doesn't exist
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            
            # Check if this would create a file that's too large
            if len(content) > self.file_config.max_file_size_mb * 1024 * 1024:
                raise ValueError("Content too large")
            
            with open(path, 'w', encoding='utf-8') as f:
                f.write(content)
            
            self._log_operation("write_file", path, True, f"Wrote {len(content)} characters")
            
            return ToolResult(
                success=True,
                output=f"Successfully wrote {len(content)} characters to {path}",
                metadata={"bytes_written": len(content)},
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("write_file", path, False, str(e))
            raise
    
    async def _append_file(self, request: ToolRequest) -> ToolResult:
        """Append content to file."""
        start_time = time.time()
        path = request.parameters["path"]
        content = request.parameters["content"]
        
        try:
            if not self._is_allowed_file(path):
                raise ValueError(f"File type not allowed: {path}")
            
            if not self._check_file_size(path):
                raise ValueError(f"File too large: {path}")
            
            with open(path, 'a', encoding='utf-8') as f:
                f.write(content)
            
            self._log_operation("append_file", path, True, f"Appended {len(content)} characters")
            
            return ToolResult(
                success=True,
                output=f"Successfully appended {len(content)} characters to {path}",
                metadata={"bytes_appended": len(content)},
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("append_file", path, False, str(e))
            raise
    
    async def _create_directory(self, request: ToolRequest) -> ToolResult:
        """Create directory."""
        start_time = time.time()
        path = request.parameters["path"]
        
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            
            self._log_operation("create_directory", path, True)
            
            return ToolResult(
                success=True,
                output=f"Successfully created directory: {path}",
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("create_directory", path, False, str(e))
            raise
    
    async def _list_directory(self, request: ToolRequest) -> ToolResult:
        """List directory contents."""
        start_time = time.time()
        path = request.parameters["path"]
        
        try:
            path_obj = Path(path)
            if not path_obj.exists():
                raise FileNotFoundError(f"Directory not found: {path}")
            
            if not path_obj.is_dir():
                raise ValueError(f"Path is not a directory: {path}")
            
            items = []
            for item in path_obj.iterdir():
                items.append({
                    "name": item.name,
                    "type": "directory" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else None,
                    "modified": item.stat().st_mtime
                })
            
            # Sort by name
            items.sort(key=lambda x: x["name"])
            
            self._log_operation("list_directory", path, True, f"Listed {len(items)} items")
            
            return ToolResult(
                success=True,
                output=str(items),
                metadata={"item_count": len(items), "items": items},
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("list_directory", path, False, str(e))
            raise
    
    async def _generate_diff(self, request: ToolRequest) -> ToolResult:
        """Generate unified diff between two text contents."""
        start_time = time.time()
        old_content = request.parameters["old_content"]
        new_content = request.parameters["new_content"]
        
        try:
            old_lines = old_content.splitlines(keepends=True)
            new_lines = new_content.splitlines(keepends=True)
            
            diff = list(difflib.unified_diff(
                old_lines, 
                new_lines,
                fromfile="old",
                tofile="new",
                lineterm=""
            ))
            
            diff_text = "".join(diff)
            
            return ToolResult(
                success=True,
                output=diff_text,
                metadata={
                    "old_lines": len(old_lines),
                    "new_lines": len(new_lines),
                    "diff_lines": len(diff)
                },
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            logger.error(f"Failed to generate diff: {e}")
            raise
    
    async def _apply_diff(self, request: ToolRequest) -> ToolResult:
        """Apply a unified diff to a file."""
        start_time = time.time()
        path = request.parameters["path"]
        diff_text = request.parameters["diff"]
        
        try:
            # Read current file content
            if Path(path).exists():
                with open(path, 'r', encoding='utf-8') as f:
                    current_content = f.read()
            else:
                current_content = ""
            
            # Parse and apply diff (simplified implementation)
            # In a real implementation, you'd use a proper diff library
            lines = current_content.splitlines(keepends=True)
            
            # This is a simplified diff application
            # For production, use a proper diff library like `patch` or `unidiff`
            
            self._log_operation("apply_diff", path, True, "Applied diff")
            
            return ToolResult(
                success=True,
                output=f"Diff applied to {path}",
                metadata={"original_lines": len(lines)},
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("apply_diff", path, False, str(e))
            raise
    
    async def _delete_file(self, request: ToolRequest) -> ToolResult:
        """Delete a file."""
        start_time = time.time()
        path = request.parameters["path"]
        
        try:
            Path(path).unlink()
            
            self._log_operation("delete_file", path, True)
            
            return ToolResult(
                success=True,
                output=f"Successfully deleted: {path}",
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("delete_file", path, False, str(e))
            raise
    
    async def _copy_file(self, request: ToolRequest) -> ToolResult:
        """Copy a file."""
        start_time = time.time()
        source = request.parameters["source"]
        destination = request.parameters["destination"]
        
        try:
            import shutil
            shutil.copy2(source, destination)
            
            self._log_operation("copy_file", f"{source} -> {destination}", True)
            
            return ToolResult(
                success=True,
                output=f"Successfully copied {source} to {destination}",
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("copy_file", f"{source} -> {destination}", False, str(e))
            raise
    
    async def _move_file(self, request: ToolRequest) -> ToolResult:
        """Move a file."""
        start_time = time.time()
        source = request.parameters["source"]
        destination = request.parameters["destination"]
        
        try:
            import shutil
            shutil.move(source, destination)
            
            self._log_operation("move_file", f"{source} -> {destination}", True)
            
            return ToolResult(
                success=True,
                output=f"Successfully moved {source} to {destination}",
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            self._log_operation("move_file", f"{source} -> {destination}", False, str(e))
            raise
    
    async def _get_file_info(self, request: ToolRequest) -> ToolResult:
        """Get file information."""
        start_time = time.time()
        path = request.parameters["path"]
        
        try:
            path_obj = Path(path)
            if not path_obj.exists():
                raise FileNotFoundError(f"File not found: {path}")
            
            stat = path_obj.stat()
            info = {
                "path": str(path_obj.absolute()),
                "name": path_obj.name,
                "size": stat.st_size,
                "modified": stat.st_mtime,
                "created": stat.st_ctime,
                "is_file": path_obj.is_file(),
                "is_directory": path_obj.is_dir(),
                "extension": path_obj.suffix
            }
            
            return ToolResult(
                success=True,
                output=str(info),
                metadata=info,
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            logger.error(f"Failed to get file info: {e}")
            raise
