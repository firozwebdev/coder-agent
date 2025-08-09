"""Shell command execution with safety and self-healing."""

import asyncio
import time
import subprocess
import shlex
from typing import Dict, Any, List, Optional

from .base import BaseTool, ToolRequest, ToolResult, ToolType
from ..config import get_config
from ..utils.logging import get_logger

logger = get_logger(__name__)


class ShellCommandsTool(BaseTool):
    """Tool for executing shell commands with safety checks and self-healing."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.tool_type = ToolType.SHELL_COMMAND
        self.name = "shell_commands"
        self.description = "Execute shell commands safely with error diagnosis"
        
        # Get configuration
        agent_config = get_config()
        self.shell_config = agent_config.tools.shell_commands
        self.safety_config = agent_config.safety
        
        # Model adapter for error diagnosis (will be injected)
        self.model_adapter = None
    
    def set_model_adapter(self, model_adapter):
        """Set the model adapter for error diagnosis."""
        self.model_adapter = model_adapter
    
    def get_available_actions(self) -> List[str]:
        """Get available shell actions."""
        return [
            "execute",
            "execute_with_diagnosis",
            "check_command_safety",
            "get_command_help"
        ]
    
    def validate_request(self, request: ToolRequest) -> bool:
        """Validate shell command request."""
        if request.action not in self.get_available_actions():
            return False
        
        if request.action in ["execute", "execute_with_diagnosis"]:
            return "command" in request.parameters
        
        return True
    
    def is_dangerous(self, request: ToolRequest) -> bool:
        """Check if command is dangerous."""
        if "command" not in request.parameters:
            return False
        
        command = request.parameters["command"].lower().strip()
        
        # Check against dangerous command patterns
        for dangerous_pattern in self.safety_config.dangerous_commands:
            if dangerous_pattern.lower() in command:
                return True
        
        # Additional dangerous patterns
        dangerous_patterns = [
            "rm -rf /",
            "format c:",
            "del /s /q",
            "shutdown",
            "reboot",
            "halt",
            "poweroff",
            "mkfs",
            "fdisk",
            "dd if=",
            "chmod 777",
            "chown root",
            "sudo su",
            "su -",
            "passwd",
            "useradd",
            "userdel",
            "groupadd",
            "groupdel"
        ]
        
        return any(pattern in command for pattern in dangerous_patterns)
    
    async def execute(self, request: ToolRequest) -> ToolResult:
        """Execute shell command."""
        start_time = time.time()
        
        if not self.validate_request(request):
            return ToolResult(
                success=False,
                output="",
                error="Invalid request parameters",
                execution_time=time.time() - start_time
            )
        
        try:
            if request.action == "execute":
                return await self._execute_command(request)
            elif request.action == "execute_with_diagnosis":
                return await self._execute_with_diagnosis(request)
            elif request.action == "check_command_safety":
                return await self._check_command_safety(request)
            elif request.action == "get_command_help":
                return await self._get_command_help(request)
            else:
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Unknown action: {request.action}",
                    execution_time=time.time() - start_time
                )
                
        except Exception as e:
            logger.error(f"Shell command execution failed: {e}")
            return ToolResult(
                success=False,
                output="",
                error=str(e),
                execution_time=time.time() - start_time
            )
    
    async def _execute_command(self, request: ToolRequest) -> ToolResult:
        """Execute a shell command."""
        start_time = time.time()
        command = request.parameters["command"]
        working_dir = request.parameters.get("working_dir", ".")
        
        try:
            # Safety check
            if self.is_dangerous(request):
                raise ValueError(f"Dangerous command blocked: {command}")
            
            # Execute command
            process = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=working_dir
            )
            
            # Wait for completion with timeout
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=self.shell_config.timeout_seconds
                )
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
                raise TimeoutError(f"Command timed out after {self.shell_config.timeout_seconds} seconds")
            
            # Decode output
            stdout_text = stdout.decode('utf-8', errors='replace')
            stderr_text = stderr.decode('utf-8', errors='replace')
            
            # Limit output length
            max_lines = self.shell_config.max_output_lines
            if stdout_text.count('\n') > max_lines:
                lines = stdout_text.split('\n')
                stdout_text = '\n'.join(lines[:max_lines]) + f'\n... (truncated, {len(lines) - max_lines} more lines)'
            
            if stderr_text.count('\n') > max_lines:
                lines = stderr_text.split('\n')
                stderr_text = '\n'.join(lines[:max_lines]) + f'\n... (truncated, {len(lines) - max_lines} more lines)'
            
            success = process.returncode == 0
            output = stdout_text if success else stderr_text
            error = stderr_text if not success else None
            
            return ToolResult(
                success=success,
                output=output,
                error=error,
                metadata={
                    "return_code": process.returncode,
                    "command": command,
                    "working_dir": working_dir,
                    "stdout": stdout_text,
                    "stderr": stderr_text
                },
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            logger.error(f"Command execution failed: {e}")
            return ToolResult(
                success=False,
                output="",
                error=str(e),
                metadata={"command": command},
                execution_time=time.time() - start_time
            )
    
    async def _execute_with_diagnosis(self, request: ToolRequest) -> ToolResult:
        """Execute command with automatic error diagnosis."""
        # First, try normal execution
        result = await self._execute_command(request)
        
        # If it failed and we have a model adapter, try to diagnose
        if not result.success and self.model_adapter and result.error:
            try:
                diagnosis = await self._diagnose_error(
                    request.parameters["command"],
                    result.error
                )
                
                # Add diagnosis to result
                if result.metadata is None:
                    result.metadata = {}
                result.metadata["diagnosis"] = diagnosis
                
                # Update error message with diagnosis
                result.error = f"{result.error}\n\nDiagnosis: {diagnosis}"
                
            except Exception as e:
                logger.warning(f"Error diagnosis failed: {e}")
        
        return result
    
    async def _diagnose_error(self, command: str, error: str) -> str:
        """Diagnose command error using AI model."""
        if not self.model_adapter:
            return "Error diagnosis not available (no model adapter)"
        
        try:
            from ..models.base import ModelRequest
            
            prompt = f"""Command failed: {command}
Error: {error}

Analyze this error and suggest exactly one fix or explain why it failed.
Be concise and specific. Focus on the most likely cause and solution.

Analysis:"""
            
            request = ModelRequest(
                prompt=prompt,
                max_tokens=256,
                temperature=0.1
            )
            
            response = await self.model_adapter.generate(request)
            return response.content.strip()
            
        except Exception as e:
            logger.error(f"Error diagnosis failed: {e}")
            return f"Diagnosis failed: {str(e)}"
    
    async def _check_command_safety(self, request: ToolRequest) -> ToolResult:
        """Check if a command is safe to execute."""
        start_time = time.time()
        command = request.parameters["command"]
        
        try:
            is_dangerous = self.is_dangerous(request)
            
            safety_info = {
                "command": command,
                "is_dangerous": is_dangerous,
                "safety_level": "dangerous" if is_dangerous else "safe"
            }
            
            if is_dangerous:
                # Find which pattern matched
                command_lower = command.lower()
                matched_patterns = []
                
                for pattern in self.safety_config.dangerous_commands:
                    if pattern.lower() in command_lower:
                        matched_patterns.append(pattern)
                
                safety_info["matched_patterns"] = matched_patterns
            
            return ToolResult(
                success=True,
                output=f"Command safety: {safety_info['safety_level']}",
                metadata=safety_info,
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=str(e),
                execution_time=time.time() - start_time
            )
    
    async def _get_command_help(self, request: ToolRequest) -> ToolResult:
        """Get help for a command."""
        start_time = time.time()
        command = request.parameters["command"]
        
        try:
            # Try to get help using --help or man
            help_commands = [
                f"{command} --help",
                f"{command} -h",
                f"man {command}"
            ]
            
            help_output = ""
            for help_cmd in help_commands:
                try:
                    help_request = ToolRequest(
                        tool_name=self.name,
                        action="execute",
                        parameters={"command": help_cmd}
                    )
                    
                    help_result = await self._execute_command(help_request)
                    if help_result.success and help_result.output.strip():
                        help_output = help_result.output
                        break
                        
                except Exception:
                    continue
            
            if not help_output:
                help_output = f"No help available for command: {command}"
            
            return ToolResult(
                success=True,
                output=help_output,
                metadata={"command": command},
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            return ToolResult(
                success=False,
                output="",
                error=str(e),
                execution_time=time.time() - start_time
            )
