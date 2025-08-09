"""Tool router for managing and executing tools."""

import asyncio
import time
from typing import Dict, Any, List, Optional, Type

from .base import BaseTool, ToolRequest, ToolResult
from .file_operations import FileOperationsTool
from .shell_commands import ShellCommandsTool
from ..config import get_config
from ..utils.logging import get_logger

logger = get_logger(__name__)


class ToolRouter:
    """Router for managing and executing tools safely."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if config is None:
            config = get_config().tools
        else:
            config = type('Config', (), config)()
        
        self.config = config
        self.safety_config = get_config().safety
        
        # Initialize tools
        self.tools: Dict[str, BaseTool] = {}
        self._initialize_tools()
        
        # Model adapter for AI-powered features (will be injected)
        self.model_adapter = None
        
        # Execution history for audit
        self.execution_history: List[Dict[str, Any]] = []
    
    def set_model_adapter(self, model_adapter):
        """Set the model adapter for AI-powered tool features."""
        self.model_adapter = model_adapter
        
        # Inject into tools that need it
        for tool in self.tools.values():
            if hasattr(tool, 'set_model_adapter'):
                tool.set_model_adapter(model_adapter)
    
    def _initialize_tools(self):
        """Initialize available tools based on configuration."""
        tool_classes = {
            "file_operations": FileOperationsTool,
            "shell_commands": ShellCommandsTool,
            # Add more tools here as they're implemented
        }
        
        for tool_name in self.config.enabled:
            if tool_name in tool_classes:
                try:
                    tool_class = tool_classes[tool_name]
                    tool_instance = tool_class()
                    self.tools[tool_name] = tool_instance
                    logger.info(f"Initialized tool: {tool_name}")
                except Exception as e:
                    logger.error(f"Failed to initialize tool {tool_name}: {e}")
            else:
                logger.warning(f"Unknown tool: {tool_name}")
    
    def get_available_tools(self) -> Dict[str, Dict[str, Any]]:
        """Get information about all available tools."""
        return {
            name: tool.get_info() 
            for name, tool in self.tools.items() 
            if tool.enabled
        }
    
    def get_tool_actions(self, tool_name: str) -> List[str]:
        """Get available actions for a specific tool."""
        if tool_name not in self.tools:
            return []
        
        return self.tools[tool_name].get_available_actions()
    
    async def execute_tool(self, request: ToolRequest) -> ToolResult:
        """Execute a tool request with safety checks."""
        start_time = time.time()
        
        # Log the request
        self._log_execution_start(request)
        
        try:
            # Validate tool exists
            if request.tool_name not in self.tools:
                result = ToolResult(
                    success=False,
                    output="",
                    error=f"Tool not found: {request.tool_name}",
                    execution_time=time.time() - start_time
                )
                self._log_execution_end(request, result)
                return result
            
            tool = self.tools[request.tool_name]
            
            # Check if tool is enabled
            if not tool.enabled:
                result = ToolResult(
                    success=False,
                    output="",
                    error=f"Tool disabled: {request.tool_name}",
                    execution_time=time.time() - start_time
                )
                self._log_execution_end(request, result)
                return result
            
            # Validate request
            if not tool.validate_request(request):
                result = ToolResult(
                    success=False,
                    output="",
                    error="Invalid request for tool",
                    execution_time=time.time() - start_time
                )
                self._log_execution_end(request, result)
                return result
            
            # Safety check
            if tool.is_dangerous(request):
                if self.safety_config.require_approval:
                    # In a real implementation, this would prompt for user approval
                    logger.warning(f"Dangerous operation requires approval: {request}")
                    result = ToolResult(
                        success=False,
                        output="",
                        error="Dangerous operation requires approval",
                        metadata={"requires_approval": True},
                        execution_time=time.time() - start_time
                    )
                    self._log_execution_end(request, result)
                    return result
            
            # Execute the tool
            result = await tool.execute(request)
            
            # Log the result
            self._log_execution_end(request, result)
            
            return result
            
        except Exception as e:
            logger.error(f"Tool execution failed: {e}")
            result = ToolResult(
                success=False,
                output="",
                error=f"Tool execution failed: {str(e)}",
                execution_time=time.time() - start_time
            )
            self._log_execution_end(request, result)
            return result
    
    async def execute_tool_sequence(self, requests: List[ToolRequest]) -> List[ToolResult]:
        """Execute a sequence of tool requests."""
        results = []
        
        for request in requests:
            result = await self.execute_tool(request)
            results.append(result)
            
            # Stop on first failure unless explicitly told to continue
            if not result.success and not request.metadata.get("continue_on_failure", False):
                logger.warning(f"Tool sequence stopped due to failure: {result.error}")
                break
        
        return results
    
    async def execute_parallel_tools(self, requests: List[ToolRequest]) -> List[ToolResult]:
        """Execute multiple tool requests in parallel."""
        tasks = [self.execute_tool(request) for request in requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Convert exceptions to ToolResult objects
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append(ToolResult(
                    success=False,
                    output="",
                    error=f"Parallel execution failed: {str(result)}",
                    metadata={"request_index": i}
                ))
            else:
                processed_results.append(result)
        
        return processed_results
    
    def _log_execution_start(self, request: ToolRequest):
        """Log the start of tool execution."""
        if self.safety_config.audit_log_enabled:
            log_entry = {
                "timestamp": time.time(),
                "event": "tool_execution_start",
                "tool_name": request.tool_name,
                "action": request.action,
                "parameters": request.parameters,
                "metadata": request.metadata
            }
            self.execution_history.append(log_entry)
            logger.info(f"Executing tool: {request.tool_name}.{request.action}")
    
    def _log_execution_end(self, request: ToolRequest, result: ToolResult):
        """Log the end of tool execution."""
        if self.safety_config.audit_log_enabled:
            log_entry = {
                "timestamp": time.time(),
                "event": "tool_execution_end",
                "tool_name": request.tool_name,
                "action": request.action,
                "success": result.success,
                "execution_time": result.execution_time,
                "error": result.error
            }
            self.execution_history.append(log_entry)
            
            # Keep only recent history
            if len(self.execution_history) > 1000:
                self.execution_history = self.execution_history[-500:]
            
            if result.success:
                logger.info(f"Tool execution completed: {request.tool_name}.{request.action}")
            else:
                logger.error(f"Tool execution failed: {request.tool_name}.{request.action} - {result.error}")
    
    async def suggest_next_tools(self, context: str) -> List[str]:
        """Suggest next tools based on current context using AI."""
        if not self.model_adapter:
            return []
        
        try:
            from ..models.base import ModelRequest
            
            available_tools = list(self.tools.keys())
            
            prompt = f"""Based on the current developer task context, suggest the 3 most likely next tools needed.

Available tools: {', '.join(available_tools)}

Current context: {context}

Respond with a JSON list of tool names in order of likelihood:"""
            
            request = ModelRequest(
                prompt=prompt,
                max_tokens=128,
                temperature=0.1
            )
            
            response = await self.model_adapter.generate(request)
            
            # Parse JSON response (simplified)
            import json
            try:
                suggestions = json.loads(response.content.strip())
                if isinstance(suggestions, list):
                    return [tool for tool in suggestions if tool in self.tools]
            except json.JSONDecodeError:
                pass
            
            return []
            
        except Exception as e:
            logger.error(f"Tool suggestion failed: {e}")
            return []
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """Get execution statistics."""
        if not self.execution_history:
            return {"total_executions": 0}
        
        # Count executions by tool
        tool_counts = {}
        success_counts = {}
        total_time = 0
        
        for entry in self.execution_history:
            if entry["event"] == "tool_execution_end":
                tool_name = entry["tool_name"]
                tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
                
                if entry["success"]:
                    success_counts[tool_name] = success_counts.get(tool_name, 0) + 1
                
                total_time += entry.get("execution_time", 0)
        
        return {
            "total_executions": len([e for e in self.execution_history if e["event"] == "tool_execution_end"]),
            "tool_usage_counts": tool_counts,
            "success_counts": success_counts,
            "total_execution_time": total_time,
            "average_execution_time": total_time / max(len(tool_counts), 1)
        }
    
    def clear_history(self):
        """Clear execution history."""
        self.execution_history.clear()
        logger.info("Tool execution history cleared")
