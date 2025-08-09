"""Main agent orchestrator implementing ReAct pattern."""

import asyncio
import time
import json
from typing import Dict, Any, List, Optional, AsyncGenerator
from dataclasses import dataclass
from datetime import datetime

from ..models.base import ModelRequest, ModelResponse
from ..models.ollama_adapter import OllamaAdapter
from ..retrieval.hybrid_retriever import HybridRetriever
from ..memory.hierarchical_memory import HierarchicalMemoryManager
from ..memory.base import MemoryEntry, MemoryType, MemoryQuery
from ..tools.router import ToolRouter
from ..tools.base import ToolRequest, ToolResult
from ..config import get_config
from ..utils.logging import get_logger
from ..utils.text_processing import calculate_complexity_score, estimate_tokens, truncate_to_tokens
from ..utils.resource_monitor import get_resource_monitor
from ..performance.semantic_cache import get_semantic_cache
from ..performance.token_budget import get_budget_manager
from ..performance.predictive_prefetch import get_prefetcher
from ..performance.gpu_embeddings import get_gpu_embedder

logger = get_logger(__name__)


@dataclass
class AgentResponse:
    """Response from the agent."""
    content: str
    tool_calls: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    execution_time: float


class CodingAgent:
    """Main coding agent with ReAct pattern and advanced context management."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        if config is None:
            self.config = get_config()
        else:
            self.config = config
        
        # Initialize components
        self.model_adapter = OllamaAdapter()
        self.retriever = HybridRetriever()
        self.memory_manager = HierarchicalMemoryManager()
        self.tool_router = ToolRouter()

        # Initialize performance components
        self.semantic_cache = get_semantic_cache()
        self.budget_manager = get_budget_manager()
        self.prefetcher = get_prefetcher()
        self.gpu_embedder = get_gpu_embedder()

        # Inject model adapter into components that need it
        self.memory_manager.set_model_adapter(self.model_adapter)
        self.tool_router.set_model_adapter(self.model_adapter)
        self.prefetcher.set_model_adapter(self.model_adapter)
        
        # Start resource monitoring
        self.resource_monitor = get_resource_monitor()
        if not self.resource_monitor.is_monitoring:
            self.resource_monitor.start_monitoring()
        
        # Session state
        self.session_id = None
        self.conversation_history = []
    
    async def initialize(self):
        """Initialize the agent and check all components."""
        logger.info("Initializing coding agent...")
        
        # Check model availability
        if not await self.model_adapter.is_available():
            raise RuntimeError("Ollama model not available. Please ensure Ollama is running.")
        
        # Get available models
        available_models = await self.model_adapter.list_models()
        logger.info(f"Available models: {available_models}")
        
        # Check retrieval system
        retrieval_stats = await self.retriever.get_stats()
        logger.info(f"Retrieval system stats: {retrieval_stats}")
        
        # Check memory system
        memory_stats = await self.memory_manager.get_stats()
        logger.info(f"Memory system stats: {memory_stats}")
        
        # Check tools
        available_tools = self.tool_router.get_available_tools()
        logger.info(f"Available tools: {list(available_tools.keys())}")
        
        logger.info("Agent initialization complete")
    
    async def process_request(self, user_input: str,
                            context: Optional[Dict[str, Any]] = None) -> AgentResponse:
        """Process a user request using ReAct pattern with performance optimizations."""
        start_time = time.time()

        try:
            # Check semantic cache first
            cached_response = self.semantic_cache.get(user_input)
            if cached_response:
                logger.info("Returning cached response")
                return AgentResponse(
                    content=cached_response,
                    tool_calls=[],
                    metadata={"cached": True, "source": "semantic_cache"},
                    execution_time=time.time() - start_time
                )

            # Calculate query complexity for model selection
            complexity = calculate_complexity_score(user_input)

            # Select optimal model based on complexity and resources
            await self.model_adapter.select_optimal_model(complexity)

            # Calculate token budget
            budget = self.budget_manager.calculate_budget(
                user_input,
                max_tokens=self.config.max_tokens
            )

            # Store user message in memory
            await self._add_to_memory(user_input, MemoryType.USER_MESSAGE)

            # Build context for the request with budget constraints
            agent_context = await self._build_context(user_input, context, budget)

            # Start predictive prefetching
            predictions = await self.prefetcher.predict_next_actions({
                "current_query": user_input,
                "query_type": self._classify_query_type(user_input),
                "complexity": complexity
            })

            # Prefetch predicted actions in background
            asyncio.create_task(self._prefetch_predictions(predictions))

            # Execute ReAct loop
            response = await self._react_loop(user_input, agent_context, budget)

            # Cache the response
            self.semantic_cache.put(user_input, response.content, {
                "complexity": complexity,
                "execution_time": response.execution_time
            })

            # Store assistant response in memory
            await self._add_to_memory(response.content, MemoryType.ASSISTANT_MESSAGE)

            return response
            
        except Exception as e:
            logger.error(f"Request processing failed: {e}")
            return AgentResponse(
                content=f"I encountered an error: {str(e)}",
                tool_calls=[],
                metadata={"error": str(e)},
                execution_time=time.time() - start_time
            )
    
    async def stream_response(self, user_input: str, 
                            context: Optional[Dict[str, Any]] = None) -> AsyncGenerator[str, None]:
        """Stream response for real-time interaction."""
        try:
            # Calculate complexity and select model
            complexity = calculate_complexity_score(user_input)
            await self.model_adapter.select_optimal_model(complexity)
            
            # Build context
            agent_context = await self._build_context(user_input, context)
            
            # Stream the response
            async for chunk in self._stream_react_loop(user_input, agent_context):
                yield chunk
                
        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            yield f"Error: {str(e)}"
    
    def _classify_query_type(self, query: str) -> str:
        """Classify query type for optimization."""
        query_lower = query.lower()

        if any(keyword in query_lower for keyword in ["create", "generate", "write", "implement"]):
            return "generation"
        elif any(keyword in query_lower for keyword in ["analyze", "explain", "review", "understand"]):
            return "analysis"
        elif any(keyword in query_lower for keyword in ["debug", "fix", "error", "issue"]):
            return "debugging"
        elif any(keyword in query_lower for keyword in ["read", "show", "list", "find"]):
            return "retrieval"
        else:
            return "general"

    async def _prefetch_predictions(self, predictions):
        """Prefetch predicted actions in background."""
        for prediction in predictions:
            try:
                await self.prefetcher.prefetch_action(prediction)
            except Exception as e:
                logger.warning(f"Prefetch failed for {prediction.action_name}: {e}")

    async def _build_context(self, user_input: str,
                           additional_context: Optional[Dict[str, Any]] = None,
                           budget: Optional[Any] = None) -> Dict[str, Any]:
        """Build comprehensive context for the request."""
        context = {
            "user_query": user_input,
            "timestamp": datetime.now().isoformat(),
            "session_id": self.session_id
        }
        
        # Add additional context if provided
        if additional_context:
            context.update(additional_context)
        
        # Retrieve relevant information with budget constraints
        retrieval_limit = 5
        if budget:
            # Adjust retrieval based on available context tokens
            max_docs = max(1, budget.context_tokens // 200)  # ~200 tokens per doc
            retrieval_limit = min(retrieval_limit, max_docs)

        retrieval_result = await self.retriever.search(user_input, limit=retrieval_limit)

        # Truncate documents to fit budget
        retrieved_docs = []
        used_tokens = 0
        for doc in retrieval_result.documents:
            if budget and used_tokens >= budget.context_tokens:
                break

            doc_content = doc.content
            if budget:
                remaining_tokens = budget.context_tokens - used_tokens
                doc_content = self.budget_manager.truncate_content_to_budget(
                    doc_content, remaining_tokens
                )

            retrieved_docs.append({
                "content": doc_content,
                "metadata": doc.metadata,
                "score": doc.score
            })
            used_tokens += estimate_tokens(doc_content)

        context["retrieved_documents"] = retrieved_docs
        
        # Get relevant memories
        memory_query = MemoryQuery(query=user_input, limit=5)
        memory_result = await self.memory_manager.query_memories(memory_query)
        context["relevant_memories"] = [
            {"content": mem.content, "type": mem.memory_type.value, "importance": mem.importance}
            for mem in memory_result.entries
        ]
        
        # Get recent conversation history
        recent_memories = await self.memory_manager.get_recent_memories(limit=3)
        context["recent_conversation"] = [
            {"content": mem.content, "type": mem.memory_type.value}
            for mem in recent_memories
        ]
        
        # Add system information
        context["system_info"] = {
            "available_tools": list(self.tool_router.get_available_tools().keys()),
            "resource_stats": self.resource_monitor.get_stats(),
            "model_info": {
                "current_model": self.model_adapter.current_model,
                "complexity_score": calculate_complexity_score(user_input)
            }
        }
        
        return context
    
    async def _react_loop(self, user_input: str, context: Dict[str, Any],
                         budget: Optional[Any] = None) -> AgentResponse:
        """Execute ReAct (Reasoning and Acting) loop."""
        max_iterations = 5
        tool_calls = []
        reasoning_steps = []
        
        for iteration in range(max_iterations):
            # Reasoning step
            reasoning_prompt = self._build_reasoning_prompt(
                user_input, context, tool_calls, reasoning_steps, iteration
            )
            
            # Use budget-aware token allocation
            reasoning_tokens = 512  # Default reasoning tokens
            if budget:
                reasoning_tokens = min(reasoning_tokens, budget.response_tokens // 2)

            reasoning_request = ModelRequest(
                prompt=reasoning_prompt,
                max_tokens=reasoning_tokens,
                temperature=0.1
            )
            
            reasoning_response = await self.model_adapter.generate(reasoning_request)
            reasoning_steps.append(reasoning_response.content)
            
            # Parse reasoning to determine next action
            action = self._parse_action(reasoning_response.content)
            
            if action["type"] == "final_answer":
                # Agent has determined it can provide a final answer
                final_prompt = self._build_final_answer_prompt(
                    user_input, context, tool_calls, reasoning_steps
                )
                
                # Use remaining budget for final response
                final_tokens = 2048
                if budget:
                    final_tokens = budget.response_tokens

                final_request = ModelRequest(
                    prompt=final_prompt,
                    max_tokens=final_tokens,
                    temperature=0.1
                )
                
                final_response = await self.model_adapter.generate(final_request)
                
                return AgentResponse(
                    content=final_response.content,
                    tool_calls=tool_calls,
                    metadata={
                        "iterations": iteration + 1,
                        "reasoning_steps": reasoning_steps,
                        "model_used": self.model_adapter.current_model
                    },
                    execution_time=0.0  # Will be set by caller
                )
            
            elif action["type"] == "tool_call":
                # Check if tool was prefetched
                prefetch_hit = self.prefetcher.check_prefetch_hit("tool", action["tool"])

                # Record action for learning
                self.prefetcher.record_action("tool", action["tool"], {
                    "query_type": self._classify_query_type(user_input),
                    "iteration": iteration
                })

                # Execute tool call
                tool_request = ToolRequest(
                    tool_name=action["tool"],
                    action=action["action"],
                    parameters=action["parameters"]
                )

                tool_result = await self.tool_router.execute_tool(tool_request)
                
                # Store tool call and result
                tool_call_record = {
                    "iteration": iteration,
                    "request": {
                        "tool": action["tool"],
                        "action": action["action"],
                        "parameters": action["parameters"]
                    },
                    "result": {
                        "success": tool_result.success,
                        "output": tool_result.output,
                        "error": tool_result.error
                    }
                }
                tool_calls.append(tool_call_record)
                
                # Add tool execution to memory
                await self._add_to_memory(
                    f"Tool: {action['tool']}.{action['action']} - {tool_result.output}",
                    MemoryType.TOOL_RESULT
                )
                
                # Update context with tool result
                context["last_tool_result"] = tool_call_record
            
            else:
                # Invalid action, provide final answer
                break
        
        # If we've exhausted iterations, provide best answer
        final_prompt = self._build_final_answer_prompt(
            user_input, context, tool_calls, reasoning_steps
        )
        
        final_request = ModelRequest(
            prompt=final_prompt,
            max_tokens=2048,
            temperature=0.1
        )
        
        final_response = await self.model_adapter.generate(final_request)
        
        return AgentResponse(
            content=final_response.content,
            tool_calls=tool_calls,
            metadata={
                "iterations": max_iterations,
                "reasoning_steps": reasoning_steps,
                "model_used": self.model_adapter.current_model,
                "max_iterations_reached": True
            },
            execution_time=0.0
        )
    
    async def _stream_react_loop(self, user_input: str, 
                               context: Dict[str, Any]) -> AsyncGenerator[str, None]:
        """Stream the ReAct loop execution."""
        # For streaming, we'll use a simplified approach
        # Build a comprehensive prompt and stream the response
        
        prompt = self._build_comprehensive_prompt(user_input, context)
        
        request = ModelRequest(
            prompt=prompt,
            max_tokens=2048,
            temperature=0.1,
            stream=True
        )
        
        async for chunk in self.model_adapter.stream_generate(request):
            yield chunk
    
    def _build_reasoning_prompt(self, user_input: str, context: Dict[str, Any],
                              tool_calls: List[Dict], reasoning_steps: List[str],
                              iteration: int) -> str:
        """Build prompt for reasoning step."""
        
        # Build context summary
        context_summary = self._summarize_context(context)
        
        # Build tool call history
        tool_history = ""
        if tool_calls:
            tool_history = "\n\nPrevious tool calls:\n"
            for call in tool_calls[-3:]:  # Last 3 calls
                tool_history += f"- {call['request']['tool']}.{call['request']['action']}: "
                tool_history += f"{'Success' if call['result']['success'] else 'Failed'}\n"
        
        # Build reasoning history
        reasoning_history = ""
        if reasoning_steps:
            reasoning_history = "\n\nPrevious reasoning:\n"
            for i, step in enumerate(reasoning_steps[-2:]):  # Last 2 steps
                reasoning_history += f"Step {i+1}: {step[:200]}...\n"
        
        prompt = f"""You are a helpful coding assistant. Analyze the user's request and determine the next action.

User Request: {user_input}

Context: {context_summary}
{tool_history}
{reasoning_history}

Available Tools:
- file_operations: read_file, write_file, list_directory, etc.
- shell_commands: execute, execute_with_diagnosis, etc.

Think step by step about what you need to do. Then choose ONE of these actions:

1. TOOL_CALL: If you need to use a tool
   Format: TOOL_CALL: tool_name.action_name(parameters)
   Example: TOOL_CALL: file_operations.read_file({{"path": "src/main.py"}})

2. FINAL_ANSWER: If you have enough information to answer
   Format: FINAL_ANSWER: [your response]

Reasoning (iteration {iteration + 1}):"""
        
        return prompt
    
    def _build_final_answer_prompt(self, user_input: str, context: Dict[str, Any],
                                 tool_calls: List[Dict], reasoning_steps: List[str]) -> str:
        """Build prompt for final answer."""
        
        context_summary = self._summarize_context(context)
        
        # Summarize tool results
        tool_summary = ""
        if tool_calls:
            tool_summary = "\n\nTool execution results:\n"
            for call in tool_calls:
                tool_summary += f"- {call['request']['tool']}.{call['request']['action']}: "
                if call['result']['success']:
                    tool_summary += f"Success - {call['result']['output'][:200]}...\n"
                else:
                    tool_summary += f"Failed - {call['result']['error']}\n"
        
        prompt = f"""Based on your analysis and tool executions, provide a comprehensive answer to the user's request.

User Request: {user_input}

Context: {context_summary}
{tool_summary}

Provide a helpful, detailed response that addresses the user's request. If you made any changes to files or executed commands, summarize what was done. If there were any errors, explain them and suggest solutions.

Response:"""
        
        return prompt
    
    def _build_comprehensive_prompt(self, user_input: str, context: Dict[str, Any]) -> str:
        """Build a comprehensive prompt for streaming responses."""
        
        context_summary = self._summarize_context(context)
        
        prompt = f"""You are an expert coding assistant. Help the user with their request using the available context and tools.

User Request: {user_input}

Context: {context_summary}

Available Tools:
- file_operations: For reading, writing, and managing files
- shell_commands: For executing system commands

Provide a helpful response. If you need to use tools, explain what you're doing and why. Format any code clearly and provide explanations.

Response:"""
        
        return prompt
    
    def _summarize_context(self, context: Dict[str, Any]) -> str:
        """Summarize context for prompts."""
        summary_parts = []
        
        # Add retrieved documents
        if context.get("retrieved_documents"):
            summary_parts.append(f"Found {len(context['retrieved_documents'])} relevant documents")
        
        # Add recent conversation
        if context.get("recent_conversation"):
            summary_parts.append("Recent conversation context available")
        
        # Add system info
        if context.get("system_info"):
            tools = context["system_info"].get("available_tools", [])
            summary_parts.append(f"Available tools: {', '.join(tools)}")
        
        return "; ".join(summary_parts) if summary_parts else "No additional context"
    
    def _parse_action(self, reasoning_text: str) -> Dict[str, Any]:
        """Parse action from reasoning text."""
        text = reasoning_text.strip().upper()
        
        if "TOOL_CALL:" in text:
            # Extract tool call
            try:
                tool_line = [line for line in text.split('\n') if 'TOOL_CALL:' in line][0]
                tool_part = tool_line.split('TOOL_CALL:')[1].strip()
                
                # Parse tool.action(parameters)
                if '(' in tool_part and ')' in tool_part:
                    tool_action = tool_part.split('(')[0]
                    params_str = tool_part.split('(')[1].split(')')[0]
                    
                    tool_name, action = tool_action.split('.')
                    
                    # Parse parameters (simplified JSON parsing)
                    try:
                        parameters = json.loads(params_str)
                    except:
                        parameters = {}
                    
                    return {
                        "type": "tool_call",
                        "tool": tool_name.strip(),
                        "action": action.strip(),
                        "parameters": parameters
                    }
            except:
                pass
        
        if "FINAL_ANSWER:" in text:
            return {"type": "final_answer"}
        
        # Default to final answer if unclear
        return {"type": "final_answer"}
    
    async def _add_to_memory(self, content: str, memory_type: MemoryType):
        """Add content to memory."""
        memory_entry = MemoryEntry(
            id="",  # Will be generated
            content=content,
            memory_type=memory_type,
            timestamp=datetime.now(),
            metadata={"session_id": self.session_id}
        )
        
        await self.memory_manager.add_memory(memory_entry)
    
    async def index_repository(self, repo_path: str) -> Dict[str, Any]:
        """Index a repository for retrieval."""
        # This would implement repository indexing
        # For now, return a placeholder
        return {"status": "Repository indexing not yet implemented"}
    
    async def get_agent_stats(self) -> Dict[str, Any]:
        """Get comprehensive agent statistics."""
        return {
            "model_stats": {
                "current_model": self.model_adapter.current_model,
                "available_models": await self.model_adapter.list_models()
            },
            "retrieval_stats": await self.retriever.get_stats(),
            "memory_stats": await self.memory_manager.get_stats(),
            "tool_stats": self.tool_router.get_execution_stats(),
            "resource_stats": self.resource_monitor.get_stats(),
            "performance_stats": {
                "semantic_cache": self.semantic_cache.get_stats(),
                "predictive_prefetch": self.prefetcher.get_stats(),
                "gpu_embeddings": self.gpu_embedder.get_performance_stats()
            }
        }
    
    async def cleanup(self):
        """Cleanup agent resources."""
        await self.model_adapter.close()
        self.resource_monitor.stop_monitoring()

        # Save semantic cache to disk
        if self.config.performance.semantic_cache.save_to_disk:
            cache_file = self.config.performance.semantic_cache.cache_file
            self.semantic_cache.save_to_disk(cache_file)

        # Cleanup GPU resources
        self.gpu_embedder.cleanup()

        logger.info("Agent cleanup complete")
