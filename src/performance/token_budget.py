"""Precise token budgeting and dynamic allocation system."""

from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass

from ..utils.text_processing import estimate_tokens
from ..utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class TokenBudget:
    """Token budget allocation."""
    total_budget: int
    system_tokens: int
    query_tokens: int
    context_tokens: int
    summary_tokens: int
    response_tokens: int
    remaining_tokens: int


class TokenBudgetManager:
    """Manages token allocation for optimal context usage."""
    
    def __init__(self, default_budget: int = 2048):
        self.default_budget = default_budget
        self.min_response_tokens = 256
        self.min_context_tokens = 512
        
        # Token allocation ratios (can be adjusted based on query type)
        self.allocation_ratios = {
            "system": 0.15,      # 15% for system instructions
            "context": 0.40,     # 40% for retrieved context
            "summary": 0.15,     # 15% for memory summaries
            "response": 0.30     # 30% for response generation
        }
    
    def calculate_budget(self, user_query: str, 
                        context_size: int = 0,
                        memory_size: int = 0,
                        max_tokens: Optional[int] = None) -> TokenBudget:
        """Calculate optimal token budget allocation."""
        
        # Determine total budget
        total_budget = max_tokens or self.default_budget
        
        # Calculate query tokens
        query_tokens = estimate_tokens(user_query)
        
        # Reserve tokens for system instructions (fixed)
        system_tokens = int(total_budget * self.allocation_ratios["system"])
        
        # Calculate remaining tokens after system and query
        remaining_after_fixed = total_budget - system_tokens - query_tokens
        
        if remaining_after_fixed < self.min_response_tokens:
            # Emergency mode: minimal allocation
            logger.warning(f"Very limited token budget: {total_budget}")
            return TokenBudget(
                total_budget=total_budget,
                system_tokens=system_tokens,
                query_tokens=query_tokens,
                context_tokens=0,
                summary_tokens=0,
                response_tokens=remaining_after_fixed,
                remaining_tokens=0
            )
        
        # Dynamic allocation based on available content
        context_ratio = self.allocation_ratios["context"]
        summary_ratio = self.allocation_ratios["summary"]
        response_ratio = self.allocation_ratios["response"]
        
        # Adjust ratios based on content availability
        if context_size == 0:
            # No context available, allocate more to response
            response_ratio += context_ratio
            context_ratio = 0
        
        if memory_size == 0:
            # No memory available, allocate more to context/response
            if context_size > 0:
                context_ratio += summary_ratio / 2
                response_ratio += summary_ratio / 2
            else:
                response_ratio += summary_ratio
            summary_ratio = 0
        
        # Calculate token allocations
        context_tokens = int(remaining_after_fixed * context_ratio)
        summary_tokens = int(remaining_after_fixed * summary_ratio)
        response_tokens = int(remaining_after_fixed * response_ratio)
        
        # Ensure minimum response tokens
        if response_tokens < self.min_response_tokens:
            deficit = self.min_response_tokens - response_tokens
            
            # Take from context first, then summary
            if context_tokens >= deficit:
                context_tokens -= deficit
                response_tokens = self.min_response_tokens
            elif context_tokens + summary_tokens >= deficit:
                summary_tokens -= (deficit - context_tokens)
                context_tokens = 0
                response_tokens = self.min_response_tokens
            else:
                # Not enough tokens available
                logger.warning("Cannot allocate minimum response tokens")
        
        # Calculate actual remaining tokens
        allocated = system_tokens + query_tokens + context_tokens + summary_tokens + response_tokens
        remaining = total_budget - allocated
        
        budget = TokenBudget(
            total_budget=total_budget,
            system_tokens=system_tokens,
            query_tokens=query_tokens,
            context_tokens=context_tokens,
            summary_tokens=summary_tokens,
            response_tokens=response_tokens,
            remaining_tokens=remaining
        )
        
        logger.debug(f"Token budget: {budget}")
        return budget
    
    def optimize_for_query_type(self, query: str) -> Dict[str, float]:
        """Optimize allocation ratios based on query type."""
        query_lower = query.lower()
        
        # Code generation queries need more response tokens
        if any(keyword in query_lower for keyword in ["create", "generate", "write", "implement"]):
            return {
                "system": 0.10,
                "context": 0.30,
                "summary": 0.10,
                "response": 0.50
            }
        
        # Analysis queries need more context tokens
        elif any(keyword in query_lower for keyword in ["analyze", "explain", "review", "understand"]):
            return {
                "system": 0.15,
                "context": 0.50,
                "summary": 0.20,
                "response": 0.15
            }
        
        # Debug queries need balanced allocation
        elif any(keyword in query_lower for keyword in ["debug", "fix", "error", "issue"]):
            return {
                "system": 0.15,
                "context": 0.35,
                "summary": 0.20,
                "response": 0.30
            }
        
        # Default allocation
        return self.allocation_ratios
    
    def truncate_content_to_budget(self, content: str, token_budget: int) -> str:
        """Truncate content to fit within token budget."""
        if token_budget <= 0:
            return ""
        
        estimated_tokens = estimate_tokens(content)
        
        if estimated_tokens <= token_budget:
            return content
        
        # Calculate truncation ratio
        ratio = token_budget / estimated_tokens
        target_chars = int(len(content) * ratio * 0.9)  # 10% safety margin
        
        # Try to truncate at sentence boundaries
        truncated = content[:target_chars]
        
        # Find last complete sentence
        last_period = truncated.rfind('.')
        last_newline = truncated.rfind('\n')
        
        break_point = max(last_period, last_newline)
        if break_point > target_chars * 0.7:  # If we found a good break point
            truncated = content[:break_point + 1]
        
        # Verify token count
        if estimate_tokens(truncated) > token_budget:
            # More aggressive truncation
            target_chars = int(target_chars * 0.8)
            truncated = content[:target_chars]
        
        return truncated
    
    def split_content_optimally(self, content: str, 
                               max_chunk_tokens: int,
                               overlap_tokens: int = 50) -> List[str]:
        """Split content into optimal chunks with overlap."""
        if estimate_tokens(content) <= max_chunk_tokens:
            return [content]
        
        chunks = []
        overlap_chars = overlap_tokens * 4  # Rough conversion
        chunk_chars = max_chunk_tokens * 4
        
        start = 0
        while start < len(content):
            end = start + chunk_chars
            
            if end >= len(content):
                # Last chunk
                chunks.append(content[start:])
                break
            
            # Try to break at sentence boundary
            chunk = content[start:end]
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            
            break_point = max(last_period, last_newline)
            if break_point > len(chunk) * 0.7:
                end = start + break_point + 1
            
            chunks.append(content[start:end])
            start = end - overlap_chars
        
        return chunks
    
    def estimate_processing_time(self, budget: TokenBudget, 
                                tokens_per_second: float = 30) -> Dict[str, float]:
        """Estimate processing time for different phases."""
        return {
            "context_retrieval": 0.1,  # Fixed retrieval time
            "memory_query": 0.05,      # Fixed memory time
            "generation_time": budget.response_tokens / tokens_per_second,
            "total_estimated": 0.15 + (budget.response_tokens / tokens_per_second)
        }
    
    def get_budget_summary(self, budget: TokenBudget) -> str:
        """Get human-readable budget summary."""
        utilization = ((budget.total_budget - budget.remaining_tokens) / budget.total_budget) * 100
        
        return f"""Token Budget Summary:
Total: {budget.total_budget} tokens
- System: {budget.system_tokens} ({(budget.system_tokens/budget.total_budget)*100:.1f}%)
- Query: {budget.query_tokens} ({(budget.query_tokens/budget.total_budget)*100:.1f}%)
- Context: {budget.context_tokens} ({(budget.context_tokens/budget.total_budget)*100:.1f}%)
- Summary: {budget.summary_tokens} ({(budget.summary_tokens/budget.total_budget)*100:.1f}%)
- Response: {budget.response_tokens} ({(budget.response_tokens/budget.total_budget)*100:.1f}%)
- Remaining: {budget.remaining_tokens} ({(budget.remaining_tokens/budget.total_budget)*100:.1f}%)
Utilization: {utilization:.1f}%"""


# Global budget manager instance
_budget_manager: Optional[TokenBudgetManager] = None


def get_budget_manager() -> TokenBudgetManager:
    """Get the global token budget manager instance."""
    global _budget_manager
    if _budget_manager is None:
        _budget_manager = TokenBudgetManager()
    return _budget_manager
