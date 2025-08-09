"""Predictive prefetching system for anticipating next tools and context."""

import asyncio
import time
from typing import Dict, Any, List, Optional, Set
from collections import defaultdict, deque
from dataclasses import dataclass

from ..utils.logging import get_logger
from ..utils.text_processing import calculate_complexity_score

logger = get_logger(__name__)


@dataclass
class PrefetchPrediction:
    """Prediction for next likely action."""
    action_type: str  # "tool", "model_switch", "context_load"
    action_name: str
    confidence: float
    estimated_time: float
    metadata: Dict[str, Any]


class PredictivePrefetcher:
    """Predicts and prefetches likely next actions to reduce latency."""
    
    def __init__(self, max_history: int = 100):
        self.max_history = max_history
        
        # Action history for pattern learning
        self.action_history: deque = deque(maxlen=max_history)
        
        # Pattern frequency tracking
        self.sequence_patterns: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.tool_transitions: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.context_patterns: Dict[str, List[str]] = defaultdict(list)
        
        # Prefetch cache
        self.prefetch_cache: Dict[str, Any] = {}
        self.prefetch_timestamps: Dict[str, float] = {}
        
        # Model adapter reference (will be injected)
        self.model_adapter = None
        
        # Performance metrics
        self.predictions_made = 0
        self.predictions_correct = 0
        self.prefetch_hits = 0
        self.prefetch_misses = 0
    
    def set_model_adapter(self, model_adapter):
        """Set the model adapter for AI-powered predictions."""
        self.model_adapter = model_adapter
    
    def record_action(self, action_type: str, action_name: str, 
                     context: Optional[Dict[str, Any]] = None):
        """Record an action for pattern learning."""
        
        action_record = {
            "type": action_type,
            "name": action_name,
            "timestamp": time.time(),
            "context": context or {}
        }
        
        self.action_history.append(action_record)
        
        # Update pattern tracking
        self._update_patterns(action_record)
        
        logger.debug(f"Recorded action: {action_type}.{action_name}")
    
    def _update_patterns(self, action_record: Dict[str, Any]):
        """Update pattern tracking with new action."""
        
        if len(self.action_history) < 2:
            return
        
        current_action = f"{action_record['type']}.{action_record['name']}"
        previous_action = f"{self.action_history[-2]['type']}.{self.action_history[-2]['name']}"
        
        # Update sequence patterns
        self.sequence_patterns[previous_action][current_action] += 1
        
        # Update tool-specific transitions
        if action_record['type'] == 'tool':
            if len(self.action_history) >= 2:
                prev_record = self.action_history[-2]
                if prev_record['type'] == 'tool':
                    self.tool_transitions[prev_record['name']][action_record['name']] += 1
        
        # Update context patterns
        context = action_record.get('context', {})
        if 'query_type' in context:
            query_type = context['query_type']
            self.context_patterns[query_type].append(current_action)
            
            # Keep only recent patterns
            if len(self.context_patterns[query_type]) > 20:
                self.context_patterns[query_type] = self.context_patterns[query_type][-20:]
    
    async def predict_next_actions(self, current_context: Dict[str, Any], 
                                  top_k: int = 3) -> List[PrefetchPrediction]:
        """Predict next likely actions based on patterns and AI."""
        
        predictions = []
        
        # Pattern-based predictions
        pattern_predictions = self._predict_from_patterns(current_context, top_k)
        predictions.extend(pattern_predictions)
        
        # AI-powered predictions (if model available)
        if self.model_adapter:
            ai_predictions = await self._predict_with_ai(current_context, top_k)
            predictions.extend(ai_predictions)
        
        # Combine and rank predictions
        ranked_predictions = self._rank_predictions(predictions, top_k)
        
        self.predictions_made += len(ranked_predictions)
        
        return ranked_predictions
    
    def _predict_from_patterns(self, context: Dict[str, Any], 
                              top_k: int) -> List[PrefetchPrediction]:
        """Predict based on historical patterns."""
        
        predictions = []
        
        if not self.action_history:
            return predictions
        
        # Get last action
        last_action = self.action_history[-1]
        last_key = f"{last_action['type']}.{last_action['name']}"
        
        # Sequence-based predictions
        if last_key in self.sequence_patterns:
            for next_action, count in self.sequence_patterns[last_key].items():
                confidence = count / sum(self.sequence_patterns[last_key].values())
                
                if confidence > 0.1:  # Minimum confidence threshold
                    action_type, action_name = next_action.split('.', 1)
                    
                    predictions.append(PrefetchPrediction(
                        action_type=action_type,
                        action_name=action_name,
                        confidence=confidence * 0.7,  # Pattern-based confidence
                        estimated_time=0.1,  # Estimated prefetch time
                        metadata={"source": "pattern", "count": count}
                    ))
        
        # Context-based predictions
        query_type = context.get('query_type', 'unknown')
        if query_type in self.context_patterns:
            recent_actions = self.context_patterns[query_type][-5:]  # Last 5 actions
            
            # Find most common actions for this context
            action_counts = defaultdict(int)
            for action in recent_actions:
                action_counts[action] += 1
            
            for action, count in action_counts.items():
                if '.' in action:
                    action_type, action_name = action.split('.', 1)
                    confidence = count / len(recent_actions)
                    
                    predictions.append(PrefetchPrediction(
                        action_type=action_type,
                        action_name=action_name,
                        confidence=confidence * 0.6,  # Context-based confidence
                        estimated_time=0.1,
                        metadata={"source": "context", "query_type": query_type}
                    ))
        
        return predictions
    
    async def _predict_with_ai(self, context: Dict[str, Any], 
                              top_k: int) -> List[PrefetchPrediction]:
        """Use AI model to predict next actions."""
        
        try:
            from ..models.base import ModelRequest
            
            # Build context for AI prediction
            recent_actions = list(self.action_history)[-5:]  # Last 5 actions
            action_summary = ", ".join([
                f"{a['type']}.{a['name']}" for a in recent_actions
            ])
            
            current_query = context.get('current_query', '')
            query_type = context.get('query_type', 'unknown')
            
            prompt = f"""Based on the current developer task context, predict the 3 most likely next tools/actions needed.

Current query: {current_query}
Query type: {query_type}
Recent actions: {action_summary}

Available tools: file_operations, shell_commands, git_operations
Available actions: read_file, write_file, execute, list_directory, etc.

Respond with a JSON list of predictions:
[{{"action_type": "tool", "action_name": "file_operations.read_file", "confidence": 0.8}}]

Predictions:"""
            
            request = ModelRequest(
                prompt=prompt,
                max_tokens=256,
                temperature=0.1
            )
            
            response = await self.model_adapter.generate(request)
            
            # Parse AI response
            import json
            try:
                ai_predictions_raw = json.loads(response.content.strip())
                ai_predictions = []
                
                for pred in ai_predictions_raw:
                    if isinstance(pred, dict) and 'action_name' in pred:
                        action_parts = pred['action_name'].split('.', 1)
                        if len(action_parts) == 2:
                            ai_predictions.append(PrefetchPrediction(
                                action_type=action_parts[0],
                                action_name=action_parts[1],
                                confidence=pred.get('confidence', 0.5) * 0.8,  # AI confidence
                                estimated_time=0.2,
                                metadata={"source": "ai"}
                            ))
                
                return ai_predictions[:top_k]
                
            except json.JSONDecodeError:
                logger.warning("Failed to parse AI predictions")
                return []
                
        except Exception as e:
            logger.error(f"AI prediction failed: {e}")
            return []
    
    def _rank_predictions(self, predictions: List[PrefetchPrediction], 
                         top_k: int) -> List[PrefetchPrediction]:
        """Rank and filter predictions."""
        
        # Group by action to avoid duplicates
        action_groups = defaultdict(list)
        for pred in predictions:
            key = f"{pred.action_type}.{pred.action_name}"
            action_groups[key].append(pred)
        
        # Take best prediction for each action
        best_predictions = []
        for action_key, group in action_groups.items():
            best_pred = max(group, key=lambda p: p.confidence)
            best_predictions.append(best_pred)
        
        # Sort by confidence and take top_k
        best_predictions.sort(key=lambda p: p.confidence, reverse=True)
        
        return best_predictions[:top_k]
    
    async def prefetch_action(self, prediction: PrefetchPrediction) -> bool:
        """Prefetch resources for predicted action."""
        
        try:
            cache_key = f"{prediction.action_type}.{prediction.action_name}"
            
            if prediction.action_type == "tool":
                # Prefetch tool initialization
                await self._prefetch_tool(prediction.action_name)
            
            elif prediction.action_type == "context":
                # Prefetch context loading
                await self._prefetch_context(prediction.action_name)
            
            elif prediction.action_type == "model":
                # Prefetch model switching
                await self._prefetch_model(prediction.action_name)
            
            # Mark as prefetched
            self.prefetch_cache[cache_key] = True
            self.prefetch_timestamps[cache_key] = time.time()
            
            logger.debug(f"Prefetched: {cache_key}")
            return True
            
        except Exception as e:
            logger.error(f"Prefetch failed for {prediction.action_name}: {e}")
            return False
    
    async def _prefetch_tool(self, tool_name: str):
        """Prefetch tool resources."""
        # This could involve warming up tool connections,
        # loading tool-specific data, etc.
        pass
    
    async def _prefetch_context(self, context_name: str):
        """Prefetch context data."""
        # This could involve pre-loading relevant documents,
        # warming up embeddings, etc.
        pass
    
    async def _prefetch_model(self, model_name: str):
        """Prefetch model switching."""
        # This could involve pre-loading model weights,
        # warming up GPU memory, etc.
        pass
    
    def check_prefetch_hit(self, action_type: str, action_name: str) -> bool:
        """Check if action was prefetched."""
        
        cache_key = f"{action_type}.{action_name}"
        
        if cache_key in self.prefetch_cache:
            # Check if prefetch is still valid (not too old)
            timestamp = self.prefetch_timestamps.get(cache_key, 0)
            if time.time() - timestamp < 300:  # 5 minutes validity
                self.prefetch_hits += 1
                logger.debug(f"Prefetch hit: {cache_key}")
                return True
            else:
                # Expired prefetch
                del self.prefetch_cache[cache_key]
                del self.prefetch_timestamps[cache_key]
        
        self.prefetch_misses += 1
        return False
    
    def validate_prediction(self, predicted_action: str, actual_action: str):
        """Validate a prediction against actual action."""
        
        if predicted_action == actual_action:
            self.predictions_correct += 1
            logger.debug(f"Correct prediction: {predicted_action}")
        else:
            logger.debug(f"Incorrect prediction: {predicted_action} != {actual_action}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get prefetcher statistics."""
        
        accuracy = (self.predictions_correct / max(self.predictions_made, 1)) * 100
        hit_rate = (self.prefetch_hits / max(self.prefetch_hits + self.prefetch_misses, 1)) * 100
        
        return {
            "predictions_made": self.predictions_made,
            "predictions_correct": self.predictions_correct,
            "prediction_accuracy": round(accuracy, 2),
            "prefetch_hits": self.prefetch_hits,
            "prefetch_misses": self.prefetch_misses,
            "prefetch_hit_rate": round(hit_rate, 2),
            "cached_prefetches": len(self.prefetch_cache),
            "pattern_sequences": len(self.sequence_patterns),
            "action_history_size": len(self.action_history)
        }
    
    def clear_cache(self):
        """Clear prefetch cache."""
        self.prefetch_cache.clear()
        self.prefetch_timestamps.clear()
        logger.info("Prefetch cache cleared")


# Global prefetcher instance
_prefetcher: Optional[PredictivePrefetcher] = None


def get_prefetcher() -> PredictivePrefetcher:
    """Get the global predictive prefetcher instance."""
    global _prefetcher
    if _prefetcher is None:
        _prefetcher = PredictivePrefetcher()
    return _prefetcher
