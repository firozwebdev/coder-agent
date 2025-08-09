#!/usr/bin/env python3
"""Performance benchmark for RTX 3060 optimizations."""

import asyncio
import time
import sys
from pathlib import Path
from typing import Dict, Any, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.agent.orchestrator import CodingAgent
from src.config import load_config, set_config
from src.utils.logging import setup_logging, get_logger
from src.performance.gpu_embeddings import get_gpu_embedder
from src.performance.semantic_cache import get_semantic_cache
from src.performance.predictive_prefetch import get_prefetcher

logger = get_logger(__name__)


class RTX3060Benchmark:
    """Benchmark suite for RTX 3060 optimizations."""
    
    def __init__(self):
        self.results = {}
        self.agent = None
    
    async def setup(self):
        """Setup benchmark environment."""
        print("🚀 RTX 3060 Performance Benchmark")
        print("=" * 50)
        
        # Load RTX 3060 optimized config
        config = load_config("config-rtx3060.yaml")
        set_config(config)
        
        # Setup logging
        setup_logging({"level": "INFO"})
        
        # Initialize agent
        self.agent = CodingAgent()
        await self.agent.initialize()
        
        print("✅ Benchmark setup complete")
    
    async def benchmark_model_switching(self) -> Dict[str, Any]:
        """Benchmark dynamic model switching performance."""
        print("\n🔄 Testing Model Switching Performance...")
        
        results = {}
        
        # Test queries of different complexity
        test_queries = [
            ("simple", "What is Python?"),
            ("medium", "Explain how to implement a binary search algorithm"),
            ("complex", "Design a distributed microservices architecture with fault tolerance")
        ]
        
        for complexity, query in test_queries:
            start_time = time.time()
            
            # This should trigger model switching based on complexity
            response = await self.agent.process_request(query)
            
            end_time = time.time()
            
            results[complexity] = {
                "query": query,
                "response_time": end_time - start_time,
                "model_used": response.metadata.get("model_used", "unknown"),
                "cached": response.metadata.get("cached", False)
            }
            
            print(f"  {complexity}: {end_time - start_time:.2f}s ({results[complexity]['model_used']})")
        
        return results
    
    async def benchmark_semantic_cache(self) -> Dict[str, Any]:
        """Benchmark semantic cache performance."""
        print("\n💾 Testing Semantic Cache Performance...")
        
        cache = get_semantic_cache()
        
        # Test queries (some similar, some different)
        test_queries = [
            "How do I create a Python function?",
            "How to create a function in Python?",  # Similar to first
            "What is machine learning?",
            "Explain machine learning concepts",     # Similar to third
            "How to implement a REST API?",
        ]
        
        results = {
            "cache_hits": 0,
            "cache_misses": 0,
            "response_times": []
        }
        
        for i, query in enumerate(test_queries):
            start_time = time.time()
            response = await self.agent.process_request(query)
            end_time = time.time()
            
            response_time = end_time - start_time
            results["response_times"].append(response_time)
            
            if response.metadata.get("cached", False):
                results["cache_hits"] += 1
                print(f"  Query {i+1}: {response_time:.2f}s (CACHE HIT)")
            else:
                results["cache_misses"] += 1
                print(f"  Query {i+1}: {response_time:.2f}s (cache miss)")
        
        cache_stats = cache.get_stats()
        results.update(cache_stats)
        
        return results
    
    async def benchmark_gpu_embeddings(self) -> Dict[str, Any]:
        """Benchmark GPU-accelerated embeddings."""
        print("\n🎮 Testing GPU Embeddings Performance...")
        
        gpu_embedder = get_gpu_embedder()
        
        # Test different batch sizes
        test_texts = [
            "This is a test sentence for embedding performance.",
            "Another test sentence to measure GPU acceleration.",
            "Machine learning and artificial intelligence concepts.",
            "Python programming language features and syntax.",
            "Web development with JavaScript and React framework."
        ] * 10  # 50 texts total
        
        results = {}
        
        # Single encoding test
        start_time = time.time()
        for text in test_texts[:10]:
            gpu_embedder.encode_single(text)
        single_time = time.time() - start_time
        
        # Batch encoding test
        start_time = time.time()
        gpu_embedder.encode_batch(test_texts)
        batch_time = time.time() - start_time
        
        results = {
            "single_encoding_time": single_time,
            "batch_encoding_time": batch_time,
            "speedup_factor": single_time / batch_time if batch_time > 0 else 0,
            "texts_processed": len(test_texts),
            "embeddings_per_second": len(test_texts) / batch_time if batch_time > 0 else 0
        }
        
        # Add GPU stats
        results.update(gpu_embedder.get_performance_stats())
        
        print(f"  Single encoding: {single_time:.2f}s")
        print(f"  Batch encoding: {batch_time:.2f}s")
        print(f"  Speedup: {results['speedup_factor']:.1f}x")
        print(f"  Embeddings/sec: {results['embeddings_per_second']:.1f}")
        
        return results
    
    async def benchmark_predictive_prefetch(self) -> Dict[str, Any]:
        """Benchmark predictive prefetching."""
        print("\n🔮 Testing Predictive Prefetching...")
        
        prefetcher = get_prefetcher()
        
        # Simulate a typical coding session
        coding_session = [
            "Read the file main.py",
            "Explain what this code does",
            "Find any bugs in the code",
            "Write unit tests for this function",
            "Run the tests"
        ]
        
        results = {
            "predictions_made": 0,
            "prefetch_hits": 0,
            "response_times": []
        }
        
        for i, query in enumerate(coding_session):
            start_time = time.time()
            response = await self.agent.process_request(query)
            end_time = time.time()
            
            response_time = end_time - start_time
            results["response_times"].append(response_time)
            
            print(f"  Step {i+1}: {response_time:.2f}s - {query}")
        
        # Get prefetcher stats
        prefetch_stats = prefetcher.get_stats()
        results.update(prefetch_stats)
        
        return results
    
    async def benchmark_token_budgeting(self) -> Dict[str, Any]:
        """Benchmark token budgeting efficiency."""
        print("\n🎯 Testing Token Budgeting...")
        
        # Test queries with different token requirements
        test_cases = [
            ("short", "What is Python?", 512),
            ("medium", "Explain object-oriented programming concepts", 1024),
            ("long", "Design a complete web application architecture", 2048)
        ]
        
        results = {}
        
        for case_name, query, max_tokens in test_cases:
            start_time = time.time()
            
            # Override max_tokens for this test
            original_max_tokens = self.agent.config.max_tokens
            self.agent.config.max_tokens = max_tokens
            
            response = await self.agent.process_request(query)
            
            # Restore original max_tokens
            self.agent.config.max_tokens = original_max_tokens
            
            end_time = time.time()
            
            results[case_name] = {
                "query": query,
                "max_tokens": max_tokens,
                "response_time": end_time - start_time,
                "response_length": len(response.content),
                "estimated_tokens": len(response.content) // 4  # Rough estimate
            }
            
            print(f"  {case_name}: {end_time - start_time:.2f}s ({max_tokens} tokens)")
        
        return results
    
    async def benchmark_overall_performance(self) -> Dict[str, Any]:
        """Benchmark overall system performance."""
        print("\n⚡ Testing Overall Performance...")
        
        # Complex realistic queries
        realistic_queries = [
            "Create a Python class for a binary search tree with insert, delete, and search methods",
            "Debug this error: AttributeError: 'NoneType' object has no attribute 'split'",
            "Refactor this code to use dependency injection pattern",
            "Write unit tests for the authentication module",
            "Optimize this database query for better performance"
        ]
        
        results = {
            "total_queries": len(realistic_queries),
            "total_time": 0,
            "response_times": [],
            "average_response_time": 0,
            "tokens_per_second": 0
        }
        
        total_start = time.time()
        total_tokens = 0
        
        for i, query in enumerate(realistic_queries):
            start_time = time.time()
            response = await self.agent.process_request(query)
            end_time = time.time()
            
            response_time = end_time - start_time
            results["response_times"].append(response_time)
            
            estimated_tokens = len(response.content) // 4
            total_tokens += estimated_tokens
            
            print(f"  Query {i+1}: {response_time:.2f}s ({estimated_tokens} tokens)")
        
        total_end = time.time()
        results["total_time"] = total_end - total_start
        results["average_response_time"] = sum(results["response_times"]) / len(results["response_times"])
        results["tokens_per_second"] = total_tokens / results["total_time"]
        
        return results
    
    async def run_full_benchmark(self) -> Dict[str, Any]:
        """Run complete benchmark suite."""
        await self.setup()
        
        benchmark_results = {}
        
        try:
            # Run individual benchmarks
            benchmark_results["model_switching"] = await self.benchmark_model_switching()
            benchmark_results["semantic_cache"] = await self.benchmark_semantic_cache()
            benchmark_results["gpu_embeddings"] = await self.benchmark_gpu_embeddings()
            benchmark_results["predictive_prefetch"] = await self.benchmark_predictive_prefetch()
            benchmark_results["token_budgeting"] = await self.benchmark_token_budgeting()
            benchmark_results["overall_performance"] = await self.benchmark_overall_performance()
            
            # Get system stats
            benchmark_results["system_stats"] = await self.agent.get_agent_stats()
            
        finally:
            await self.agent.cleanup()
        
        return benchmark_results
    
    def print_summary(self, results: Dict[str, Any]):
        """Print benchmark summary."""
        print("\n" + "=" * 50)
        print("🏆 RTX 3060 Benchmark Results Summary")
        print("=" * 50)
        
        # Overall performance
        overall = results.get("overall_performance", {})
        print(f"📊 Overall Performance:")
        print(f"  Average Response Time: {overall.get('average_response_time', 0):.2f}s")
        print(f"  Tokens per Second: {overall.get('tokens_per_second', 0):.1f}")
        
        # Cache performance
        cache = results.get("semantic_cache", {})
        if cache:
            hit_rate = cache.get("hit_rate_percent", 0)
            print(f"💾 Cache Hit Rate: {hit_rate:.1f}%")
        
        # GPU performance
        gpu = results.get("gpu_embeddings", {})
        if gpu:
            speedup = gpu.get("speedup_factor", 0)
            print(f"🎮 GPU Speedup: {speedup:.1f}x")
        
        # System resources
        system = results.get("system_stats", {})
        if system:
            resource_stats = system.get("resource_stats", {})
            gpu_stats = system.get("performance_stats", {}).get("gpu_embeddings", {})
            
            print(f"🔧 Resource Usage:")
            print(f"  RAM: {resource_stats.get('current_ram_gb', 0):.1f}GB")
            print(f"  GPU VRAM: {gpu_stats.get('allocated_gb', 0):.1f}GB")
            print(f"  GPU Utilization: {gpu_stats.get('utilization_percent', 0):.1f}%")
        
        print("\n✅ Benchmark completed successfully!")


async def main():
    """Main benchmark function."""
    benchmark = RTX3060Benchmark()
    
    try:
        results = await benchmark.run_full_benchmark()
        benchmark.print_summary(results)
        
        # Save results to file
        import json
        with open("benchmark_results_rtx3060.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n📄 Detailed results saved to: benchmark_results_rtx3060.json")
        
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
