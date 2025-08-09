"""Basic functionality tests for the coding agent."""

import pytest
import asyncio
import tempfile
import os
from pathlib import Path

# Add src to path for testing
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.config import load_config, AgentConfig
from src.utils.text_processing import chunk_text, estimate_tokens, calculate_complexity_score
from src.utils.resource_monitor import ResourceMonitor
from src.retrieval.base import Document
from src.retrieval.keyword_search import BM25Retriever
from src.memory.base import MemoryEntry, MemoryType
from src.memory.hierarchical_memory import HierarchicalMemoryManager
from src.tools.file_operations import FileOperationsTool
from src.tools.base import ToolRequest


class TestConfiguration:
    """Test configuration management."""
    
    def test_default_config(self):
        """Test default configuration loading."""
        config = AgentConfig()
        assert config.provider == "ollama"
        assert config.max_tokens == 2048
        assert config.temperature == 0.0
    
    def test_config_validation(self):
        """Test configuration validation."""
        config = AgentConfig()
        assert config.retrieval.chunk_size > 0
        assert config.memory.short_term_limit > 0
        assert len(config.safety.dangerous_commands) > 0


class TestTextProcessing:
    """Test text processing utilities."""
    
    def test_chunk_text(self):
        """Test text chunking."""
        text = "This is a test. " * 100  # Create long text
        chunks = chunk_text(text, chunk_size=50, overlap=10)
        
        assert len(chunks) > 1
        assert all(len(chunk) <= 60 for chunk in chunks)  # Allow some variance
    
    def test_estimate_tokens(self):
        """Test token estimation."""
        text = "Hello world"
        tokens = estimate_tokens(text)
        assert tokens > 0
        assert tokens < len(text)  # Should be less than character count
    
    def test_complexity_score(self):
        """Test complexity score calculation."""
        simple_text = "Hello world"
        complex_text = """
        def complex_function():
            import numpy as np
            class MyClass:
                def __init__(self):
                    self.data = np.array([1, 2, 3])
        """
        
        simple_score = calculate_complexity_score(simple_text)
        complex_score = calculate_complexity_score(complex_text)
        
        assert 0 <= simple_score <= 1
        assert 0 <= complex_score <= 1
        assert complex_score > simple_score


class TestResourceMonitor:
    """Test resource monitoring."""
    
    def test_resource_monitor_creation(self):
        """Test resource monitor creation."""
        monitor = ResourceMonitor()
        assert monitor is not None
        assert not monitor.is_monitoring
    
    def test_get_current_usage(self):
        """Test getting current resource usage."""
        monitor = ResourceMonitor()
        usage = monitor.get_current_usage()
        
        assert usage.ram_used_gb > 0
        assert usage.ram_percent > 0
        assert usage.cpu_percent >= 0


class TestRetrieval:
    """Test retrieval system."""
    
    @pytest.mark.asyncio
    async def test_bm25_retriever(self):
        """Test BM25 retriever."""
        retriever = BM25Retriever()
        
        # Create test documents
        docs = [
            Document(id="1", content="Python programming language", metadata={}),
            Document(id="2", content="JavaScript web development", metadata={}),
            Document(id="3", content="Machine learning with Python", metadata={})
        ]
        
        # Index documents
        count = await retriever.index_documents(docs)
        assert count == 3
        
        # Search
        result = await retriever.search("Python", limit=2)
        assert len(result.documents) <= 2
        assert result.total_found >= 0
        
        # Check that Python-related docs are returned
        python_docs = [doc for doc in result.documents if "Python" in doc.content]
        assert len(python_docs) > 0


class TestMemory:
    """Test memory management."""
    
    @pytest.mark.asyncio
    async def test_memory_manager(self):
        """Test hierarchical memory manager."""
        memory_manager = HierarchicalMemoryManager()
        
        # Create test memory entry
        entry = MemoryEntry(
            id="test-1",
            content="This is a test memory entry",
            memory_type=MemoryType.USER_MESSAGE,
            timestamp=pytest.importorskip("datetime").datetime.now(),
            metadata={"test": True}
        )
        
        # Add memory
        success = await memory_manager.add_memory(entry)
        assert success
        
        # Get stats
        stats = await memory_manager.get_stats()
        assert stats["total_memories"] > 0
        
        # Get recent memories
        recent = await memory_manager.get_recent_memories(limit=5)
        assert len(recent) > 0


class TestFileOperations:
    """Test file operations tool."""
    
    @pytest.mark.asyncio
    async def test_file_operations_tool(self):
        """Test file operations tool."""
        tool = FileOperationsTool()
        
        # Test tool info
        info = tool.get_info()
        assert info["name"] == "file_operations"
        assert "read_file" in info["actions"]
        
        # Test with temporary file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt') as f:
            f.write("Test content")
            temp_path = f.name
        
        try:
            # Test read file
            request = ToolRequest(
                tool_name="file_operations",
                action="read_file",
                parameters={"path": temp_path}
            )
            
            result = await tool.execute(request)
            assert result.success
            assert "Test content" in result.output
            
        finally:
            # Cleanup
            os.unlink(temp_path)


class TestIntegration:
    """Integration tests."""
    
    def test_config_loading(self):
        """Test that configuration can be loaded."""
        # This should work with default config
        config = load_config()
        assert config is not None
        assert config.provider == "ollama"
    
    @pytest.mark.asyncio
    async def test_component_initialization(self):
        """Test that main components can be initialized."""
        # Test that we can create main components without errors
        from src.retrieval.hybrid_retriever import HybridRetriever
        from src.memory.hierarchical_memory import HierarchicalMemoryManager
        from src.tools.router import ToolRouter
        
        # These should not raise exceptions
        retriever = HybridRetriever()
        memory_manager = HierarchicalMemoryManager()
        tool_router = ToolRouter()
        
        assert retriever is not None
        assert memory_manager is not None
        assert tool_router is not None


if __name__ == "__main__":
    pytest.main([__file__])
