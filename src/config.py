"""Configuration management for the coding agent."""

import os
import yaml
from pathlib import Path
from typing import Dict, List, Any, Optional
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


class ModelConfig(BaseModel):
    """Model configuration."""
    fast_model: str = "phi-3-mini-4k-instruct"
    smart_model: str = "deepseek-coder-6.7b-instruct-q4"
    expert_model: str = "codellama-13b-instruct-q4"


class ResourceThresholds(BaseModel):
    """Resource threshold configuration."""
    ram_limit_gb: int = 8
    vram_limit_gb: int = 6
    cpu_fallback_threshold: float = 0.85
    ram_fallback_threshold: float = 0.90


class RetrievalConfig(BaseModel):
    """Retrieval system configuration."""
    chunk_size: int = 1200
    chunk_overlap: int = 200
    top_k: int = 12
    rerank_top: int = 5
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class MemoryConfig(BaseModel):
    """Memory management configuration."""
    short_term_limit: int = 5
    compress_every: int = 10
    max_memory_items: int = 100
    summary_max_tokens: int = 256


class PerformanceConfig(BaseModel):
    """Performance settings."""
    enable_streaming: bool = True
    enable_caching: bool = True
    cache_ttl_seconds: int = 3600
    max_concurrent_requests: int = 4
    prefetch_enabled: bool = True


class SafetyConfig(BaseModel):
    """Safety and security settings."""
    preview_diffs: bool = True
    require_approval: bool = True
    dangerous_commands: List[str] = Field(default_factory=lambda: [
        "rm -rf", "sudo", "format", "del /s"
    ])
    audit_log_enabled: bool = True


class FileOperationsConfig(BaseModel):
    """File operations configuration."""
    max_file_size_mb: int = 10
    allowed_extensions: List[str] = Field(default_factory=lambda: [
        ".py", ".js", ".ts", ".java", ".cpp", ".c", ".h", 
        ".md", ".txt", ".json", ".yaml", ".yml"
    ])


class GitOperationsConfig(BaseModel):
    """Git operations configuration."""
    auto_commit: bool = False
    commit_message_template: str = "AI Agent: {description}"


class ShellCommandsConfig(BaseModel):
    """Shell commands configuration."""
    timeout_seconds: int = 30
    max_output_lines: int = 1000


class ToolsConfig(BaseModel):
    """Tools configuration."""
    enabled: List[str] = Field(default_factory=lambda: [
        "file_operations", "git_operations", "shell_commands", 
        "test_runner", "linter", "formatter"
    ])
    file_operations: FileOperationsConfig = Field(default_factory=FileOperationsConfig)
    git_operations: GitOperationsConfig = Field(default_factory=GitOperationsConfig)
    shell_commands: ShellCommandsConfig = Field(default_factory=ShellCommandsConfig)


class DatabaseConfig(BaseModel):
    """Database configuration."""
    type: str = "sqlite"
    path: str = "./data/agent.db"
    vector_db_path: str = "./data/chroma_db"


class LoggingConfig(BaseModel):
    """Logging configuration."""
    level: str = "INFO"
    file: str = "./logs/agent.log"
    max_size_mb: int = 100
    backup_count: int = 5


class AgentConfig(BaseSettings):
    """Main agent configuration."""
    
    # Core settings
    provider: str = "ollama"
    model: str = "codellama-7b-instruct-q4"
    ollama_url: str = "http://localhost:11434"
    max_tokens: int = 2048
    temperature: float = 0.0
    
    # Sub-configurations
    models: ModelConfig = Field(default_factory=ModelConfig)
    resource_thresholds: ResourceThresholds = Field(default_factory=ResourceThresholds)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


def load_config(config_path: Optional[str] = None) -> AgentConfig:
    """Load configuration from YAML file and environment variables."""
    
    if config_path is None:
        config_path = "config.yaml"
    
    config_file = Path(config_path)
    
    if config_file.exists():
        with open(config_file, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f)
        
        # Create config with YAML data
        return AgentConfig(**yaml_config)
    else:
        # Return default config
        return AgentConfig()


def create_directories(config: AgentConfig) -> None:
    """Create necessary directories based on configuration."""
    
    # Create data directory
    data_dir = Path(config.database.path).parent
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Create vector DB directory
    vector_db_dir = Path(config.database.vector_db_path)
    vector_db_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logs directory
    logs_dir = Path(config.logging.file).parent
    logs_dir.mkdir(parents=True, exist_ok=True)


# Global config instance
_config: Optional[AgentConfig] = None


def get_config() -> AgentConfig:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = load_config()
        create_directories(_config)
    return _config


def set_config(config: AgentConfig) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config
    create_directories(config)
