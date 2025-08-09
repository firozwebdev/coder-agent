#!/usr/bin/env python3
"""
AI Coding Agent - Main Entry Point

A powerful, plug-and-play coding agent that works with any Ollama model.
Features hybrid retrieval, hierarchical memory, and intelligent tool routing.
"""

import sys
import asyncio
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.cli.main import app

if __name__ == "__main__":
    app()
