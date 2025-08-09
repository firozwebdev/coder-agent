#!/usr/bin/env python3
"""Quick start script for the AI Coding Agent."""

import sys
import subprocess
import asyncio
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def check_ollama():
    """Check if Ollama is running and has models."""
    
    print("🔍 Checking Ollama...")
    
    try:
        import requests
        
        # Check if Ollama is running
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get("models", [])
            if models:
                print(f"✅ Ollama is running with {len(models)} models:")
                for model in models[:3]:  # Show first 3 models
                    print(f"  - {model['name']}")
                if len(models) > 3:
                    print(f"  ... and {len(models) - 3} more")
                return True
            else:
                print("❌ Ollama is running but no models found")
                print("💡 Pull a model with: ollama pull codellama:7b-instruct")
                return False
        else:
            print("❌ Ollama API not responding")
            return False
            
    except ImportError:
        print("❌ requests package not found. Install with: pip install requests")
        return False
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to Ollama (http://localhost:11434)")
        print("💡 Start Ollama with: ollama serve")
        return False
    except Exception as e:
        print(f"❌ Error checking Ollama: {e}")
        return False

def install_dependencies():
    """Install required dependencies."""
    
    print("📦 Installing dependencies...")
    
    try:
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], check=True, capture_output=True, text=True)
        
        print("✅ Dependencies installed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        print("Error output:", e.stderr)
        return False
    except FileNotFoundError:
        print("❌ requirements.txt not found")
        return False

def run_basic_test():
    """Run a basic functionality test."""
    
    print("🧪 Running basic functionality test...")
    
    try:
        from src.config import get_config
        from src.utils.text_processing import estimate_tokens
        from src.utils.resource_monitor import ResourceMonitor
        
        # Test configuration
        config = get_config()
        print(f"  ✅ Configuration loaded (model: {config.model})")
        
        # Test text processing
        tokens = estimate_tokens("Hello world")
        print(f"  ✅ Text processing works (estimated {tokens} tokens)")
        
        # Test resource monitoring
        monitor = ResourceMonitor()
        usage = monitor.get_current_usage()
        print(f"  ✅ Resource monitoring works (RAM: {usage.ram_used_gb:.1f}GB)")
        
        print("✅ Basic functionality test passed")
        return True
        
    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        return False

async def test_agent_initialization():
    """Test agent initialization."""
    
    print("🤖 Testing agent initialization...")
    
    try:
        from src.agent.orchestrator import CodingAgent
        
        agent = CodingAgent()
        
        # Try to initialize (this will fail if Ollama is not available)
        try:
            await agent.initialize()
            print("✅ Agent initialized successfully")
            
            # Get stats
            stats = await agent.get_agent_stats()
            print(f"  - Model: {stats['model_stats']['current_model']}")
            print(f"  - Available models: {len(stats['model_stats']['available_models'])}")
            
            await agent.cleanup()
            return True
            
        except Exception as e:
            print(f"❌ Agent initialization failed: {e}")
            if "not available" in str(e).lower():
                print("💡 Make sure Ollama is running and has models")
            return False
            
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False

def show_usage_examples():
    """Show usage examples."""
    
    print("\n🎯 Usage Examples:")
    print("=" * 50)
    
    examples = [
        ("Interactive Chat", "python main.py chat"),
        ("Single Query", 'python main.py execute "Explain what this code does"'),
        ("List Models", "python main.py models"),
        ("Show Status", "python main.py status"),
        ("Show Config", "python main.py config-show"),
    ]
    
    for name, command in examples:
        print(f"📝 {name}:")
        print(f"   {command}")
        print()

def main():
    """Main quick start function."""
    
    print("🚀 AI Coding Agent - Quick Start")
    print("=" * 50)
    
    # Step 1: Install dependencies
    if not install_dependencies():
        print("\n💥 Failed to install dependencies")
        sys.exit(1)
    
    print()
    
    # Step 2: Check Ollama
    if not check_ollama():
        print("\n💥 Ollama check failed")
        print("\n📋 To fix this:")
        print("1. Install Ollama: https://ollama.ai")
        print("2. Start Ollama: ollama serve")
        print("3. Pull a model: ollama pull codellama:7b-instruct")
        sys.exit(1)
    
    print()
    
    # Step 3: Run basic test
    if not run_basic_test():
        print("\n💥 Basic functionality test failed")
        sys.exit(1)
    
    print()
    
    # Step 4: Test agent initialization
    if not asyncio.run(test_agent_initialization()):
        print("\n💥 Agent initialization test failed")
        sys.exit(1)
    
    print()
    
    # Success!
    print("🎉 Quick start completed successfully!")
    print("\n✅ Your AI Coding Agent is ready to use!")
    
    # Show usage examples
    show_usage_examples()
    
    print("💡 Start with: python main.py chat")

if __name__ == "__main__":
    main()
