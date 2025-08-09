#!/usr/bin/env python3
"""Test runner for the AI Coding Agent."""

import sys
import subprocess
from pathlib import Path

def run_tests():
    """Run all tests."""
    
    # Add src to path
    src_path = Path(__file__).parent / "src"
    sys.path.insert(0, str(src_path))
    
    print("🧪 Running AI Coding Agent Tests")
    print("=" * 50)
    
    try:
        # Run pytest
        result = subprocess.run([
            sys.executable, "-m", "pytest", 
            "tests/", 
            "-v", 
            "--tb=short",
            "--color=yes"
        ], check=False)
        
        if result.returncode == 0:
            print("\n✅ All tests passed!")
            return True
        else:
            print(f"\n❌ Tests failed with return code {result.returncode}")
            return False
            
    except FileNotFoundError:
        print("❌ pytest not found. Please install it with: pip install pytest")
        return False
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False

def check_dependencies():
    """Check if required dependencies are available."""
    
    print("🔍 Checking dependencies...")
    
    required_packages = [
        "pytest",
        "requests", 
        "pydantic",
        "sentence_transformers",
        "chromadb",
        "whoosh",
        "rank_bm25",
        "typer",
        "rich"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} (missing)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Install them with: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies available")
    return True

def main():
    """Main test runner."""
    
    print("🤖 AI Coding Agent - Test Suite")
    print("=" * 50)
    
    # Check dependencies first
    if not check_dependencies():
        sys.exit(1)
    
    print()
    
    # Run tests
    if run_tests():
        print("\n🎉 Test suite completed successfully!")
        sys.exit(0)
    else:
        print("\n💥 Test suite failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
