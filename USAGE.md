# 📖 AI Coding Agent - Usage Guide

This guide covers everything you need to know to use the AI Coding Agent effectively.

## 🚀 Getting Started

### 1. Quick Setup

```bash
# Clone and setup
git clone <repository-url>
cd ai-coding-agent

# Quick start (installs dependencies and checks setup)
python quick_start.py

# Start interactive chat
python main.py chat
```

### 2. Prerequisites Check

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# List available models
ollama list

# Pull recommended models
ollama pull codellama:7b-instruct-q4_0
ollama pull deepseek-coder:6.7b-instruct-q4_0
```

## 💬 Interactive Chat Mode

### Basic Usage

```bash
python main.py chat
```

### Chat Commands

Once in chat mode, you can use these special commands:

- `help` - Show available commands
- `stats` - Display agent statistics
- `clear` - Clear the screen
- `exit` / `quit` / `q` - Exit the chat

### Example Conversations

#### Code Analysis
```
You: Read the file src/main.py and explain what it does

Agent: I'll read the main.py file and analyze it for you.

[Reads file and provides detailed explanation of the code structure, 
purpose, and key components]
```

#### Code Generation
```
You: Create a Python function to calculate the Fibonacci sequence with memoization

Agent: I'll create an efficient Fibonacci function with memoization:

```python
def fibonacci_memo(n, memo={}):
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo[n] = fibonacci_memo(n-1, memo) + fibonacci_memo(n-2, memo)
    return memo[n]
```

This implementation uses memoization to cache previously calculated values...
```

#### Debugging Help
```
You: I'm getting this error: "AttributeError: 'NoneType' object has no attribute 'split'"

Agent: This error occurs when you're trying to call the .split() method on a None value. 
Let me help you debug this:

1. Check where the None value is coming from
2. Add null checks before calling .split()
3. Here's how to fix it...
```

## 🔧 Command Line Usage

### Single Query Execution

```bash
# Execute a single query
python main.py execute "List all Python files in the current directory"

# Save output to file
python main.py execute "Analyze the code quality" --output analysis.txt

# Use specific model
python main.py execute "Explain this code" --model deepseek-coder:6.7b
```

### Configuration Management

```bash
# Show current configuration
python main.py config-show

# Use custom config file
python main.py chat --config my-config.yaml
```

### Model Management

```bash
# List available models
python main.py models

# Check agent status
python main.py status
```

### Repository Indexing

```bash
# Index a repository for better context
python main.py index-repo /path/to/your/project

# Index current directory
python main.py index-repo .
```

## ⚙️ Configuration

### Basic Configuration

Create or modify `config.yaml`:

```yaml
# Model settings
provider: ollama
model: codellama-7b-instruct-q4
ollama_url: http://localhost:11434
max_tokens: 2048
temperature: 0.0

# Enable streaming for real-time responses
performance:
  enable_streaming: true
  enable_caching: true

# Safety settings
safety:
  preview_diffs: true
  require_approval: true
```

### Advanced Configuration

```yaml
# Dynamic model switching
models:
  fast_model: "phi-3-mini-4k-instruct"      # For simple queries
  smart_model: "deepseek-coder-6.7b-instruct-q4"  # For complex tasks
  expert_model: "codellama-13b-instruct-q4"  # For expert-level work

# Resource management
resource_thresholds:
  ram_limit_gb: 8
  vram_limit_gb: 6
  cpu_fallback_threshold: 0.85
  ram_fallback_threshold: 0.90

# Retrieval tuning
retrieval:
  chunk_size: 1200
  chunk_overlap: 200
  top_k: 12
  rerank_top: 5
  embedding_model: "all-MiniLM-L6-v2"

# Memory management
memory:
  short_term_limit: 5
  compress_every: 10
  max_memory_items: 100
```

## 🛠️ Available Tools

The agent has access to several tools:

### File Operations
- `read_file` - Read file contents
- `write_file` - Write content to file
- `list_directory` - List directory contents
- `create_directory` - Create directories
- `copy_file` - Copy files
- `move_file` - Move files
- `delete_file` - Delete files
- `generate_diff` - Generate file diffs
- `apply_diff` - Apply diffs to files

### Shell Commands
- `execute` - Run shell commands
- `execute_with_diagnosis` - Run commands with AI error diagnosis
- `check_command_safety` - Check if command is safe
- `get_command_help` - Get help for commands

## 🎯 Use Cases and Examples

### 1. Code Review

```
You: Review the authentication code in src/auth.py and suggest improvements

Agent: I'll analyze the authentication code and provide recommendations:

[Reads file, analyzes security patterns, suggests improvements]

Key findings:
1. Password hashing looks secure (using bcrypt)
2. Consider adding rate limiting for login attempts
3. JWT tokens should have shorter expiration times
4. Add input validation for email format

Would you like me to implement any of these improvements?
```

### 2. Bug Fixing

```
You: My Flask app is throwing a 500 error. Here's the traceback: [paste error]

Agent: I can see the issue from the traceback. The error is occurring because...

Let me check your Flask app structure and identify the problem:

[Analyzes code, identifies root cause, provides fix]

Here's the fix:
1. The issue is in line 45 of app.py
2. You're trying to access a dictionary key that doesn't exist
3. Here's the corrected code...
```

### 3. Code Generation

```
You: Create a REST API for a todo application with CRUD operations

Agent: I'll create a complete REST API for a todo application:

[Generates complete API with models, routes, validation, error handling]

The API includes:
- GET /todos - List all todos
- POST /todos - Create new todo
- GET /todos/{id} - Get specific todo
- PUT /todos/{id} - Update todo
- DELETE /todos/{id} - Delete todo

Would you like me to also create tests for this API?
```

### 4. Refactoring

```
You: Refactor this code to use dependency injection

Agent: I'll refactor your code to implement dependency injection:

[Analyzes current code structure, creates refactored version with DI]

Changes made:
1. Created interfaces for dependencies
2. Implemented dependency injection container
3. Modified classes to accept dependencies via constructor
4. Updated tests to use mock dependencies

This makes your code more testable and maintainable.
```

### 5. Documentation

```
You: Generate documentation for the API endpoints in src/api/

Agent: I'll analyze your API endpoints and generate comprehensive documentation:

[Scans API files, generates OpenAPI/Swagger documentation]

Generated documentation includes:
- Endpoint descriptions
- Request/response schemas
- Example requests and responses
- Error codes and descriptions

Would you like me to also create a README for the API?
```

## 🔍 Advanced Features

### Dynamic Model Switching

The agent automatically switches between models based on:

```python
# Simple query → Fast model (phi-3-mini)
"What is Python?"

# Complex query → Smart model (deepseek-coder)
"Refactor this class to use the strategy pattern"

# Expert query → Expert model (codellama-13b)
"Implement a distributed consensus algorithm"
```

### Context-Aware Responses

The agent maintains context across conversations:

```
You: Create a User class with email validation
Agent: [Creates User class]

You: Now add password hashing to it
Agent: [Modifies the previously created User class to add password hashing]

You: Add a method to check if the user is admin
Agent: [Adds admin check method to the same User class]
```

### Memory and Learning

The agent remembers:
- Previous conversations in the session
- Code patterns you prefer
- Project structure and conventions
- Common issues and solutions

## 🛡️ Safety Features

### Command Safety

Dangerous commands are blocked:
```bash
# These will be blocked or require approval:
rm -rf /
sudo rm -rf /
format c:
del /s /q c:\
```

### Diff Preview

File changes are shown before applying:
```
Agent: I'll modify the config file. Here's what will change:

--- config.py (original)
+++ config.py (modified)
@@ -10,7 +10,7 @@
 
 class Config:
-    DEBUG = False
+    DEBUG = True
     SECRET_KEY = os.environ.get('SECRET_KEY')

Apply these changes? (y/n):
```

### Audit Logging

All operations are logged:
```
2024-01-15 10:30:15 - file_operations.read_file - src/main.py - SUCCESS
2024-01-15 10:30:20 - shell_commands.execute - python test.py - SUCCESS
2024-01-15 10:30:25 - file_operations.write_file - src/config.py - SUCCESS
```

## 🚨 Troubleshooting

### Common Issues

#### 1. Ollama Connection Error
```
Error: Cannot connect to Ollama
Solution: 
- Check if Ollama is running: ollama serve
- Verify URL in config: http://localhost:11434
```

#### 2. Model Not Found
```
Error: Model not available
Solution:
- List models: ollama list
- Pull model: ollama pull codellama:7b-instruct
```

#### 3. Memory Issues
```
Error: Out of memory
Solution:
- Use smaller model (phi-3-mini)
- Reduce max_tokens in config
- Close other applications
```

#### 4. Slow Responses
```
Issue: Agent responds slowly
Solution:
- Enable caching in config
- Use faster model for simple queries
- Check system resources
```

### Performance Tuning

```yaml
# For limited resources (4GB RAM)
models:
  fast_model: "phi-3-mini-4k-instruct"
  smart_model: "phi-3-mini-4k-instruct"
  expert_model: "codellama-7b-instruct-q4"

resource_thresholds:
  ram_limit_gb: 4
  vram_limit_gb: 2

# For high performance (16GB+ RAM)
models:
  fast_model: "deepseek-coder-6.7b-instruct-q4"
  smart_model: "codellama-13b-instruct-q4"
  expert_model: "codellama-34b-instruct-q4"

performance:
  max_concurrent_requests: 8
  prefetch_enabled: true
```

## 📊 Monitoring and Stats

### View Agent Statistics

```bash
python main.py status
```

Shows:
- Current model and resource usage
- Memory statistics
- Tool usage counts
- Performance metrics

### In-Chat Statistics

```
You: stats

Agent: Current Statistics:
- Model: codellama-7b-instruct-q4
- RAM Usage: 6.2GB / 16GB (39%)
- Cached Queries: 15
- Tool Calls: 23 (95% success rate)
- Session Duration: 45 minutes
```

## 🤝 Best Practices

### 1. Be Specific
```
❌ "Fix my code"
✅ "Fix the authentication error in src/auth.py line 45"
```

### 2. Provide Context
```
❌ "This doesn't work"
✅ "The login function returns 500 error when I pass invalid email format"
```

### 3. Use Incremental Requests
```
✅ "Create a User class" → "Add email validation" → "Add password hashing"
```

### 4. Leverage Memory
```
✅ "Remember this pattern for future API endpoints"
✅ "Use the same error handling approach as before"
```

### 5. Review Changes
```
✅ Always review generated code before applying
✅ Test changes in development environment first
✅ Use version control to track changes
```

---

For more help, use the `help` command in chat mode or check the [README.md](README.md) for additional information.
