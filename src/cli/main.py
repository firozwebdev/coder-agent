"""Main CLI interface for the coding agent."""

import asyncio
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.markdown import Markdown

from ..agent.orchestrator import CodingAgent
from ..config import get_config, load_config, set_config
from ..utils.logging import setup_logging, get_logger

app = typer.Typer(help="Powerful AI Coding Agent with Ollama Integration")
console = Console()
logger = get_logger(__name__)


@app.command()
def chat(
    config_file: Optional[str] = typer.Option(None, "--config", "-c", help="Configuration file path"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override model name"),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Enable streaming responses"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging")
):
    """Start interactive chat with the coding agent."""
    
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging({"level": log_level})
    
    # Load configuration
    if config_file:
        config = load_config(config_file)
        set_config(config)
    else:
        config = get_config()
    
    # Override model if specified
    if model:
        config.model = model
        set_config(config)
    
    # Run chat loop
    asyncio.run(_chat_loop(stream))


@app.command()
def execute(
    query: str = typer.Argument(..., help="Query to execute"),
    config_file: Optional[str] = typer.Option(None, "--config", "-c", help="Configuration file path"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Override model name"),
    output_file: Optional[str] = typer.Option(None, "--output", "-o", help="Save output to file"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging")
):
    """Execute a single query and exit."""
    
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging({"level": log_level})
    
    # Load configuration
    if config_file:
        config = load_config(config_file)
        set_config(config)
    else:
        config = get_config()
    
    # Override model if specified
    if model:
        config.model = model
        set_config(config)
    
    # Execute query
    asyncio.run(_execute_single_query(query, output_file))


@app.command()
def status():
    """Show agent status and health information."""
    asyncio.run(_show_status())


@app.command()
def models():
    """List available Ollama models."""
    asyncio.run(_list_models())


@app.command()
def config_show():
    """Show current configuration."""
    config = get_config()
    
    console.print(Panel.fit("Current Configuration", style="bold blue"))
    
    # Create configuration table
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("Provider", config.provider)
    table.add_row("Model", config.model)
    table.add_row("Ollama URL", config.ollama_url)
    table.add_row("Max Tokens", str(config.max_tokens))
    table.add_row("Temperature", str(config.temperature))
    table.add_row("Streaming", str(config.performance.enable_streaming))
    table.add_row("Caching", str(config.performance.enable_caching))
    
    console.print(table)


@app.command()
def index_repo(
    repo_path: str = typer.Argument(..., help="Path to repository to index"),
    config_file: Optional[str] = typer.Option(None, "--config", "-c", help="Configuration file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose logging")
):
    """Index a repository for retrieval."""
    
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging({"level": log_level})
    
    # Load configuration
    if config_file:
        config = load_config(config_file)
        set_config(config)
    
    # Index repository
    asyncio.run(_index_repository(repo_path))


async def _chat_loop(stream: bool = True):
    """Main chat loop."""
    
    console.print(Panel.fit(
        "🤖 AI Coding Agent\nPowered by Ollama\n\nType 'exit' to quit, 'help' for commands",
        style="bold green"
    ))
    
    # Initialize agent
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Initializing agent...", total=None)
        
        try:
            agent = CodingAgent()
            await agent.initialize()
            progress.update(task, description="Agent ready!")
        except Exception as e:
            console.print(f"[red]Failed to initialize agent: {e}[/red]")
            return
    
    console.print("\n[green]Agent initialized successfully![/green]")
    console.print("You can now ask questions about code, request file operations, or get help with development tasks.\n")
    
    try:
        while True:
            # Get user input
            try:
                user_input = console.input("\n[bold cyan]You:[/bold cyan] ")
            except (KeyboardInterrupt, EOFError):
                break
            
            if not user_input.strip():
                continue
            
            # Handle special commands
            if user_input.lower() in ['exit', 'quit', 'q']:
                break
            elif user_input.lower() == 'help':
                _show_help()
                continue
            elif user_input.lower() == 'stats':
                stats = await agent.get_agent_stats()
                _display_stats(stats)
                continue
            elif user_input.lower() == 'clear':
                console.clear()
                continue
            
            # Process request
            console.print("\n[bold green]Agent:[/bold green]", end=" ")
            
            try:
                if stream:
                    # Stream response
                    response_text = ""
                    async for chunk in agent.stream_response(user_input):
                        console.print(chunk, end="")
                        response_text += chunk
                    console.print()  # New line after streaming
                else:
                    # Non-streaming response
                    with Progress(
                        SpinnerColumn(),
                        TextColumn("[progress.description]{task.description}"),
                        console=console
                    ) as progress:
                        task = progress.add_task("Thinking...", total=None)
                        response = await agent.process_request(user_input)
                        progress.stop()
                    
                    console.print(response.content)
                    
                    # Show metadata if verbose
                    if response.metadata.get("tool_calls"):
                        console.print(f"\n[dim]Used {len(response.metadata['tool_calls'])} tool calls[/dim]")
                
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
    
    finally:
        console.print("\n[yellow]Shutting down agent...[/yellow]")
        await agent.cleanup()
        console.print("[green]Goodbye![/green]")


async def _execute_single_query(query: str, output_file: Optional[str] = None):
    """Execute a single query."""
    
    # Initialize agent
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Initializing agent...", total=None)
        
        try:
            agent = CodingAgent()
            await agent.initialize()
        except Exception as e:
            console.print(f"[red]Failed to initialize agent: {e}[/red]")
            return
    
    # Execute query
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Processing query...", total=None)
            response = await agent.process_request(query)
        
        # Display response
        console.print("\n[bold green]Response:[/bold green]")
        console.print(response.content)
        
        # Save to file if requested
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(response.content)
            console.print(f"\n[green]Output saved to {output_file}[/green]")
        
        # Show execution info
        console.print(f"\n[dim]Execution time: {response.execution_time:.2f}s[/dim]")
        if response.tool_calls:
            console.print(f"[dim]Tool calls: {len(response.tool_calls)}[/dim]")
    
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)
    
    finally:
        await agent.cleanup()


async def _show_status():
    """Show agent status."""
    
    console.print(Panel.fit("Agent Status", style="bold blue"))
    
    try:
        # Initialize agent
        agent = CodingAgent()
        await agent.initialize()
        
        # Get stats
        stats = await agent.get_agent_stats()
        
        # Display status
        _display_stats(stats)
        
        await agent.cleanup()
        
    except Exception as e:
        console.print(f"[red]Failed to get status: {e}[/red]")


async def _list_models():
    """List available models."""
    
    console.print(Panel.fit("Available Ollama Models", style="bold blue"))
    
    try:
        from ..models.ollama_adapter import OllamaAdapter
        
        adapter = OllamaAdapter()
        
        if not await adapter.is_available():
            console.print("[red]Ollama is not available. Please ensure Ollama is running.[/red]")
            return
        
        models = await adapter.list_models()
        
        if not models:
            console.print("[yellow]No models found.[/yellow]")
            return
        
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Model Name", style="cyan")
        
        for model in models:
            table.add_row(model)
        
        console.print(table)
        
        await adapter.close()
        
    except Exception as e:
        console.print(f"[red]Failed to list models: {e}[/red]")


async def _index_repository(repo_path: str):
    """Index a repository."""
    
    repo_path_obj = Path(repo_path)
    if not repo_path_obj.exists():
        console.print(f"[red]Repository path does not exist: {repo_path}[/red]")
        return
    
    console.print(f"[blue]Indexing repository: {repo_path}[/blue]")
    
    try:
        agent = CodingAgent()
        await agent.initialize()
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            task = progress.add_task("Indexing repository...", total=None)
            result = await agent.index_repository(repo_path)
        
        console.print(f"[green]Repository indexed successfully![/green]")
        console.print(f"Result: {result}")
        
        await agent.cleanup()
        
    except Exception as e:
        console.print(f"[red]Failed to index repository: {e}[/red]")


def _show_help():
    """Show help information."""
    
    help_text = """
## Available Commands

- **exit/quit/q**: Exit the chat
- **help**: Show this help message
- **stats**: Show agent statistics
- **clear**: Clear the screen

## Example Queries

- "Read the file src/main.py and explain what it does"
- "Create a new Python function to calculate fibonacci numbers"
- "Run the tests and show me the results"
- "Find all TODO comments in the codebase"
- "Help me debug this error: [paste error message]"

## Tips

- Be specific about file paths and requirements
- Ask for explanations of code or errors
- Request code reviews or improvements
- Ask for help with git operations
"""
    
    console.print(Markdown(help_text))


def _display_stats(stats: dict):
    """Display agent statistics."""
    
    # Model stats
    model_table = Table(title="Model Information", show_header=True, header_style="bold magenta")
    model_table.add_column("Property", style="cyan")
    model_table.add_column("Value", style="green")
    
    model_stats = stats.get("model_stats", {})
    model_table.add_row("Current Model", model_stats.get("current_model", "Unknown"))
    model_table.add_row("Available Models", str(len(model_stats.get("available_models", []))))
    
    console.print(model_table)
    
    # Resource stats
    resource_table = Table(title="Resource Usage", show_header=True, header_style="bold magenta")
    resource_table.add_column("Resource", style="cyan")
    resource_table.add_column("Current", style="green")
    resource_table.add_column("Peak", style="yellow")
    
    resource_stats = stats.get("resource_stats", {})
    resource_table.add_row(
        "RAM (GB)", 
        f"{resource_stats.get('current_ram_gb', 0):.1f}",
        f"{resource_stats.get('peak_ram_gb', 0):.1f}"
    )
    resource_table.add_row(
        "CPU (%)", 
        f"{resource_stats.get('current_cpu_percent', 0):.1f}",
        f"{resource_stats.get('peak_cpu_percent', 0):.1f}"
    )
    
    console.print(resource_table)
    
    # Memory and retrieval stats
    memory_stats = stats.get("memory_stats", {})
    retrieval_stats = stats.get("retrieval_stats", {})
    
    system_table = Table(title="System Statistics", show_header=True, header_style="bold magenta")
    system_table.add_column("Component", style="cyan")
    system_table.add_column("Count", style="green")
    
    system_table.add_row("Total Memories", str(memory_stats.get("total_memories", 0)))
    system_table.add_row("Indexed Documents", str(retrieval_stats.get("document_count", 0)))
    
    console.print(system_table)


if __name__ == "__main__":
    app()
