#!/usr/bin/env python3
"""
Ticket Classification Agent - CLI Entry Point

An LLM-powered agent for classifying tickets into meaningful themes.
Supports Ollama (default), OpenAI (ChatGPT), and Anthropic (Claude).
"""

import sys
from pathlib import Path
from typing import Optional, List

import typer
from rich.console import Console
from loguru import logger
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from src.llm_providers import ProviderType, LLMConfig
from src.agent import TicketClassificationAgent, GuidedClassificationAgent
from src.agent.fast_classifier import FastClassifier
from src.output import OutputFormatter, OutputFormat
from src.comparison import ComparisonEngine, InsightGenerator
from src.utils import TicketDataLoader

# Configure app
app = typer.Typer(
    name="ticket-classify",
    help="🎫 LLM-powered ticket classification agent",
    add_completion=True,
    rich_markup_mode="rich",
)

console = Console()


def setup_logging(verbose: bool = False):
    """Configure logging."""
    logger.remove()
    level = "DEBUG" if verbose else "INFO"
    logger.add(
        sys.stderr,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=level,
        colorize=True,
    )


def version_callback(value: bool):
    """Show version and exit."""
    if value:
        from src import __version__
        console.print(f"[cyan]ticket-classify[/cyan] version [green]{__version__}[/green]")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version", "-V",
        callback=version_callback,
        is_eager=True,
        help="Show version and exit",
    ),
):
    """
    🎫 Ticket Classification Agent
    
    Classify support tickets into meaningful themes using LLMs.
    Supports Ollama (local), OpenAI, and Claude backends.
    """
    pass


@app.command()
def classify(
    csv_file: Path = typer.Argument(
        ...,
        help="Path to CSV file containing tickets",
        exists=True,
        readable=True,
    ),
    categories: Optional[Path] = typer.Option(
        None,
        "--categories", "-c",
        help="Path to JSON file with predefined categories (enables guided mode)",
        exists=True,
        readable=True,
    ),
    provider: ProviderType = typer.Option(
        ProviderType.OLLAMA,
        "--provider", "-p",
        help="LLM provider to use",
        case_sensitive=False,
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model", "-m",
        help="Model name (provider-specific, uses default if not specified)",
    ),
    output_format: OutputFormat = typer.Option(
        OutputFormat.TABLE,
        "--format", "-f",
        help="Output format",
        case_sensitive=False,
    ),
    output_file: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output file path (prints to console if not specified)",
    ),
    temperature: float = typer.Option(
        0.3,
        "--temperature", "-t",
        help="LLM temperature (0.0-1.0)",
        min=0.0,
        max=1.0,
    ),
    batch_size: int = typer.Option(
        50,
        "--batch-size", "-b",
        help="Number of tickets per batch",
        min=10,
        max=200,
    ),
    confidence_threshold: float = typer.Option(
        0.5,
        "--confidence-threshold",
        help="Minimum confidence to assign to existing category (guided mode)",
        min=0.0,
        max=1.0,
    ),
    no_new_categories: bool = typer.Option(
        False,
        "--no-new-categories",
        help="Don't create new categories for unmatched tickets (guided mode)",
    ),
    no_refine: bool = typer.Option(
        False,
        "--no-refine",
        help="Skip the refinement pass",
    ),
    no_metrics: bool = typer.Option(
        False,
        "--no-metrics",
        help="Skip quality metrics calculation",
    ),
    fast: bool = typer.Option(
        False,
        "--fast",
        help="Use fast two-step classification (extract essence → cluster)",
    ),
    embed: bool = typer.Option(
        False,
        "--embed",
        help="Use embedding-based clustering (most reliable, uses sentence-transformers)",
    ),
    tfidf: bool = typer.Option(
        False,
        "--tfidf",
        help="Use TF-IDF clustering (no neural model needed, good baseline)",
    ),
    num_clusters: Optional[int] = typer.Option(
        None,
        "--clusters", "-k",
        help="Number of clusters (auto-detect if not specified)",
        min=5,
        max=30,
    ),
    workers: int = typer.Option(
        4,
        "--workers", "-w",
        help="Number of parallel workers for fast mode",
        min=1,
        max=16,
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose", "-v",
        help="Enable verbose logging",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        help="API key (can also use env vars: OPENAI_API_KEY, ANTHROPIC_API_KEY)",
        envvar=["OPENAI_API_KEY", "ANTHROPIC_API_KEY"],
    ),
    base_url: Optional[str] = typer.Option(
        None,
        "--base-url",
        help="Custom base URL for the LLM API",
    ),
):
    """
    Classify tickets from a CSV file into meaningful themes.
    
    [bold]Two modes:[/bold]
    
    [cyan]Discovery Mode[/cyan] (default): Automatically discovers themes from tickets.
    
    [cyan]Guided Mode[/cyan]: Uses predefined categories from a previous run, with option
    to discover new categories for unmatched tickets.
    
    [bold]Examples:[/bold]
    
        [dim]# Discovery mode - find themes automatically[/dim]
        $ ticket-classify classify tickets.csv -o baseline.json
        
        [dim]# Guided mode - use existing categories[/dim]
        $ ticket-classify classify new_tickets.csv --categories baseline.json
        
        [dim]# Guided mode without creating new categories[/dim]
        $ ticket-classify classify tickets.csv -c baseline.json --no-new-categories
    """
    setup_logging(verbose)
    
    try:
        # Build config
        config = LLMConfig(
            model=model or "",
            temperature=temperature,
            api_key=api_key,
            base_url=base_url,
        )
        
        # Set provider defaults
        if not model:
            defaults = {
                ProviderType.OLLAMA: "llama3.2",
                ProviderType.OPENAI: "gpt-4o-mini",
                ProviderType.CLAUDE: "claude-sonnet-4-20250514",
            }
            config.model = defaults[provider]
        
        # Determine mode
        mode = "fast" if fast else ("guided" if categories else "discovery")
        
        console.print(f"\n[bold cyan]🎫 Ticket Classification Agent[/bold cyan]")
        console.print(f"Mode: [yellow]{mode}[/yellow] | Provider: [yellow]{provider.value}[/yellow] | Model: [yellow]{config.model}[/yellow]")
        console.print(f"Input: [green]{csv_file}[/green]")
        if categories:
            console.print(f"Categories: [green]{categories}[/green]")
        if tfidf:
            console.print("[yellow]Mode: TF-IDF clustering[/yellow]")
        elif embed:
            console.print("[yellow]Mode: Embedding-based clustering[/yellow]")
        if fast:
            console.print(f"Workers: [yellow]{workers}[/yellow]")
        console.print()
        
        # Run classification based on mode
        if embed or tfidf:
            # Embedding/TF-IDF based clustering (most reliable)
            from src.llm_providers.factory import create_provider
            from src.agent.embedding_classifier import EmbeddingClassifier
            
            llm_provider = create_provider(provider, config)
            agent = EmbeddingClassifier(
                provider=llm_provider,
                use_tfidf=tfidf,
                n_clusters=num_clusters,
            )
            
            # Load tickets
            loader = TicketDataLoader()
            tickets = loader.load_csv(str(csv_file))
            
            result = agent.classify(
                tickets=tickets,
                show_progress=True,
            )
            result.run_mode = "tfidf" if tfidf else "embedding"
            
        elif fast:
            # Fast two-step mode
            from src.llm_providers.factory import create_provider
            llm_provider = create_provider(provider, config)
            
            agent = FastClassifier(
                provider=llm_provider,
                max_workers=workers,
            )
            
            # Load tickets
            loader = TicketDataLoader()
            tickets = loader.load_csv(str(csv_file))
            
            result = agent.classify(
                tickets=tickets,
                show_progress=True,
            )
            result.run_mode = "fast"
            
        elif categories:
            # Guided mode
            agent = GuidedClassificationAgent(
                provider_type=provider,
                config=config,
                batch_size=batch_size,
                confidence_threshold=confidence_threshold,
                allow_new_categories=not no_new_categories,
            )
            
            result = agent.classify_from_csv(
                str(csv_file),
                str(categories),
                refine=not no_refine,
                show_progress=True,
                compute_metrics=not no_metrics,
            )
        else:
            # Discovery mode
            agent = TicketClassificationAgent(
                provider_type=provider,
                config=config,
                batch_size=batch_size,
            )
            
            result = agent.classify_from_csv(
                str(csv_file),
                refine=not no_refine,
                show_progress=True,
                compute_metrics=not no_metrics,
            )
        
        # Format and output results
        formatter = OutputFormatter()
        
        if output_file:
            output = formatter.format(result, output_format, str(output_file))
            console.print(f"\n[green]✓ Results saved to {output_file}[/green]")
            formatter.print_result(result)
        else:
            if output_format == OutputFormat.TABLE:
                formatter.print_result(result)
            else:
                output = formatter.format(result, output_format)
                console.print(output)
        
        # Summary
        console.print(f"\n[bold green]✓ Classification complete![/bold green]")
        console.print(f"  Mode: {result.run_mode}")
        console.print(f"  Tickets processed: {result.total_tickets}")
        console.print(f"  Themes identified: {len(result.themes)}")
        
        if result.run_mode == "guided":
            console.print(f"  Predefined categories used: {result.categories_predefined}")
            console.print(f"  New categories discovered: {result.categories_new}")
        
        if result.quality_report:
            level = result.quality_report.quality_level.value
            score = result.quality_report.overall_score
            color = {"excellent": "green", "good": "cyan", "fair": "yellow", "poor": "red"}.get(level, "white")
            console.print(f"  Quality: [{color}]{score:.0%} ({level.upper()})[/{color}]")
        
    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except ValueError as e:
        console.print(f"[red]Configuration error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)


@app.command()
def validate(
    csv_file: Path = typer.Argument(
        ...,
        help="Path to CSV file to validate",
    ),
):
    """
    Validate a CSV file format without running classification.
    
    Checks that the file exists, is readable, contains the expected columns,
    and reports any data quality issues.
    """
    console.print(f"\n[bold cyan]📋 Validating CSV File[/bold cyan]")
    console.print(f"File: [green]{csv_file}[/green]\n")
    
    result = TicketDataLoader.validate_csv(str(csv_file))
    
    # Show basic info
    console.print(f"[bold]File Info:[/bold]")
    console.print(f"  Rows: {result['row_count']}")
    console.print(f"  Columns: {len(result['columns'])}")
    
    # Show detected columns
    if result["detected_columns"]:
        console.print(f"\n[bold]Detected Columns:[/bold]")
        detected = result["detected_columns"]
        console.print(f"  Ticket ID: [{'green' if detected.get('id') else 'red'}]{detected.get('id') or 'NOT FOUND'}[/]")
        console.print(f"  Summary: [{'green' if detected.get('summary') else 'red'}]{detected.get('summary') or 'NOT FOUND'}[/]")
        console.print(f"  Description: [{'green' if detected.get('description') else 'yellow'}]{detected.get('description') or '(optional, not found)'}[/]")
    
    # Show sample data
    if result["sample_rows"]:
        console.print(f"\n[bold]Sample Data:[/bold]")
        for i, sample in enumerate(result["sample_rows"][:2], 1):
            console.print(f"  [dim]Row {i}:[/dim]")
            if "id" in sample:
                console.print(f"    ID: {sample['id']}")
            if "summary" in sample:
                console.print(f"    Summary: {sample['summary'][:60]}...")
    
    # Show warnings
    if result["warnings"]:
        console.print(f"\n[bold yellow]⚠️  Warnings:[/bold yellow]")
        for warning in result["warnings"]:
            console.print(f"  [yellow]• {warning}[/yellow]")
    
    # Show errors
    if result["errors"]:
        console.print(f"\n[bold red]❌ Errors:[/bold red]")
        for error in result["errors"]:
            console.print(f"  [red]• {error}[/red]")
    
    # Final verdict
    console.print()
    if result["valid"]:
        console.print("[bold green]✓ File is valid and ready for classification[/bold green]")
    else:
        console.print("[bold red]✗ File has errors that must be fixed[/bold red]")
        raise typer.Exit(1)


@app.command()
def providers():
    """
    List available LLM providers and their default models.
    """
    console.print("\n[bold cyan]Available LLM Providers[/bold cyan]\n")
    
    providers_info = [
        ("ollama", "llama3.2", "Local inference via Ollama (default)", "None required"),
        ("openai", "gpt-4o-mini", "OpenAI ChatGPT", "OPENAI_API_KEY"),
        ("claude", "claude-sonnet-4-20250514", "Anthropic Claude", "ANTHROPIC_API_KEY"),
    ]
    
    from rich.table import Table
    
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Provider", style="cyan")
    table.add_column("Default Model", style="yellow")
    table.add_column("Description", style="white")
    table.add_column("API Key Env Var", style="dim")
    
    for name, model, desc, key in providers_info:
        table.add_row(name, model, desc, key)
    
    console.print(table)
    console.print()


@app.command()
def models(
    provider: ProviderType = typer.Argument(
        ...,
        help="Provider to list models for",
    ),
):
    """
    Show recommended models for a specific provider.
    """
    console.print(f"\n[bold cyan]Recommended Models for {provider.value.upper()}[/bold cyan]\n")
    
    from rich.table import Table
    
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Model", style="cyan")
    table.add_column("Description", style="white")
    table.add_column("Best For", style="dim")
    
    models_info = {
        ProviderType.OLLAMA: [
            ("llama3.2", "Meta Llama 3.2 (default)", "General purpose, good balance"),
            ("llama3.2:1b", "Llama 3.2 1B parameter", "Fast, lower resource usage"),
            ("mistral", "Mistral 7B", "Fast and efficient"),
            ("mixtral", "Mixtral 8x7B", "High quality, more resources"),
            ("qwen2.5", "Qwen 2.5", "Strong multilingual support"),
            ("phi3:mini", "Microsoft Phi-3 Mini", "⚡ Very fast, good for --fast mode"),
            ("qwen2.5:1.5b", "Qwen 2.5 1.5B", "⚡ Fastest, good for --fast mode"),
            ("gemma2:2b", "Google Gemma 2 2B", "⚡ Fast, good for --fast mode"),
        ],
        ProviderType.OPENAI: [
            ("gpt-4o-mini", "GPT-4o Mini (default)", "Fast, cost-effective"),
            ("gpt-4o", "GPT-4o", "Highest quality"),
            ("gpt-4-turbo", "GPT-4 Turbo", "Large context window"),
            ("gpt-3.5-turbo", "GPT-3.5 Turbo", "Fastest, lowest cost"),
        ],
        ProviderType.CLAUDE: [
            ("claude-sonnet-4-20250514", "Claude Sonnet 4 (default)", "Best balance"),
            ("claude-opus-4-20250514", "Claude Opus 4", "Highest capability"),
            ("claude-3-5-haiku-20241022", "Claude 3.5 Haiku", "Fast and efficient"),
        ],
    }
    
    for model, desc, best_for in models_info.get(provider, []):
        table.add_row(model, desc, best_for)
    
    console.print(table)
    console.print()


@app.command()
def compare(
    result_files: List[Path] = typer.Argument(
        ...,
        help="JSON result files to compare (at least 2)",
    ),
    output_format: OutputFormat = typer.Option(
        OutputFormat.TABLE,
        "--format", "-f",
        help="Output format",
        case_sensitive=False,
    ),
    output_file: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output file path",
    ),
):
    """
    Compare multiple classification runs to analyze trends.
    
    Identifies:
    - Volume changes per category
    - New/removed categories
    - Trend direction (increasing/decreasing/stable)
    - Actionable insights and alerts
    
    [bold]Examples:[/bold]
    
        [dim]# Compare 3 weekly runs[/dim]
        $ ticket-classify compare week1.json week2.json week3.json
        
        [dim]# Export comparison to JSON[/dim]
        $ ticket-classify compare run1.json run2.json -f json -o comparison.json
    """
    from rich.table import Table
    from rich import box
    
    if len(result_files) < 2:
        console.print("[red]Error: Need at least 2 result files to compare[/red]")
        raise typer.Exit(1)
    
    # Verify files exist
    for f in result_files:
        if not f.exists():
            console.print(f"[red]Error: File not found: {f}[/red]")
            raise typer.Exit(1)
    
    console.print(f"\n[bold cyan]📊 Classification Comparison[/bold cyan]")
    console.print(f"Comparing {len(result_files)} runs...\n")
    
    try:
        # Run comparison
        engine = ComparisonEngine()
        engine.load_results([str(f) for f in result_files])
        comparison = engine.compare()
        
        # Generate insights
        insight_gen = InsightGenerator()
        insights = insight_gen.generate(comparison)
        
        if output_format == OutputFormat.JSON:
            # Add insights to output
            output_data = comparison.to_dict()
            output_data["insights"] = [i.to_dict() for i in insights]
            
            import json
            output = json.dumps(output_data, indent=2)
            
            if output_file:
                Path(output_file).write_text(output)
                console.print(f"[green]✓ Comparison saved to {output_file}[/green]")
            else:
                console.print(output)
        else:
            # Print rich table output
            _print_comparison_table(comparison, insights, result_files)
            
            if output_file:
                # Still save JSON version
                import json
                output_data = comparison.to_dict()
                output_data["insights"] = [i.to_dict() for i in insights]
                Path(output_file).write_text(json.dumps(output_data, indent=2))
                console.print(f"\n[green]✓ Comparison saved to {output_file}[/green]")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


def _print_comparison_table(comparison, insights, result_files):
    """Print formatted comparison table."""
    from rich.table import Table
    from rich.panel import Panel
    from rich import box
    
    # Header
    console.print(Panel(
        f"[bold]Comparing {comparison.run_count} Classification Runs[/bold]\n"
        f"Date range: {comparison.run_timestamps[0][:10]} to {comparison.run_timestamps[-1][:10]}",
        box=box.DOUBLE,
    ))
    
    # Summary
    console.print()
    console.print("[bold]Summary:[/bold]")
    console.print(f"  Total tickets per run: {comparison.total_tickets_per_run}")
    console.print(f"  Categories per run: {comparison.total_categories_per_run}")
    if comparison.new_categories_discovered:
        console.print(f"  [cyan]New categories:[/cyan] {', '.join(comparison.new_categories_discovered)}")
    if comparison.removed_categories:
        console.print(f"  [dim]Removed categories:[/dim] {', '.join(comparison.removed_categories)}")
    
    # Trend table
    console.print()
    table = Table(
        title="Category Trends",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    
    table.add_column("Category", style="cyan", width=25)
    
    # Add column for each run
    for i, f in enumerate(result_files):
        table.add_column(f"Run {i+1}", justify="center", width=10)
    
    table.add_column("Trend", justify="center", width=12)
    table.add_column("Change", justify="right", width=10)
    
    # Sort by latest volume
    sorted_trends = sorted(
        comparison.category_trends.items(),
        key=lambda x: x[1].volumes[-1] if x[1].volumes[-1] else 0,
        reverse=True,
    )
    
    for name, trend in sorted_trends:
        row = [name]
        
        # Add volumes for each run
        for vol in trend.volumes:
            if vol is None:
                row.append("[dim]-[/dim]")
            else:
                row.append(str(vol))
        
        # Trend indicator
        trend_icons = {
            "increasing": "[red]▲ UP[/red]",
            "decreasing": "[green]▼ DOWN[/green]",
            "stable": "[dim]─ stable[/dim]",
            "new": "[cyan]✨ NEW[/cyan]",
            "removed": "[dim]✗ gone[/dim]",
        }
        row.append(trend_icons.get(trend.trend.value, trend.trend.value))
        
        # Change percentage
        if trend.change_percent is not None:
            change_str = f"{trend.change_percent:+.0f}%"
            if trend.change_percent > 50:
                change_str = f"[red]{change_str}[/red]"
            elif trend.change_percent < -30:
                change_str = f"[green]{change_str}[/green]"
            row.append(change_str)
        else:
            row.append("-")
        
        table.add_row(*row)
    
    console.print(table)
    
    # Insights
    if insights:
        console.print()
        console.print("[bold]Insights:[/bold]")
        for insight in insights:
            icon = {
                "alert": "⚠️ ",
                "trend": "📈",
                "info": "ℹ️ ",
                "success": "✅",
            }.get(insight.type.value, "•")
            
            color = {
                "alert": "red",
                "trend": "yellow",
                "info": "dim",
                "success": "green",
            }.get(insight.type.value, "white")
            
            console.print(f"  {icon} [{color}]{insight.message}[/{color}]")


@app.command()
def agent(
    csv_file: Path = typer.Argument(
        ...,
        help="Path to CSV file containing tickets",
        exists=True,
        readable=True,
    ),
    provider: ProviderType = typer.Option(
        ProviderType.OLLAMA,
        "--provider", "-p",
        help="LLM provider to use",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model", "-m",
        help="Model name",
    ),
    output_file: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output file path",
    ),
    show_reasoning: bool = typer.Option(
        True,
        "--show-reasoning/--hide-reasoning",
        help="Show agent's reasoning steps",
    ),
    memory_file: Optional[Path] = typer.Option(
        None,
        "--memory",
        help="Path to agent memory file",
    ),
):
    """
    🤖 Run the autonomous classification AGENT.
    
    Unlike the standard 'classify' command, the agent:
    - Reasons about what to do step by step
    - Uses tools to classify, validate, and refine
    - Learns from past runs (memory)
    - Self-improves until quality is satisfactory
    
    [bold]Example:[/bold]
    
        $ ticket-classify agent tickets.csv --show-reasoning
    """
    setup_logging(verbose=False)
    
    console.print("\n[bold cyan]🤖 Autonomous Classification Agent[/bold cyan]")
    console.print(f"Provider: [yellow]{provider.value}[/yellow] | Model: [yellow]{model or 'default'}[/yellow]")
    console.print(f"Input: [green]{csv_file}[/green]")
    console.print()
    
    try:
        from src.llm_providers.factory import create_provider
        from src.llm_providers.base import LLMConfig
        from src.agent.reasoning_agent import ReasoningAgent
        from src.agent.fast_classifier import FastClassifier
        from src.agent.memory import AgentMemory
        
        # Setup
        config = LLMConfig(model=model or "phi3:mini", temperature=0.3)
        llm_provider = create_provider(provider, config)
        
        # Create classifier (fast mode for speed)
        classifier = FastClassifier(provider=llm_provider)
        
        # Create memory
        memory_path = str(memory_file) if memory_file else ".agent_memory.json"
        memory = AgentMemory(memory_path)
        
        console.print(f"[dim]Memory: {memory_path} ({memory.get_stats()['total_runs']} past runs)[/dim]")
        console.print()
        
        # Create agent
        agent = ReasoningAgent(
            provider=llm_provider,
            classifier=classifier,
            memory=memory,
            verbose=show_reasoning,
        )
        
        # Load tickets
        loader = TicketDataLoader()
        tickets = loader.load_csv(str(csv_file))
        console.print(f"Loaded [green]{len(tickets)}[/green] tickets\n")
        
        if show_reasoning:
            console.print("[bold]Agent Reasoning:[/bold]")
        
        # Run agent
        result, trace = agent.run(tickets)
        
        if not show_reasoning:
            console.print()
        
        # Output
        if result:
            formatter = OutputFormatter()
            
            if output_file:
                formatter.format(result, OutputFormat.JSON, str(output_file))
                console.print(f"\n[green]✓ Results saved to {output_file}[/green]")
            
            formatter.print_result(result)
            
            # Summary
            console.print(f"\n[bold green]✓ Agent completed![/bold green]")
            console.print(f"  Steps taken: {trace.total_steps}")
            console.print(f"  Themes identified: {len(result.themes)}")
            console.print(f"  Memory updated: {memory_path}")
        else:
            console.print("[red]Agent failed to produce a result[/red]")
            if trace.error:
                console.print(f"[red]Error: {trace.error}[/red]")
            raise typer.Exit(1)
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def smart(
    csv_file: Path = typer.Argument(
        ...,
        help="Path to CSV file containing tickets",
        exists=True,
        readable=True,
    ),
    provider: ProviderType = typer.Option(
        ProviderType.OLLAMA,
        "--provider", "-p",
        help="LLM provider to use",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model", "-m",
        help="Model name",
    ),
    output_format: OutputFormat = typer.Option(
        OutputFormat.TABLE,
        "--format", "-f",
        help="Output format",
    ),
    output_file: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output file path",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet", "-q",
        help="Suppress step-by-step output",
    ),
    memory_file: Optional[Path] = typer.Option(
        None,
        "--memory",
        help="Path to agent memory file",
    ),
    trace_file: Optional[Path] = typer.Option(
        None,
        "--trace",
        help="Save agent action trace to file",
    ),
):
    """
    🧠 Run the SMART classification agent.
    
    The smart agent is autonomous and self-improving:
    
    [bold]Features:[/bold]
    - 📊 Analyzes your data to find optimal settings
    - 🎯 Auto-detects the best number of clusters
    - ✅ Validates results and refines if needed
    - 🔍 Detects outliers that don't fit well
    - 🧠 Learns from past runs (persistent memory)
    - ⚙️  Auto-splits large clusters, merges similar ones
    
    [bold]Examples:[/bold]
    
        [dim]# Run the smart agent[/dim]
        $ ticket-classify smart tickets.csv -o results.json
        
        [dim]# Run quietly (minimal output)[/dim]
        $ ticket-classify smart tickets.csv -q
        
        [dim]# Save action trace for debugging[/dim]
        $ ticket-classify smart tickets.csv --trace agent_trace.json
    """
    setup_logging(verbose=False)
    
    try:
        from src.llm_providers.factory import create_provider
        from src.llm_providers.base import LLMConfig
        from src.agent.smart_agent import SmartClassificationAgent
        import json
        
        # Setup
        config = LLMConfig(model=model or "mistral", temperature=0.3)
        llm_provider = create_provider(provider, config)
        
        # Create agent
        memory_path = str(memory_file) if memory_file else ".smart_agent_memory.json"
        agent = SmartClassificationAgent(
            provider=llm_provider,
            memory_path=memory_path,
            verbose=not quiet,
        )
        
        # Load tickets
        loader = TicketDataLoader()
        tickets = loader.load_csv(str(csv_file))
        
        if not quiet:
            console.print(f"\n[bold cyan]🧠 Smart Classification Agent[/bold cyan]")
            console.print(f"Provider: [yellow]{provider.value}[/yellow] | Model: [yellow]{config.model}[/yellow]")
            console.print(f"Input: [green]{csv_file}[/green] ({len(tickets)} tickets)")
            console.print()
        
        # Run agent
        result = agent.classify(tickets)
        
        # Save trace if requested
        if trace_file:
            trace = agent.get_action_trace()
            with open(trace_file, 'w') as f:
                json.dump(trace, f, indent=2)
            if not quiet:
                console.print(f"\n[dim]Action trace saved to {trace_file}[/dim]")
        
        # Format and output results
        formatter = OutputFormatter()
        
        if output_file:
            formatter.format(result, output_format, str(output_file))
            console.print(f"\n[green]✓ Results saved to {output_file}[/green]")
        
        if output_format == OutputFormat.TABLE or output_file:
            formatter.print_result(result)
        else:
            output = formatter.format(result, output_format)
            console.print(output)
        
        # Summary
        console.print(f"\n[bold green]✓ Smart Agent complete![/bold green]")
        console.print(f"  Themes identified: {len(result.themes)}")
        console.print(f"  Actions taken: {len(agent.actions)}")
        if result.quality_report:
            level = result.quality_report.quality_level.value
            score = result.quality_report.overall_score
            color = {"excellent": "green", "good": "cyan", "fair": "yellow", "poor": "red"}.get(level, "white")
            console.print(f"  Quality: [{color}]{score:.0%} ({level.upper()})[/{color}]")
        console.print(f"  Memory: [dim]{memory_path}[/dim]")
        
    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        import traceback
        traceback.print_exc()
        raise typer.Exit(1)


@app.command()
def config(
    show: bool = typer.Option(
        True,
        "--show/--init",
        help="Show current config or initialize a new config file",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output path for config file (default: config.yaml)",
    ),
):
    """
    Show current configuration or create a config file.
    
    Examples:
        ticket-classify config --show      # Show current config
        ticket-classify config --init      # Create config.yaml from defaults
    """
    from src.config import get_config
    import json
    
    if show:
        # Show current config
        cfg = get_config()
        console.print("\n[bold cyan]📋 Current Configuration[/bold cyan]\n")
        console.print(json.dumps(cfg.to_dict(), indent=2))
        
        # Check if config file exists
        from pathlib import Path
        if Path("config.yaml").exists():
            console.print("\n[dim]Loaded from: config.yaml[/dim]")
        else:
            console.print("\n[dim]Using defaults (no config.yaml found)[/dim]")
            console.print("[dim]Run 'ticket-classify config --init' to create one[/dim]")
    else:
        # Create config file
        import shutil
        src = Path(__file__).parent.parent / "config.yaml.example"
        dst = output or Path("config.yaml")
        
        if dst.exists():
            console.print(f"[yellow]⚠️  {dst} already exists[/yellow]")
            if not typer.confirm("Overwrite?"):
                raise typer.Exit(0)
        
        shutil.copy(src, dst)
        console.print(f"[green]✓ Created {dst}[/green]")
        console.print("[dim]Edit this file to customize your settings[/dim]")


@app.command()
def memory(
    action: str = typer.Argument(
        "show",
        help="Action: show, clear, export, themes",
    ),
    memory_file: Path = typer.Option(
        ".agent_memory.json",
        "--file", "-f",
        help="Path to memory file",
    ),
    output: Optional[Path] = typer.Option(
        None,
        "--output", "-o",
        help="Output path for export",
    ),
):
    """
    View and manage agent memory.
    
    Actions:
        show    - Display memory stats and recent runs
        clear   - Clear all memory (with confirmation)
        export  - Export memory to file
        themes  - List learned themes
    
    [bold]Examples:[/bold]
    
        $ ticket-classify memory show
        $ ticket-classify memory themes
        $ ticket-classify memory export -o backup.json
        $ ticket-classify memory clear
    """
    from src.agent.memory import AgentMemory
    
    mem = AgentMemory(str(memory_file))
    
    if action == "show":
        stats = mem.get_stats()
        console.print("\n[bold cyan]🧠 Agent Memory[/bold cyan]")
        console.print(f"File: [dim]{memory_file}[/dim]\n")
        
        console.print("[bold]Statistics:[/bold]")
        console.print(f"  Total runs: {stats.get('total_runs', 0)}")
        console.print(f"  Tickets classified: {stats.get('total_tickets_classified', 0)}")
        console.print(f"  Learned themes: {stats.get('learned_themes_count', 0)}")
        console.print(f"  Feedback entries: {stats.get('feedback_count', 0)}")
        
        recent = mem.get_recent_runs(limit=3)
        if recent:
            console.print("\n[bold]Recent Runs:[/bold]")
            for run in recent:
                console.print(f"  • {run.get('timestamp', 'Unknown')[:19]} - "
                            f"{run.get('theme_count', 0)} themes, "
                            f"{run.get('total_tickets', 0)} tickets")
    
    elif action == "themes":
        themes = mem.get_effective_themes(min_usage=1)
        console.print("\n[bold cyan]📚 Learned Themes[/bold cyan]\n")
        
        if not themes:
            console.print("[dim]No themes learned yet. Run the agent to build memory.[/dim]")
        else:
            from rich.table import Table
            table = Table(show_header=True, header_style="bold")
            table.add_column("Theme", style="cyan")
            table.add_column("Times Used", justify="right")
            table.add_column("Total Tickets", justify="right")
            
            for theme in themes[:20]:
                table.add_row(
                    theme["name"],
                    str(theme["times_used"]),
                    str(theme["total_tickets"]),
                )
            
            console.print(table)
    
    elif action == "clear":
        if typer.confirm("⚠️  This will delete all agent memory. Continue?"):
            mem.clear()
            console.print("[green]✓ Memory cleared[/green]")
        else:
            console.print("[dim]Cancelled[/dim]")
    
    elif action == "export":
        export_path = output or Path("agent_memory_export.json")
        mem.export(str(export_path))
        console.print(f"[green]✓ Memory exported to {export_path}[/green]")
    
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        console.print("Valid actions: show, clear, export, themes")
        raise typer.Exit(1)


@app.command()
def health(
    provider: ProviderType = typer.Option(
        ProviderType.OLLAMA,
        "--provider", "-p",
        help="Provider to check",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model", "-m",
        help="Model to verify availability",
    ),
):
    """
    Check if the LLM provider is running and healthy.
    
    For Ollama, verifies the server is running and the model is available.
    """
    console.print(f"\n[bold cyan]🔍 Health Check[/bold cyan]")
    console.print(f"Provider: [yellow]{provider.value}[/yellow]")
    
    if provider == ProviderType.OLLAMA:
        from src.llm_providers.ollama_provider import OllamaProvider
        from src.llm_providers.base import LLMConfig
        
        config = LLMConfig(model=model or "llama3.2")
        ollama = OllamaProvider(config)
        
        result = ollama.health_check()
        
        if result["healthy"]:
            console.print(f"\n[green]✓ {result['message']}[/green]")
            if "models" in result:
                console.print("\n[dim]Available models:[/dim]")
                for m in result["models"][:10]:
                    console.print(f"  • {m}")
        else:
            console.print(f"\n[red]✗ {result['message']}[/red]")
            console.print("\n[dim]To start Ollama:[/dim]")
            console.print("  $ ollama serve")
            console.print("\n[dim]To pull a model:[/dim]")
            console.print("  $ ollama pull phi3:mini")
            raise typer.Exit(1)
    else:
        console.print(f"\n[yellow]Health check for {provider.value} requires API key verification.[/yellow]")
        console.print("Use --api-key or set environment variable to test connectivity.")


@app.command()
def merge(
    result_files: List[Path] = typer.Argument(
        ...,
        help="JSON result files to merge",
    ),
    output_file: Path = typer.Option(
        ...,
        "--output", "-o",
        help="Output file for merged categories",
    ),
):
    """
    Merge categories from multiple runs into a single consolidated file.
    
    Useful for creating a master category file from multiple classification runs.
    The merged file contains all unique categories (no tickets, just definitions).
    
    [bold]Example:[/bold]
    
        $ ticket-classify merge week1.json week2.json week3.json -o master_categories.json
    """
    from src.agent.classifier import ClassificationResult
    
    if len(result_files) < 1:
        console.print("[red]Error: Need at least 1 result file to merge[/red]")
        raise typer.Exit(1)
    
    console.print(f"\n[bold cyan]🔀 Merging Categories[/bold cyan]")
    console.print(f"Input files: {len(result_files)}\n")
    
    try:
        # Load all results
        results = []
        for f in result_files:
            if not f.exists():
                console.print(f"[red]Error: File not found: {f}[/red]")
                raise typer.Exit(1)
            results.append(ClassificationResult.from_json_file(str(f)))
        
        # Merge
        merged = ComparisonEngine.merge_categories(results)
        
        # Save
        Path(output_file).write_text(merged.to_json())
        
        console.print(f"[green]✓ Merged {len(merged.themes)} unique categories[/green]")
        console.print(f"[green]✓ Saved to {output_file}[/green]")
        
        # List categories
        console.print("\n[bold]Categories:[/bold]")
        for theme in sorted(merged.themes, key=lambda t: t.name):
            console.print(f"  • {theme.name}")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()

