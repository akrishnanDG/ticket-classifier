"""Output formatting for classification results."""

import json
import csv
from enum import Enum
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich import box

from ..agent import ClassificationResult, Theme


class OutputFormat(str, Enum):
    """Supported output formats."""
    
    TABLE = "table"
    JSON = "json"
    CSV = "csv"
    MARKDOWN = "markdown"


class OutputFormatter:
    """Formats classification results for various output targets."""
    
    def __init__(self):
        self.console = Console()
    
    def format(
        self,
        result: ClassificationResult,
        format_type: OutputFormat = OutputFormat.TABLE,
        output_file: Optional[str] = None,
    ) -> str:
        """
        Format classification results.
        
        Args:
            result: The classification result to format
            format_type: Output format type
            output_file: Optional file path to write output
            
        Returns:
            Formatted string representation
        """
        formatters = {
            OutputFormat.TABLE: self._format_table,
            OutputFormat.JSON: self._format_json,
            OutputFormat.CSV: self._format_csv,
            OutputFormat.MARKDOWN: self._format_markdown,
        }
        
        output = formatters[format_type](result)
        
        if output_file:
            Path(output_file).write_text(output)
        
        return output
    
    def print_result(self, result: ClassificationResult) -> None:
        """Print a rich formatted result to the console."""
        # Header
        self.console.print()
        
        mode_str = f"Mode: {result.run_mode}" if result.run_mode else ""
        header_text = f"[bold cyan]Ticket Classification Results[/bold cyan]\n"
        header_text += f"Provider: {result.provider} | Model: {result.model}"
        if mode_str:
            header_text += f" | {mode_str}"
        header_text += f"\nTimestamp: {result.timestamp}"
        
        self.console.print(Panel(header_text, box=box.DOUBLE))
        
        # Summary stats
        self.console.print()
        self.console.print(f"[bold]Total Tickets:[/bold] {result.total_tickets}")
        self.console.print(f"[bold]Themes Identified:[/bold] {len(result.themes)}")
        
        # Guided mode stats
        if result.run_mode == "guided":
            self.console.print(f"[bold]Predefined Categories:[/bold] {result.categories_predefined}")
            if result.categories_new > 0:
                self.console.print(f"[bold]New Categories Discovered:[/bold] [cyan]{result.categories_new}[/cyan]")
        
        # Quality metrics panel (if available)
        if result.quality_report:
            self._print_quality_metrics(result.quality_report)
        
        # Themes table
        table = Table(
            title="Classification Themes",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold magenta",
        )
        
        table.add_column("Theme", style="cyan", width=28)
        table.add_column("Description", style="white", width=40)
        table.add_column("Tickets", justify="center", style="green", width=8)
        table.add_column("Conf", justify="center", width=6)
        table.add_column("Ticket IDs", style="dim", width=35)
        
        # Sort themes by ticket count (descending)
        sorted_themes = sorted(result.themes, key=lambda t: t.ticket_count, reverse=True)
        
        for theme in sorted_themes:
            # Theme name with NEW indicator
            theme_name = theme.name
            if theme.is_new:
                theme_name = f"[cyan]✨ {theme.name}[/cyan]"
            
            # Truncate ticket IDs display if too long
            ticket_ids_str = ", ".join(theme.ticket_ids[:4])
            if len(theme.ticket_ids) > 4:
                ticket_ids_str += f", ... (+{len(theme.ticket_ids) - 4})"
            
            # Average confidence
            avg_conf = theme.avg_confidence
            if avg_conf > 0:
                conf_str = f"{avg_conf:.0%}"
                if avg_conf >= 0.8:
                    conf_str = f"[green]{conf_str}[/green]"
                elif avg_conf >= 0.6:
                    conf_str = f"[yellow]{conf_str}[/yellow]"
                else:
                    conf_str = f"[red]{conf_str}[/red]"
            else:
                conf_str = "[dim]-[/dim]"
            
            table.add_row(
                theme_name,
                theme.description[:80] + "..." if len(theme.description) > 80 else theme.description,
                str(theme.ticket_count),
                conf_str,
                ticket_ids_str,
            )
        
        self.console.print()
        self.console.print(table)
        
        # Analysis notes
        if result.analysis_notes:
            self.console.print()
            self.console.print(
                Panel(
                    result.analysis_notes,
                    title="Analysis Notes",
                    box=box.SIMPLE,
                )
            )
        
        # Recommendations (if available)
        if result.quality_report and result.quality_report.recommendations:
            self.console.print()
            self.console.print("[bold]Recommendations:[/bold]")
            for rec in result.quality_report.recommendations:
                self.console.print(f"  {rec}")
        
        self.console.print()
    
    def _print_quality_metrics(self, report) -> None:
        """Print quality metrics panel."""
        # Determine color based on quality level
        level_colors = {
            "excellent": "green",
            "good": "cyan",
            "fair": "yellow",
            "poor": "red",
        }
        color = level_colors.get(report.quality_level.value, "white")
        
        # Quality scores table
        scores_table = Table(
            title="Quality Metrics",
            box=box.SIMPLE,
            show_header=True,
            header_style="bold",
            padding=(0, 1),
        )
        
        scores_table.add_column("Metric", style="white")
        scores_table.add_column("Score", justify="center")
        scores_table.add_column("Description", style="dim")
        
        # Add score rows with visual indicators
        def score_bar(score: float) -> str:
            filled = int(score * 10)
            bar = "█" * filled + "░" * (10 - filled)
            if score >= 0.8:
                return f"[green]{bar}[/green] {score:.0%}"
            elif score >= 0.6:
                return f"[yellow]{bar}[/yellow] {score:.0%}"
            else:
                return f"[red]{bar}[/red] {score:.0%}"
        
        scores_table.add_row(
            "[bold]Overall[/bold]",
            f"[bold {color}]{report.overall_score:.0%}[/bold {color}]",
            f"Quality: {report.quality_level.value.upper()}",
        )
        scores_table.add_row(
            "Coverage",
            score_bar(report.coverage_score),
            "All tickets assigned",
        )
        scores_table.add_row(
            "Balance (info)",
            score_bar(report.balance_score),
            "Distribution (not scored - clustering is normal)",
        )
        scores_table.add_row(
            "Granularity",
            score_bar(report.granularity_score),
            "Appropriate number of themes",
        )
        scores_table.add_row(
            "Consistency",
            score_bar(report.consistency_score),
            "No duplicate assignments",
        )
        
        self.console.print()
        self.console.print(scores_table)
        
        # Distribution stats
        self.console.print()
        self.console.print(
            f"[dim]Theme sizes: min={report.min_theme_size}, "
            f"avg={report.avg_theme_size:.1f}, max={report.max_theme_size} | "
            f"Singleton themes: {report.singleton_themes} | "
            f"Largest theme: {report.dominant_theme_ratio:.0%}[/dim]"
        )
    
    def _format_table(self, result: ClassificationResult) -> str:
        """Format as ASCII table."""
        lines = []
        lines.append("=" * 80)
        lines.append("TICKET CLASSIFICATION RESULTS")
        lines.append("=" * 80)
        lines.append(f"Provider: {result.provider} | Model: {result.model}")
        lines.append(f"Total Tickets: {result.total_tickets}")
        lines.append(f"Themes Identified: {len(result.themes)}")
        
        # Quality metrics section
        if result.quality_report:
            qr = result.quality_report
            lines.append("-" * 80)
            lines.append("QUALITY METRICS")
            lines.append(f"  Overall Score: {qr.overall_score:.0%} ({qr.quality_level.value.upper()})")
            lines.append(f"  Coverage: {qr.coverage_score:.0%}")
            lines.append(f"  Granularity: {qr.granularity_score:.0%} | Consistency: {qr.consistency_score:.0%}")
            lines.append(f"  Theme sizes: min={qr.min_theme_size}, avg={qr.avg_theme_size:.1f}, max={qr.max_theme_size}")
        
        lines.append("-" * 80)
        
        sorted_themes = sorted(result.themes, key=lambda t: t.ticket_count, reverse=True)
        
        for theme in sorted_themes:
            lines.append(f"\n[{theme.name}] ({theme.ticket_count} tickets)")
            lines.append(f"  Description: {theme.description}")
            lines.append(f"  Tickets: {', '.join(theme.ticket_ids)}")
        
        lines.append("\n" + "=" * 80)
        if result.analysis_notes:
            lines.append(f"Notes: {result.analysis_notes}")
        
        # Recommendations
        if result.quality_report and result.quality_report.recommendations:
            lines.append("\nRECOMMENDATIONS:")
            for rec in result.quality_report.recommendations:
                lines.append(f"  {rec}")
        
        return "\n".join(lines)
    
    def _format_json(self, result: ClassificationResult) -> str:
        """Format as JSON."""
        return result.to_json(indent=2)
    
    def _format_csv(self, result: ClassificationResult) -> str:
        """Format as CSV (one row per theme)."""
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Header
        writer.writerow(["Theme Name", "Description", "Ticket Count", "Ticket IDs"])
        
        for theme in result.themes:
            writer.writerow([
                theme.name,
                theme.description,
                theme.ticket_count,
                ";".join(theme.ticket_ids),
            ])
        
        return output.getvalue()
    
    def _format_markdown(self, result: ClassificationResult) -> str:
        """Format as Markdown."""
        lines = []
        lines.append("# Ticket Classification Results\n")
        lines.append(f"**Provider:** {result.provider}  ")
        lines.append(f"**Model:** {result.model}  ")
        lines.append(f"**Timestamp:** {result.timestamp}  ")
        lines.append(f"**Total Tickets:** {result.total_tickets}  ")
        lines.append(f"**Themes Identified:** {len(result.themes)}\n")
        
        # Quality metrics section
        if result.quality_report:
            qr = result.quality_report
            lines.append("---\n")
            lines.append("## Quality Metrics\n")
            lines.append(f"| Metric | Score | Rating |")
            lines.append(f"|--------|-------|--------|")
            lines.append(f"| **Overall** | {qr.overall_score:.0%} | {qr.quality_level.value.upper()} |")
            lines.append(f"| Coverage | {qr.coverage_score:.0%} | {'✅' if qr.coverage_score >= 0.95 else '⚠️'} |")
            lines.append(f"| Balance (info) | {qr.balance_score:.0%} | - |")
            lines.append(f"| Granularity | {qr.granularity_score:.0%} | {'✅' if qr.granularity_score >= 0.7 else '⚠️'} |")
            lines.append(f"| Consistency | {qr.consistency_score:.0%} | {'✅' if qr.consistency_score >= 0.95 else '⚠️'} |")
            lines.append("")
            lines.append(f"**Statistics:** Theme sizes: min={qr.min_theme_size}, avg={qr.avg_theme_size:.1f}, max={qr.max_theme_size}\n")
            
            if qr.recommendations:
                lines.append("### Recommendations\n")
                for rec in qr.recommendations:
                    lines.append(f"- {rec}")
                lines.append("")
        
        lines.append("---\n")
        lines.append("## Themes\n")
        
        sorted_themes = sorted(result.themes, key=lambda t: t.ticket_count, reverse=True)
        
        for theme in sorted_themes:
            lines.append(f"### {theme.name}\n")
            lines.append(f"**Ticket Count:** {theme.ticket_count}  ")
            lines.append(f"**Description:** {theme.description}\n")
            lines.append("**Tickets:**")
            for ticket_id in theme.ticket_ids:
                lines.append(f"- {ticket_id}")
            lines.append("")
        
        if result.analysis_notes:
            lines.append("---\n")
            lines.append("## Analysis Notes\n")
            lines.append(result.analysis_notes)
        
        return "\n".join(lines)

