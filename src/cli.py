#!/usr/bin/env python
"""
MLX Inference CLI - Complete command-line interface for MLX inference engine.
"""

import typer
import json
import sys
import time
import logging
import yaml
from pathlib import Path
from typing import Optional, List
from enum import Enum
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.syntax import Syntax
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt, Confirm
from rich.live import Live
from rich.text import Text

from .model_manager import ModelManager
from .inference_engine import InferenceEngine
from .session_manager import SessionManager
from .system_prompt_manager import SystemPromptManager

app = typer.Typer(
    name="mlx",
    help="MLX Inference CLI - Local LLM inference on Apple Silicon",
    add_completion=True,
    rich_markup_mode="rich"
)

console = Console()

_manager = None
_engine = None
_session_manager = None
_system_prompt_manager = None

def get_manager() -> ModelManager:
    global _manager
    if _manager is None:
        _manager = ModelManager()
    return _manager

def get_engine() -> InferenceEngine:
    global _engine
    if _engine is None:
        _engine = InferenceEngine(get_manager())
    return _engine

def get_session_manager() -> SessionManager:
    global _session_manager
    if _session_manager is None:
        _session_manager = SessionManager()
    return _session_manager

def get_system_prompt_manager() -> SystemPromptManager:
    global _system_prompt_manager
    if _system_prompt_manager is None:
        _system_prompt_manager = SystemPromptManager()
    return _system_prompt_manager

class OutputFormat(str, Enum):
    text = "text"
    json = "json"
    pretty = "pretty"

@app.command()
def info(
    format: OutputFormat = typer.Option(OutputFormat.pretty, "--format", "-f", help="Output format")
):
    """Show MLX inference system information."""
    manager = get_manager()
    
    info_data = {
        "name": "MLX Inference CLI",
        "version": "0.1.0",
        "models": list(manager.models.keys()),
        "current_model": getattr(manager, 'current_model_id', None),
        "models_directory": str(manager.models_dir),
        "config_path": str(manager.config_path)
    }
    
    if format == OutputFormat.json:
        console.print_json(data=info_data)
    elif format == OutputFormat.text:
        for key, value in info_data.items():
            console.print(f"{key}: {value}")
    else:
        panel = Panel.fit(
            f"[bold cyan]MLX Inference System[/bold cyan]\n\n"
            f"Version: [green]{info_data['version']}[/green]\n"
            f"Models Available: [yellow]{len(info_data['models'])}[/yellow]\n"
            f"Current Model: [magenta]{info_data['current_model'] or 'None'}[/magenta]\n"
            f"Config: {info_data['config_path']}",
            title="System Info",
            border_style="blue"
        )
        console.print(panel)

@app.command()
def models(
    format: OutputFormat = typer.Option(OutputFormat.pretty, "--format", "-f", help="Output format"),
    detailed: bool = typer.Option(False, "--detailed", "-d", help="Show detailed information")
):
    """List all available models."""
    manager = get_manager()
    models_info = manager.list_models()
    current_model = getattr(manager, 'current_model_id', None)
    
    if format == OutputFormat.json:
        output = {
            "models": models_info,
            "current_model": current_model
        }
        console.print_json(data=output)
        
    elif format == OutputFormat.text:
        for model_id, info in models_info.items():
            status = "[LOADED]" if model_id == current_model else ""
            console.print(f"{model_id}: {info['name']} {status}")
            if detailed:
                console.print(f"  Downloaded: {info['downloaded']}")
                console.print(f"  Quantization: {info['quantization']['bits']}-bit")
                console.print(f"  Context: {info['context_length']}")
                console.print(f"  Size: {info['size_gb']} GB")
                
    else:
        table = Table(title="Available Models", show_header=True, header_style="bold magenta")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Name", style="green")
        table.add_column("Status", style="yellow")
        table.add_column("Quantization", style="blue")
        table.add_column("Context", style="white")
        
        if detailed:
            table.add_column("Size", style="red")
            table.add_column("Source", style="magenta")
            table.add_column("Description", style="dim")
        
        for model_id, info in models_info.items():
            status = "✓ Loaded" if model_id == current_model else ("Downloaded" if info['downloaded'] else "Not Downloaded")
            
            row = [
                model_id,
                info['name'],
                status,
                f"{info['quantization']['bits']}-bit",
                str(info['context_length'])
            ]
            
            if detailed:
                model_config = manager.models[model_id]
                prefer_source = model_config.get('prefer_source', 'mlx')
                has_mlx = 'mlx_repo' in model_config
                has_hf = 'hf_repo' in model_config
                source_info = f"{prefer_source}"
                if has_mlx and has_hf:
                    source_info += " (both available)"
                elif has_mlx:
                    source_info += " (MLX only)"
                elif has_hf:
                    source_info += " (HF only)"
                
                row.extend([
                    f"{info['size_gb']} GB",
                    source_info,
                    info.get('description', '')[:50] + "..." if len(info.get('description', '')) > 50 else info.get('description', '')
                ])
            
            table.add_row(*row)
        
        console.print(table)

@app.command()
def load(
    model_id: str = typer.Argument(..., help="Model ID to load"),
    compile: bool = typer.Option(True, "--compile/--no-compile", help="Compile model for performance"),
    force: bool = typer.Option(False, "--force", "-f", help="Force reload if already loaded"),
    preset: Optional[str] = typer.Option(None, "--preset", "-p", help="Performance preset (fast/balanced/maximum)")
):
    """Load a specific model into memory."""
    manager = get_manager()
    
    if getattr(manager, 'current_model_id', None) == model_id and not force:
        console.print(f"[yellow]Model {model_id} is already loaded[/yellow]")
        return
    
    try:
        manager.load_model(model_id, compile=compile, preset=preset)
        
    except Exception as e:
        console.print(f"[red]Error loading model: {e}[/red]")
        raise typer.Exit(1)

@app.command()
def stream(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model to use"),
    max_tokens: int = typer.Option(512, "--max-tokens", "-t", help="Maximum tokens to generate"),
    temperature: float = typer.Option(0.7, "--temperature", help="Temperature (0.0-1.0)"),
    top_p: float = typer.Option(0.9, "--top-p", help="Top-p sampling"),
    top_k: int = typer.Option(40, "--top-k", help="Top-k sampling"),
    repetition_penalty: float = typer.Option(1.1, "--repetition-penalty", help="Repetition penalty"),
    system_prompt: str = typer.Option("default", "--system", help="System prompt preset (default/coding/creative/academic) or custom text"),
    show_tokens: bool = typer.Option(False, "--show-tokens", help="Show individual tokens")
):
    """Start an interactive streaming chat session."""
    
    engine = get_engine()
    manager = get_manager()
    session_manager = get_session_manager()
    
    system_prompt_manager = get_system_prompt_manager()
    final_system_prompt, prompt_source = system_prompt_manager.get_system_prompt(system_prompt)
    
    if model:
        console.print(f"[cyan]Loading {model}...[/cyan]")
        try:
            manager.load_model(model)
        except Exception as e:
            console.print(f"[red]Error loading model: {e}[/red]")
            return
    elif not manager.current_model:
        auto_model = manager.auto_select_model()
        if auto_model:
            console.print(f"[cyan]Loading default model {auto_model}...[/cyan]")
            manager.load_model(auto_model)
        else:
            console.print("[red]No models available. Please download a model first.[/red]")
            return
    
    session = session_manager.create_session(
        session_type="streaming",
        model_id=manager.current_model_id,
        system_prompt=final_system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        preset=system_prompt if system_prompt in system_prompt_manager.get_available_presets() else None,
        show_tokens=show_tokens
    )
    
    console.print(f"[green]✓ Interactive streaming ready with {manager.current_model_id}[/green]")
    console.print("[dim]Commands: 'exit' to quit, 'clear' to clear history, 'model <id>' to switch, 'info' for session details[/dim]")
    if final_system_prompt:
        console.print(f"[dim]System prompt: {prompt_source} - {final_system_prompt[:50]}{'...' if len(final_system_prompt) > 50 else ''}[/dim]")
    console.print("")
    
    try:
        while True:
            try:
                user_input = Prompt.ask("[bold blue]You[/bold blue]")
                
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    session_manager.save_session()
                    console.print("[yellow]Goodbye![/yellow]")
                    break
                    
                elif user_input.lower() == 'clear':
                    session_manager.clear_session_history()
                    console.print("[yellow]History cleared[/yellow]")
                    continue
                    
                elif user_input.lower().startswith('model '):
                    new_model = user_input[6:].strip()
                    try:
                        console.print(f"[cyan]Switching to {new_model}...[/cyan]")
                        manager.load_model(new_model)
                        session.model_id = new_model
                        console.print(f"[green]✓ Now using {new_model}[/green]")
                    except Exception as e:
                        console.print(f"[red]Error: {e}[/red]")
                    continue
                
                elif user_input.lower() == 'save':
                    session_manager.save_session()
                    continue
                    
                elif user_input.lower() == 'info':
                    info = session_manager.get_session_info()
                    console.print(f"[cyan]Session ID: {info['session_id']}[/cyan]")
                    console.print(f"[cyan]Model: {info['model']}[/cyan]")
                    console.print(f"[cyan]Exchanges: {info['exchanges']}[/cyan]")
                    console.print(f"[cyan]Temperature: {info['temperature']}[/cyan]")
                    console.print(f"[cyan]Max tokens: {info['max_tokens']}[/cyan]")
                    console.print(f"[cyan]Show tokens: {info.get('show_tokens', False)}[/cyan]")
                    console.print(f"[cyan]Saving to: {info['file_path']}[/cyan]")
                    continue
                    
                elif user_input.lower() == 'help':
                    console.print("[yellow]Available commands:[/yellow]")
                    console.print("  [cyan]exit[/cyan] - End session")
                    console.print("  [cyan]clear[/cyan] - Clear conversation history")
                    console.print("  [cyan]model <name>[/cyan] - Switch to different model")
                    console.print("  [cyan]save[/cyan] - Save session now")
                    console.print("  [cyan]info[/cyan] - Show session details")
                    console.print("  [cyan]help[/cyan] - Show this help")
                    continue
                
                recent_history = session_manager.load_existing_history()[-10:]
                
                full_prompt = ""
                if final_system_prompt:
                    full_prompt = f"{final_system_prompt}\n\n"
                
                for h in recent_history:
                    full_prompt += f"User: {h['user']}\nMLX: {h['assistant']}\n\n"
                
                full_prompt += f"User: {user_input}\nMLX:"
                
                console.print("[bold green]MLX:[/bold green] ", end="")
                
                response_text = ""
                start_time = time.time()
                token_count = 0
                
                with console.status("[dim]Processing...[/dim]", spinner="dots"):
                    stream_iter = engine.stream_generate(
                        prompt=full_prompt,
                        model_id=model,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        repetition_penalty=repetition_penalty
                    )
                    
                    try:
                        first_token = next(stream_iter)
                    except StopIteration:
                        console.print("[yellow]No response generated[/yellow]")
                        continue
                
                if show_tokens:
                    console.print(f"[{first_token}]", style="dim yellow", end="")
                    console.print(first_token, style="green", end="")
                else:
                    console.print(first_token, style="green", end="")
                
                sys.stdout.flush()
                response_text += first_token
                token_count += 1
                
                for token in stream_iter:
                    if show_tokens:
                        console.print(f"[{token}]", style="dim yellow", end="")
                        console.print(token, style="green", end="")
                    else:
                        console.print(token, style="green", end="")
                    
                    sys.stdout.flush()
                    response_text += token
                    token_count += 1
                
                elapsed = time.time() - start_time
                console.print(f"\n[dim]({token_count} tokens, {elapsed:.2f}s, {token_count/elapsed:.1f} tok/s)[/dim]\n")
                
                session_manager.save_exchange(
                    user_input=user_input,
                    assistant_response=response_text,
                    response_time=elapsed,
                    token_count=token_count,
                    tokens_per_second=round(token_count/elapsed, 2)
                )
                
            except KeyboardInterrupt:
                console.print("\n[yellow]Use 'exit' to quit or press Ctrl+C again to force exit[/yellow]")
                try:
                    user_input = Prompt.ask("[bold blue]You[/bold blue]", default="exit")
                    if user_input.lower() in ['exit', 'quit', 'bye', '']:
                        session_manager.save_session()
                        console.print("[yellow]Goodbye![/yellow]")
                        break
                except KeyboardInterrupt:
                    console.print("\n[yellow]Forcing exit...[/yellow]")
                    session_manager.save_session()
                    break
            except Exception as e:
                console.print(f"\n[red]Error during streaming: {e}[/red]\n")
                
    except KeyboardInterrupt:
        console.print("\n[yellow]Streaming session interrupted[/yellow]")
    finally:
        session_manager.save_session()

@app.command()
def health(
    format: OutputFormat = typer.Option(OutputFormat.pretty, "--format", "-f", help="Output format")
):
    """Check system health status."""
    manager = get_manager()
    engine = get_engine()
    
    health_data = {
        "status": "healthy",
        "model_loaded": manager.current_model is not None,
        "current_model": getattr(manager, 'current_model_id', None),
        "memory_usage": manager.get_memory_usage(),
        "generation_count": engine.generation_count
    }
    
    if format == OutputFormat.json:
        console.print_json(data=health_data)
    elif format == OutputFormat.text:
        for key, value in health_data.items():
            console.print(f"{key}: {value}")
    else:
        status_color = "green" if health_data["model_loaded"] else "yellow"
        memory_info = health_data.get("memory_usage", {})
        memory_str = f"{memory_info.get('active_gb', 0):.2f} GB" if memory_info else "N/A"
        
        panel = Panel(
            f"Status: [{status_color}]{health_data['status']}[/{status_color}]\n"
            f"Model Loaded: {health_data['model_loaded']}\n"
            f"Current Model: {health_data['current_model'] or 'None'}\n"
            f"Memory Usage: {memory_str}\n"
            f"Generations: {health_data['generation_count']}",
            title="System Health",
            border_style=status_color
        )
        console.print(panel)

@app.command()
def unload():
    """Unload the current model from memory."""
    manager = get_manager()
    
    if not manager.current_model:
        console.print("[yellow]No model currently loaded[/yellow]")
        return
    
    model_id = manager.current_model_id
    manager.unload_model()
    console.print(f"[green]✓ Model {model_id} unloaded[/green]")

@app.command()
def download(
    model_id: str = typer.Argument(..., help="Model ID to download"),
    force: bool = typer.Option(False, "--force", "-f", help="Force re-download"),
    source: Optional[str] = typer.Option(None, "--source", "-s", help="Preferred source: mlx, hf, or auto")
):
    """Download a model without loading it."""
    manager = get_manager()
    
    if source and source not in ["mlx", "hf", "auto"]:
        console.print(f"[red]Invalid source: {source}. Must be 'mlx', 'hf', or 'auto'[/red]")
        raise typer.Exit(1)
    
    try:
        path = manager.download_model(model_id, force=force, prefer_source=source)
        console.print(f"[green]✓ Model downloaded to: {path}[/green]")
        
        model_info = manager.get_model_info(model_id)
        console.print(f"[dim]Size: {model_info['size_gb']} GB[/dim]")
        
    except Exception as e:
        console.print(f"[red]Error downloading model: {e}[/red]")
        raise typer.Exit(1)

@app.command()
def chat(
    prompt: str = typer.Argument(..., help="Question to ask"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model to use"),
    max_tokens: int = typer.Option(512, "--max-tokens", "-t", help="Maximum tokens"),
    temperature: float = typer.Option(0.7, "--temperature", help="Temperature"),
    format: OutputFormat = typer.Option(OutputFormat.pretty, "--format", "-f", help="Output format"),
    save: Optional[Path] = typer.Option(None, "--save", "-s", help="Save Q&A to file"),
    system_prompt: str = typer.Option("default", "--system", help="System prompt preset (default/coding/creative/academic) or custom text"),
):
    """Ask a single question and get an answer (Q&A mode)."""
    
    try:
        with open("config/inference.yaml", 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        console.print(f"[yellow]Warning: Could not load config: {e}[/yellow]")
        config = {}
    
    system_prompt_manager = get_system_prompt_manager()
    final_system_prompt, prompt_source = system_prompt_manager.get_system_prompt(system_prompt)
    
    engine = get_engine()
    session_manager = get_session_manager()
    
    try:
        session = session_manager.create_session(
            session_type="chat",
            model_id=model or "auto",
            system_prompt=final_system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            preset=system_prompt if system_prompt in system_prompt_manager.get_available_presets() else None,
        )
        
        console.print(f"[bold cyan]MLX Chat (Q&A Mode)[/bold cyan]")
        if final_system_prompt:
            console.print(f"[dim]System prompt: {prompt_source} - {final_system_prompt[:50]}{'...' if len(final_system_prompt) > 50 else ''}[/dim]")
        
        full_prompt = prompt
        if final_system_prompt:
            full_prompt = f"{final_system_prompt}\n\nUser: {prompt}\n\nMLX:"
        
        with console.status("[bold blue]MLX is thinking...", spinner="dots"):
            start_time = time.time()
            result = engine.generate(
                prompt=full_prompt,
                model_id=model,
                max_tokens=max_tokens,
                temperature=temperature
            )
        
        response = result['response'].strip()
        response_time = time.time() - start_time
        
        session_manager.save_exchange(
            user_input=prompt,
            assistant_response=response,
            response_time=response_time,
            session=session
        )
        
        session_manager.save_session(session)
        
        if save:
            session_manager.save_chat_data(
                question=prompt,
                answer=response,
                response_time=response_time,
                file_path=save,
                session=session
            )
        
        if format == OutputFormat.json:
            output = {
                "question": prompt,
                "answer": response,
                "model": result['model'],
                "system_prompt": final_system_prompt,
                "prompt_source": prompt_source,
                "tokens": {
                    "prompt": result['prompt_tokens'],
                    "response": result['response_tokens'],
                    "total": result['total_tokens']
                },
                "timing": {
                    "response_time": response_time,
                    "tokens_per_second": result['tokens_per_second']
                }
            }
            console.print_json(json.dumps(output, indent=2))
        else:
            console.print(f"\n[bold green]MLX:[/bold green] {response}")
            console.print(f"\n[dim]Model: {result['model']} | "
                         f"Tokens: {result['response_tokens']} | "
                         f"Speed: {result['tokens_per_second']:.1f} tok/s | "
                         f"Time: {response_time:.2f}s[/dim]")
            
    except KeyboardInterrupt:
        console.print("\n[yellow]Chat interrupted by user[/yellow]")
        raise typer.Exit(1)
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

@app.command()
def benchmark(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model to benchmark"),
    prompts: int = typer.Option(5, "--prompts", "-n", help="Number of prompts to test"),
    max_tokens: int = typer.Option(256, "--max-tokens", help="Max tokens per prompt"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Save results to file")
):
    """Run performance benchmarks on a model."""
    
    engine = get_engine()
    manager = get_manager()
    
    if model:
        console.print(f"[cyan]Loading {model} for benchmark...[/cyan]")
        manager.load_model(model)
    elif not manager.current_model:
        auto_model = manager.auto_select_model()
        if auto_model:
            console.print(f"[cyan]Loading default model {auto_model}...[/cyan]")
            manager.load_model(auto_model)
        else:
            console.print("[red]No models available.[/red]")
            return
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Running benchmark...", total=None)
            results = engine.benchmark(
                model_id=manager.current_model_id,
                num_prompts=prompts,
                max_tokens=max_tokens
            )
        
        summary = results['summary']
        table = Table(title=f"Benchmark Results: {results['model']}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Model", results['model'])
        table.add_row("Prompts Tested", str(summary['prompts_tested']))
        table.add_row("Total Tokens", str(summary['total_tokens']))
        table.add_row("Total Time", f"{summary['total_time']}s")
        table.add_row("Avg Tokens/Prompt", f"{summary['avg_tokens_per_prompt']}")
        table.add_row("Avg Time/Prompt", f"{summary['avg_time_per_prompt']}s")
        table.add_row("Avg Speed", f"{summary['avg_tokens_per_second']} tok/s")
        
        console.print(table)
        
        if output:
            output.write_text(json.dumps(results, indent=2))
            console.print(f"[green]Results saved to {output}[/green]")
            
    except Exception as e:
        console.print(f"[red]Benchmark failed: {e}[/red]")
        raise typer.Exit(1)

@app.command()
def history(
    action: str = typer.Argument("list", help="Action: list, show, delete, clean"),
    file_pattern: Optional[str] = typer.Argument(None, help="File pattern or specific file"),
    format: OutputFormat = typer.Option(OutputFormat.pretty, "--format", "-f", help="Output format")
):
    """Manage chat history files."""
    
    history_dir = Path("history")
    
    if not history_dir.exists():
        console.print("[yellow]No history directory found[/yellow]")
        return
    
    if action == "list":
        history_files = list(history_dir.glob("chat_*.json")) + list(history_dir.glob("stream_*.json"))
        
        if not history_files:
            console.print("[yellow]No chat history files found[/yellow]")
            return
        
        if format == OutputFormat.json:
            file_list = []
            for file in sorted(history_files, reverse=True):
                try:
                    with open(file, 'r') as f:
                        data = json.load(f)
                    file_list.append({
                        "filename": file.name,
                        "session_id": data.get("session_id", "unknown"),
                        "session_type": data.get("session_type", "unknown"),
                        "start_time": data.get("start_time", "unknown"),
                        "model": data.get("model", "unknown"),
                        "exchanges": data.get("total_exchanges", len(data.get("messages", [])))
                    })
                except Exception:
                    file_list.append({
                        "filename": file.name,
                        "error": "Could not read file"
                    })
            console.print_json(data=file_list)
            
        else:  # pretty or text
            table = Table(title="Chat History Files", show_header=True)
            table.add_column("File", style="cyan")
            table.add_column("Type", style="white")
            table.add_column("Date/Time", style="green")
            table.add_column("Model", style="yellow")
            table.add_column("Exchanges", style="blue")
            table.add_column("Duration", style="magenta")
            
            for file in sorted(history_files, reverse=True):
                try:
                    with open(file, 'r') as f:
                        data = json.load(f)
                    
                    start_time = data.get("start_time", "")
                    end_time = data.get("end_time", "")
                    
                    if start_time:
                        from datetime import datetime
                        start_dt = datetime.fromisoformat(start_time)
                        formatted_time = start_dt.strftime("%Y-%m-%d %H:%M:%S")
                        
                        duration = "ongoing"
                        if end_time:
                            end_dt = datetime.fromisoformat(end_time)
                            duration_sec = (end_dt - start_dt).total_seconds()
                            duration = f"{int(duration_sec//60)}m {int(duration_sec%60)}s"
                    else:
                        formatted_time = "unknown"
                        duration = "unknown"
                    
                    session_type = data.get("session_type", "chat")
                    if file.name.startswith("stream_"):
                        session_type = "streaming"
                    elif file.name.startswith("chat_"):
                        session_type = "chat"
                    
                    table.add_row(
                        file.name,
                        session_type,
                        formatted_time,
                        data.get("model", "unknown"),
                        str(data.get("total_exchanges", len(data.get("messages", [])))),
                        duration
                    )
                except Exception as e:
                    table.add_row(file.name, "error", "error", "error", "error", str(e))
            
            console.print(table)
    
    elif action == "show":
        if not file_pattern:
            console.print("[red]Please specify a file to show[/red]")
            return
        
        if not file_pattern.endswith('.json'):
            file_pattern += '.json'
        
        file_path = history_dir / file_pattern
        
        if not file_path.exists():
            matches = list(history_dir.glob(f"*{file_pattern}*"))
            if matches:
                file_path = matches[0]
                console.print(f"[dim]Found: {file_path.name}[/dim]")
            else:
                console.print(f"[red]File not found: {file_pattern}[/red]")
                return
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            if format == OutputFormat.json:
                console.print_json(data=data)
            else:
                # Pretty format
                console.print(Panel.fit(
                    f"[bold cyan]Session: {data.get('session_id', 'unknown')}[/bold cyan]\n"
                    f"Model: [yellow]{data.get('model', 'unknown')}[/yellow]\n"
                    f"Start: [green]{data.get('start_time', 'unknown')}[/green]\n"
                    f"Exchanges: [blue]{data.get('total_exchanges', 0)}[/blue]\n"
                    f"System Prompt: [dim]{data.get('system_prompt', 'None')}[/dim]",
                    title="Session Info",
                    border_style="blue"
                ))
                
                messages = data.get("messages", [])
                for i, msg in enumerate(messages):
                    console.print(f"\n[bold blue]User ({i+1}):[/bold blue]")
                    console.print(msg.get("user", ""))
                    console.print(f"\n[bold green]MLX ({i+1}):[/bold green]")
                    console.print(msg.get("assistant", ""))
                    if "response_time" in msg:
                        console.print(f"[dim]({msg['response_time']}s)[/dim]")
                        
        except Exception as e:
            console.print(f"[red]Error reading file: {e}[/red]")
    
    elif action == "delete":
        if not file_pattern:
            console.print("[red]Please specify a file to delete[/red]")
            return
        
        if not file_pattern.endswith('.json'):
            file_pattern += '.json'
            
        file_path = history_dir / file_pattern
        
        if file_path.exists():
            if Confirm.ask(f"Delete {file_path.name}?", default=False):
                file_path.unlink()
                console.print(f"[green]Deleted {file_path.name}[/green]")
            else:
                console.print("[yellow]Cancelled[/yellow]")
        else:
            console.print(f"[red]File not found: {file_pattern}[/red]")
    
    elif action == "clean":
        history_files = list(history_dir.glob("chat_*.json")) + list(history_dir.glob("stream_*.json"))
        
        if not history_files:
            console.print("[yellow]No history files to clean[/yellow]")
            return
        
        keep_count = 10
        if len(history_files) > keep_count:
            old_files = sorted(history_files)[:-keep_count]
            
            console.print(f"[yellow]Found {len(old_files)} old files (keeping {keep_count} most recent)[/yellow]")
            
            if Confirm.ask("Delete old history files?", default=False):
                for file in old_files:
                    file.unlink()
                console.print(f"[green]Deleted {len(old_files)} old files[/green]")
            else:
                console.print("[yellow]Cancelled[/yellow]")
        else:
            console.print(f"[green]Only {len(history_files)} files found, no cleanup needed[/green]")
    
    else:
        console.print(f"[red]Unknown action: {action}[/red]")
        console.print("Available actions: list, show, delete, clean")


def main():
    app()

if __name__ == "__main__":
    main() 