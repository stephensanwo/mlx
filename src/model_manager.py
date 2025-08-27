import yaml
import os
import gc
import logging
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import mlx.core as mx
from mlx_lm import load, convert
from huggingface_hub import snapshot_download, HfApi, login
from huggingface_hub.utils import HfHubHTTPError
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.prompt import Prompt, Confirm

console = Console()
logger = logging.getLogger(__name__)

class ModelManager:
    """Manages model loading, conversion, and configuration."""
    
    def __init__(self, config_path: str = "config/models.yaml"):
        self.config_path = Path(config_path)
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)
        self.load_config()
        self.current_model = None
        self.current_tokenizer = None
        self.current_model_id = None
        self.current_config = None
        self.hf_api = HfApi()
        
    def check_hf_auth(self) -> bool:
        """Check if user is authenticated with Hugging Face."""
        try:
            self.hf_api.whoami()
            return True
        except Exception:
            return False
            
    def login_hf(self, token: Optional[str] = None) -> bool:
        """Login to Hugging Face."""
        try:
            if token:
                login(token=token)
                console.print("[green]✓ Logged in to Hugging Face with provided token[/green]")
                return True
            else:
                console.print("[cyan]Opening HuggingFace login...[/cyan]")
                console.print("[dim]You'll need to authenticate with your HF token[/dim]")

                try:
                    result = subprocess.run(
                        ["huggingface-cli", "login"], 
                        check=True,
                        capture_output=False,
                        text=True
                    )
                    console.print("[green]✓ Successfully logged in to Hugging Face[/green]")
                    return True
                except subprocess.CalledProcessError as e:
                    console.print(f"[red]HF login failed: {e}[/red]")
                    return False
                except FileNotFoundError:
                    console.print("[red]huggingface-cli not found. Please install with: pip install huggingface_hub[cli][/red]")
                    return False
                    
        except Exception as e:
            console.print(f"[red]Authentication failed: {e}[/red]")
            return False
            
    def check_model_access(self, repo_id: str) -> bool:
        """Check if we can access a specific model repository."""
        try:
            self.hf_api.repo_info(repo_id)
            return True
        except HfHubHTTPError as e:
            if e.response.status_code == 401:
                return False
            elif e.response.status_code == 403:
                return False
            else:
                console.print(f"[yellow]Warning: Could not check access to {repo_id}: {e}[/yellow]")
                return True
        except Exception as e:
            console.print(f"[yellow]Warning: Could not check access to {repo_id}: {e}[/yellow]")
            return True
        
    def load_config(self):
        """Load model configurations from YAML."""
        try:
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            self.models = self.config['models']
            logger.info(f"Loaded configuration for {len(self.models)} models")
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise
        
    def get_model_path(self, model_id: str) -> Path:
        return self.models_dir / model_id
        
    def download_model(self, model_id: str, force: bool = False, prefer_source: Optional[str] = None) -> Path:
        """Download model from Hugging Face."""
        if model_id not in self.models:
            raise ValueError(f"Unknown model: {model_id}. Available: {list(self.models.keys())}")
            
        model_config = self.models[model_id]
        model_path = self.get_model_path(model_id)
        
        if model_path.exists() and not force:
            console.print(f"[green]Model {model_id} already exists[/green]")
            return model_path
        
        source = prefer_source or model_config.get('prefer_source') or self.config.get('preferences', {}).get('default_source', 'mlx')
        allow_fallback = self.config.get('preferences', {}).get('allow_fallback', True)
        
        console.print(f"[cyan]Preferred source: {source}[/cyan]")
        
        repos_to_check = []
        if source == "mlx" and 'mlx_repo' in model_config:
            repos_to_check.append(model_config['mlx_repo'])
        elif source == "hf":
            repos_to_check.append(model_config['hf_repo'])
        else:
            if 'mlx_repo' in model_config:
                repos_to_check.append(model_config['mlx_repo'])
            repos_to_check.append(model_config['hf_repo'])
        
        auth_needed = False
        for repo in repos_to_check:
            if not self.check_model_access(repo):
                auth_needed = True
                console.print(f"[yellow]Authentication required for {repo}[/yellow]")
                break
        
        if auth_needed and not self.check_hf_auth():
            console.print("[yellow]⚠️  Authentication required for this model[/yellow]")
            if Confirm.ask("Would you like to login to Hugging Face now?", default=True):
                if not self.login_hf():
                    console.print("[red]Authentication failed. Some models may not be accessible.[/red]")
            else:
                console.print("[yellow]Continuing without authentication. Download may fail.[/yellow]")
            
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(
                f"Downloading {model_config['name']}...", total=None
            )
            
            if source == "mlx" and 'mlx_repo' in model_config:
                try:
                    console.print(f"[cyan]Downloading pre-converted MLX model...[/cyan]")
                    snapshot_download(
                        repo_id=model_config['mlx_repo'],
                        local_dir=str(model_path),
                        local_dir_use_symlinks=False
                    )
                    progress.update(task, completed=True)
                    console.print(f"[green]Downloaded MLX model: {model_id}[/green]")
                    return model_path
                except HfHubHTTPError as e:
                    if e.response.status_code in [401, 403]:
                        console.print(f"[red]Access denied to {model_config['mlx_repo']}. Please check authentication or model access.[/red]")
                        if not allow_fallback:
                            raise
                    else:
                        console.print(f"[yellow]MLX model failed: {e}[/yellow]")
                    if allow_fallback:
                        console.print(f"[cyan]Falling back to HF model conversion...[/cyan]")
                except Exception as e:
                    if not allow_fallback:
                        raise
                    console.print(f"[yellow]MLX model failed: {e}[/yellow]")
                    console.print(f"[cyan]Falling back to HF model conversion...[/cyan]")
                    
            elif source == "hf" or (source == "mlx" and 'mlx_repo' not in model_config):
                progress.update(task, description=f"Converting {model_config['name']} from HuggingFace...")
                try:
                    convert(
                        hf_path=model_config['hf_repo'],
                        mlx_path=str(model_path),
                        quantize=True,
                        q_bits=model_config['quantization']['bits'],
                        q_group_size=model_config['quantization']['group_size']
                    )
                    console.print(f"[green]Converted and quantized HF model: {model_id}[/green]")
                    return model_path
                except HfHubHTTPError as e:
                    if e.response.status_code in [401, 403]:
                        console.print(f"[red]Access denied to {model_config['hf_repo']}. Please check authentication or model access.[/red]")
                        if not allow_fallback or 'mlx_repo' not in model_config:
                            raise
                    else:
                        console.print(f"[yellow]HF conversion failed: {e}[/yellow]")
                    if allow_fallback and 'mlx_repo' in model_config:
                        console.print(f"[cyan]Falling back to MLX model...[/cyan]")
                except Exception as e:
                    if not allow_fallback or 'mlx_repo' not in model_config:
                        raise
                    console.print(f"[yellow]HF conversion failed: {e}[/yellow]")
                    console.print(f"[cyan]Falling back to MLX model...[/cyan]")
                    
            if allow_fallback:
                if source == "hf" and 'mlx_repo' in model_config:
                    try:
                        progress.update(task, description=f"Downloading MLX model (fallback)...")
                        snapshot_download(
                            repo_id=model_config['mlx_repo'],
                            local_dir=str(model_path),
                            local_dir_use_symlinks=False
                        )
                        console.print(f"[green]Downloaded MLX model (fallback): {model_id}[/green]")
                        return model_path
                    except Exception as e:
                        console.print(f"[red]Both sources failed. Last error: {e}[/red]")
                        raise
                        
                elif source == "mlx":
                    try:
                        progress.update(task, description=f"Converting HF model (fallback)...")
                        convert(
                            hf_path=model_config['hf_repo'],
                            mlx_path=str(model_path),
                            quantize=True,
                            q_bits=model_config['quantization']['bits'],
                            q_group_size=model_config['quantization']['group_size']
                        )
                        console.print(f"[green]Converted HF model (fallback): {model_id}[/green]")
                        return model_path
                    except Exception as e:
                        console.print(f"[red]Both sources failed. Last error: {e}[/red]")
                        raise
            
        console.print(f"[green]Model {model_id} ready at {model_path}![/green]")
        return model_path
        
    def load_model(
        self,
        model_id: str,
        lazy: bool = True,
        compile: bool = True,
        preset: Optional[str] = None
    ) -> Tuple[Any, Any]:
        """Load a model with optimizations."""
        if model_id not in self.models:
            available = ", ".join(self.models.keys())
            raise ValueError(f"Unknown model: {model_id}. Available: {available}")
            
        if self.current_model and model_id != self.current_model_id:
            console.print("[yellow]Unloading current model...[/yellow]")
            self.unload_model()
            
        model_config = self.models[model_id].copy()
        model_path = self.get_model_path(model_id)
        
        if not model_path.exists():
            console.print(f"[yellow]Model not found, downloading...[/yellow]")
            self.download_model(model_id)
            
        if preset:
            self._apply_preset(model_config, preset)
            
        memory_fraction = model_config.get('memory_fraction', 0.85)
        os.environ['MLX_MEMORY_FRACTION'] = str(memory_fraction)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(f"Loading {model_config['name']}...", total=None)
            
            try:
                model, tokenizer = load(
                    str(model_path),
                    lazy=lazy
                )
                
                if compile:
                    progress.update(task, description="Compiling model for optimization...")
                    mx.compile(model)
                    
                progress.update(task, description="Warming up model...")
                self._warmup_model(model, tokenizer)
                
            except Exception as e:
                console.print(f"[red]Error loading model: {e}[/red]")
                raise
                
        self.current_model = model
        self.current_tokenizer = tokenizer
        self.current_model_id = model_id
        self.current_config = model_config
        
        memory_gb = mx.get_active_memory() / (1024**3)
        console.print(f"[green]✓ Model {model_id} loaded successfully![/green]")
        console.print(f"[dim]Memory usage: {memory_gb:.2f} GB[/dim]")
        
        return model, tokenizer
        
    def _apply_preset(self, model_config: Dict, preset: str):
        """Apply performance preset to model config."""
        try:
            with open("config/inference.yaml", 'r') as f:
                inference_config = yaml.safe_load(f)
            presets = inference_config['inference']['presets']
            
            if preset in presets:
                preset_config = presets[preset]
                model_config.update(preset_config)
                console.print(f"[cyan]Applied preset: {preset}[/cyan]")
            else:
                console.print(f"[yellow]Unknown preset: {preset}[/yellow]")
        except Exception as e:
            logger.warning(f"Could not apply preset: {e}")
        
    def _warmup_model(self, model, tokenizer):
        """Warm up model for optimal performance."""
        from mlx_lm import generate
        
        try:
            _ = generate(
                model,
                tokenizer,
                prompt="Hello",
                max_tokens=1,
                verbose=False
            )
            mx.eval(model)
        except Exception as e:
            logger.warning(f"Warmup failed: {e}")
        
    def unload_model(self):
        """Unload current model and free memory."""
        if self.current_model:
            model_id = self.current_model_id
            del self.current_model
            del self.current_tokenizer
            self.current_model = None
            self.current_tokenizer = None
            self.current_model_id = None
            self.current_config = None
            
            gc.collect()
            mx.clear_cache()
            
            console.print(f"[yellow]Model {model_id} unloaded[/yellow]")
            
    def get_model_info(self, model_id: str) -> Dict:
        """Get information about a model."""
        if model_id not in self.models:
            return {"error": f"Unknown model: {model_id}"}
            
        config = self.models[model_id]
        model_path = self.get_model_path(model_id)
        
        size_gb = 0
        if model_path.exists():
            try:
                size_bytes = sum(f.stat().st_size for f in model_path.rglob('*') if f.is_file())
                size_gb = size_bytes / (1024**3)
            except Exception:
                size_gb = 0
        
        return {
            "id": model_id,
            "name": config['name'],
            "description": config.get('description', ''),
            "downloaded": model_path.exists(),
            "path": str(model_path),
            "size_gb": round(size_gb, 2),
            "quantization": config['quantization'],
            "context_length": config['context_length'],
            "memory_fraction": config.get('memory_fraction', 0.85),
            "optimal_batch_size": config.get('optimal_batch_size', 1)
        }
        
    def list_models(self) -> Dict[str, Dict]:
        """List all available models."""
        return {
            model_id: self.get_model_info(model_id)
            for model_id in self.models.keys()
        }
        
    def get_memory_usage(self) -> Dict:
        """Get current memory usage statistics."""
        try:
            active_memory = mx.get_active_memory()
            peak_memory = mx.get_peak_memory()
            
            return {
                "active_gb": active_memory / (1024**3),
                "peak_gb": peak_memory / (1024**3),
                "active_bytes": active_memory,
                "peak_bytes": peak_memory
            }
        except Exception as e:
            logger.warning(f"Could not get memory usage: {e}")
            return {"error": str(e)}
            
    def auto_select_model(self) -> Optional[str]:
        """Automatically select the best model for current hardware."""
        for model_id in self.config.get('priority', []):
            try:
                model_path = self.get_model_path(model_id)
                if model_path.exists():
                    return model_id
            except Exception:
                continue
                
        return self.config.get('priority', [None])[0]
        
    def cleanup_cache(self):
        """Clean up MLX cache and run garbage collection."""
        mx.clear_cache()
        gc.collect()
        console.print("[dim]Cache cleared[/dim]") 