import mlx.core as mx
from mlx_lm import generate, stream_generate
import yaml
import time
import gc
import logging
from pathlib import Path
from typing import Dict, Optional, Generator, Any, List
from dataclasses import dataclass
import json

logger = logging.getLogger(__name__)

@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.1
    stop_sequences: List[str] = None
    
    def __post_init__(self):
        if self.stop_sequences is None:
            self.stop_sequences = []
    
    @classmethod
    def from_yaml(cls, path: str = "config/inference.yaml"):
        """Load from YAML config."""
        try:
            with open(path, 'r') as f:
                config = yaml.safe_load(f)
            gen_config = config['inference']['generation']
            return cls(**gen_config)
        except Exception as e:
            logger.warning(f"Could not load generation config: {e}")
            return cls()

class InferenceEngine:
    """Optimized inference engine for MLX models."""
    
    def __init__(
        self,
        model_manager,
        config_path: str = "config/inference.yaml"
    ):
        self.model_manager = model_manager
        self.load_config(config_path)
        self.generation_count = 0
        self._setup_logging()
        
    def load_config(self, config_path: str):
        """Load inference configuration."""
        try:
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)['inference']
            self.default_generation = GenerationConfig.from_yaml(config_path)
            logger.info("Loaded inference configuration")
        except Exception as e:
            logger.warning(f"Could not load inference config: {e}")
            self.config = {}
            self.default_generation = GenerationConfig()
            
    def _setup_logging(self):
        """Setup logging based on configuration."""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        
        logger.setLevel(log_level)
        
        log_file = log_config.get('file')
        if log_file:
            handler = logging.FileHandler(log_file)
            formatter = logging.Formatter(log_config.get('format', '%(asctime)s - %(levelname)s - %(message)s'))
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
    def generate(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        **kwargs
    ) -> Dict:
        """Generate text with specified model."""
        
        self._ensure_model_loaded(model_id)
        
        model = self.model_manager.current_model
        tokenizer = self.model_manager.current_tokenizer
        
        if not model or not tokenizer:
            raise RuntimeError("No model loaded")
        
        gen_config = self._build_generation_config(**kwargs)
        
        self._manage_memory()
        
        logger.info(f"Generating text for model {self.model_manager.current_model_id}")
        logger.debug(f"Prompt length: {len(prompt)} chars")
        logger.debug(f"Generation config: {gen_config}")
        
        start_time = time.time()
        
        try:
            response = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=gen_config.max_tokens,
                verbose=False
            )
            
            generation_time = time.time() - start_time
            
            prompt_tokens = len(tokenizer.encode(prompt))
            response_tokens = len(tokenizer.encode(response)) - prompt_tokens
            
            generated_text = response[len(prompt):]
            
            self.generation_count += 1
            
            result = {
                "response": generated_text,
                "full_response": response,
                "model": self.model_manager.current_model_id,
                "prompt_tokens": prompt_tokens,
                "response_tokens": response_tokens,
                "total_tokens": prompt_tokens + response_tokens,
                "time": generation_time,
                "tokens_per_second": response_tokens / generation_time if generation_time > 0 else 0,
                "generation_config": {
                    "max_tokens": gen_config.max_tokens,
                    "temperature": gen_config.temperature,
                    "top_p": gen_config.top_p,
                    "top_k": gen_config.top_k,
                    "repetition_penalty": gen_config.repetition_penalty
                }
            }
            
            logger.info(f"Generated {response_tokens} tokens in {generation_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise
        
    def stream_generate(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        **kwargs
    ) -> Generator[str, None, None]:
        """Stream text generation token by token."""
        
        self._ensure_model_loaded(model_id)
        
        model = self.model_manager.current_model
        tokenizer = self.model_manager.current_tokenizer
        
        if not model or not tokenizer:
            raise RuntimeError("No model loaded")
        
        gen_config = self._build_generation_config(**kwargs)
        
        self._manage_memory()
        
        logger.info(f"Starting streaming generation for model {self.model_manager.current_model_id}")
        
        try:
            generated_tokens = 0
            start_time = time.time()
            
            for response in stream_generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=gen_config.max_tokens
            ):
                token = response.text if hasattr(response, 'text') else str(response)
                generated_tokens += 1
                yield token
                
                if gen_config.stop_sequences:
                    if any(seq in token for seq in gen_config.stop_sequences):
                        break
                        
            elapsed = time.time() - start_time
            logger.info(f"Streamed {generated_tokens} tokens in {elapsed:.2f}s")
            
            self.generation_count += 1
            self._manage_memory()
            
        except Exception as e:
            logger.error(f"Streaming generation failed: {e}")
            raise
        
    def _ensure_model_loaded(self, model_id: Optional[str] = None):
        """Ensure a model is loaded, with auto-loading if needed."""
        
        if model_id and model_id != self.model_manager.current_model_id:
            logger.info(f"Loading requested model: {model_id}")
            self.model_manager.load_model(model_id)
            return
            
        if not self.model_manager.current_model:
            if self.config.get('cli', {}).get('auto_load_model', True):
                auto_model = self.model_manager.auto_select_model()
                if auto_model:
                    logger.info(f"Auto-loading model: {auto_model}")
                    self.model_manager.load_model(auto_model)
                else:
                    raise RuntimeError("No model available. Please download a model first.")
            else:
                raise RuntimeError("No model loaded. Please load a model first.")
                
    def _build_generation_config(self, **kwargs) -> GenerationConfig:
        """Build generation configuration from defaults and overrides."""
        config_dict = {
            'max_tokens': kwargs.get('max_tokens', self.default_generation.max_tokens),
            'temperature': kwargs.get('temperature', self.default_generation.temperature),
            'top_p': kwargs.get('top_p', self.default_generation.top_p),
            'top_k': kwargs.get('top_k', self.default_generation.top_k),
            'repetition_penalty': kwargs.get('repetition_penalty', self.default_generation.repetition_penalty),
            'stop_sequences': kwargs.get('stop_sequences', self.default_generation.stop_sequences)
        }
        
        return GenerationConfig(**config_dict)
        
    def _manage_memory(self):
        """Manage memory based on configuration."""
        memory_config = self.config.get('memory', {})
        clear_after = memory_config.get('clear_cache_after', 5)
        
        if self.generation_count % clear_after == 0:
            mx.clear_cache()
            gc.collect()
            logger.debug("Cleared cache after generation")
        
        try:
            memory_usage = self.model_manager.get_memory_usage()
            if 'active_gb' in memory_usage:
                memory_fraction = memory_usage['active_gb'] / 32.0
                warning_threshold = memory_config.get('memory_warning_threshold', 0.9)
                
                if memory_fraction > warning_threshold:
                    logger.warning(f"High memory usage: {memory_usage['active_gb']:.2f} GB")
                    
                gc_threshold = memory_config.get('gc_threshold', 0.95)
                if memory_fraction > gc_threshold:
                    logger.warning("Forcing memory cleanup due to high usage")
                    mx.clear_cache()
                    gc.collect()
                    
        except Exception as e:
            logger.debug(f"Could not check memory usage: {e}")
            
    def get_stats(self) -> Dict:
        """Get inference engine statistics."""
        memory_stats = self.model_manager.get_memory_usage()
        
        return {
            "generations_count": self.generation_count,
            "current_model": self.model_manager.current_model_id,
            "memory_usage": memory_stats,
            "config": {
                "default_max_tokens": self.default_generation.max_tokens,
                "default_temperature": self.default_generation.temperature,
                "clear_cache_after": self.config.get('memory', {}).get('clear_cache_after', 5)
            }
        }
        
    def benchmark(
        self,
        model_id: Optional[str] = None,
        num_prompts: int = 5,
        max_tokens: Optional[int] = None
    ) -> Dict:
        """Run performance benchmark using configuration."""
        
        self._ensure_model_loaded(model_id)
        
        benchmark_config = self.config.get('benchmark')
        if not benchmark_config:
            raise ValueError(
                "No benchmark configuration found in inference.yaml. "
                "Please add a 'benchmark' section with 'default_prompts' and other settings."
            )
        
        prompts = benchmark_config.get('default_prompts')
        if not prompts:
            raise ValueError(
                "No 'default_prompts' found in benchmark configuration. "
                "Please add a list of benchmark prompts in config/inference.yaml."
            )
        
        if not isinstance(prompts, list) or len(prompts) == 0:
            raise ValueError(
                "benchmark.default_prompts must be a non-empty list of strings."
            )
        
        configured_max_tokens = benchmark_config.get('max_tokens')
        if max_tokens is None:
            if configured_max_tokens is None:
                raise ValueError(
                    "No 'max_tokens' specified for benchmark. "
                    "Please add 'max_tokens' to the benchmark section in config/inference.yaml "
                    "or provide it as a parameter."
                )
            max_tokens = configured_max_tokens
        
        timeout = benchmark_config.get('timeout')
        if timeout and not isinstance(timeout, (int, float)):
            raise ValueError("benchmark.timeout must be a number (seconds).")
        
        if num_prompts > len(prompts):
            raise ValueError(
                f"Requested {num_prompts} prompts but only {len(prompts)} "
                f"configured in benchmark.default_prompts."
            )
        
        selected_prompts = prompts[:num_prompts]
        
        results = []
        total_tokens = 0
        total_time = 0
        
        logger.info(f"Starting benchmark with {len(selected_prompts)} prompts from configuration")
        logger.info(f"Using max_tokens: {max_tokens}, timeout: {timeout or 'none'}")
        
        for i, prompt in enumerate(selected_prompts):
            logger.debug(f"Benchmark prompt {i+1}/{len(selected_prompts)}: {prompt[:50]}...")
            
            if not isinstance(prompt, str) or len(prompt.strip()) == 0:
                raise ValueError(f"Benchmark prompt {i+1} is not a valid non-empty string.")
            
            try:
                result = self.generate(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=0.7
                )
                
                results.append({
                    "prompt": prompt[:50] + "..." if len(prompt) > 50 else prompt,
                    "response_tokens": result['response_tokens'],
                    "time": result['time'],
                    "tokens_per_second": result['tokens_per_second']
                })
                
                total_tokens += result['response_tokens']
                total_time += result['time']
                
            except Exception as e:
                logger.error(f"Benchmark prompt {i+1} failed: {e}")
                raise RuntimeError(f"Benchmark failed at prompt {i+1}: {e}")
        
        avg_tokens = total_tokens / len(selected_prompts)
        avg_time = total_time / len(selected_prompts)
        avg_speed = total_tokens / total_time if total_time > 0 else 0
        
        benchmark_result = {
            "model": self.model_manager.current_model_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "configuration": {
                "max_tokens": max_tokens,
                "timeout": timeout,
                "prompts_available": len(prompts),
                "prompts_tested": len(selected_prompts)
            },
            "summary": {
                "total_tokens": total_tokens,
                "total_time": round(total_time, 2),
                "avg_tokens_per_prompt": round(avg_tokens, 1),
                "avg_time_per_prompt": round(avg_time, 2),
                "avg_tokens_per_second": round(avg_speed, 2)
            },
            "details": results,
            "memory_usage": self.model_manager.get_memory_usage()
        }
        
        logger.info(f"Benchmark completed: {avg_speed:.2f} tokens/sec average")
        return benchmark_result
        
    def clear_cache(self):
        """Manually clear cache and run garbage collection."""
        mx.clear_cache()
        gc.collect()
        logger.info("Cache cleared manually")
        
    def get_model_info(self) -> Dict:
        """Get information about the currently loaded model."""
        if not self.model_manager.current_model:
            return {"error": "No model loaded"}
            
        return {
            "model_id": self.model_manager.current_model_id,
            "model_config": self.model_manager.current_config,
            "memory_usage": self.model_manager.get_memory_usage(),
            "generation_count": self.generation_count
        } 