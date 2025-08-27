#!/usr/bin/env python
"""System Prompt Manager for MLX CLI - Handles system prompt selection and loading."""

import yaml
from pathlib import Path
from typing import Optional, Dict, Any
from rich.console import Console
import logging

logger = logging.getLogger(__name__)
console = Console()


class SystemPromptManager:
    """Manages system prompts with file-based templates and configurable presets."""

    def __init__(self, config_path: str = "config/inference.yaml", prompts_dir: str = "prompts"):
        self.config_path = Path(config_path)
        self.prompts_dir = Path(prompts_dir)
        self.config: Dict[str, Any] = {}
        self.prompt_cache: Dict[str, str] = {}
        self.default_fallback = "You are a helpful AI assistant."
        
        self._load_config()
        self._validate_prompts_directory()

    def _load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    full_config = yaml.safe_load(f)
                
                self.config = full_config.get('inference', {}).get('chat', {}).get('system_prompts', {})
                
                if not self.config:
                    logger.warning(f"No system prompts configuration found in {self.config_path}")
                    self.config = {}
                else:
                    logger.info(f"Loaded {len(self.config)} system prompt configurations")
                    
            else:
                logger.warning(f"Configuration file not found: {self.config_path}")
                self.config = {}
                
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            self.config = {}

    def _validate_prompts_directory(self) -> None:
        """Validate that the prompts directory exists."""
        if not self.prompts_dir.exists():
            logger.warning(f"Prompts directory not found: {self.prompts_dir}")
            self.prompts_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Created prompts directory: {self.prompts_dir}")

    def _load_prompt_from_file(self, file_path: str) -> Optional[str]:
        """Load prompt content from a file."""
        # Check cache first
        if file_path in self.prompt_cache:
            return self.prompt_cache[file_path]

        try:
            # Resolve relative paths from project root
            if not Path(file_path).is_absolute():
                full_path = Path.cwd() / file_path
            else:
                full_path = Path(file_path)
            
            if not full_path.exists():
                logger.error(f"Prompt file not found: {full_path}")
                return None
            
            with open(full_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            if not content:
                logger.warning(f"Prompt file is empty: {full_path}")
                return None
            
            self.prompt_cache[file_path] = content
            logger.debug(f"Loaded prompt from {full_path}")
            return content
            
        except Exception as e:
            logger.error(f"Failed to load prompt from {file_path}: {e}")
            return None

    def get_system_prompt(self, system_prompt: str = "default") -> tuple[str, str]:
        """
        Get system prompt based on the provided string.
        
        Args:
            system_prompt: The prompt identifier (matches config keys) or custom text
            
        Returns:
            tuple: (prompt_text, source_description)
        """
        
        if system_prompt in self.config:
            prompt_source_path = self.config[system_prompt]
            
            prompt_content = self._load_prompt_from_file(prompt_source_path)
            if prompt_content:
                return prompt_content, f"preset:{system_prompt} (from {prompt_source_path})"
            else:
                logger.warning(f"Failed to load prompt file for '{system_prompt}': {prompt_source_path}")
        
        if system_prompt != "default" and "default" in self.config:
            logger.warning(f"No prompt template matching '{system_prompt}'. Using default.")
            console.print(f"[yellow]Warning: Unknown preset '{system_prompt}'. Using default prompt.[/yellow]")
            
            default_source_path = self.config["default"]
            prompt_content = self._load_prompt_from_file(default_source_path)
            if prompt_content:
                return prompt_content, f"default (from {default_source_path})"
            else:
                logger.warning(f"Failed to load default prompt file: {default_source_path}")
        
        logger.info("Using built-in fallback system prompt")
        return self.default_fallback, "fallback"

    def get_available_presets(self) -> list[str]:
        """Get list of available preset names."""
        return list(self.config.keys())

    def validate_preset(self, preset: str) -> bool:
        """Check if a preset is valid and accessible."""
        if preset not in self.config:
            return False
        
        prompt_source = self.config[preset]
        
        if isinstance(prompt_source, str) and (
            prompt_source.endswith('.md') or 
            prompt_source.endswith('.txt') or
            '/' in prompt_source
        ):
            file_path = Path.cwd() / prompt_source if not Path(prompt_source).is_absolute() else Path(prompt_source)
            return file_path.exists()
        
        return True

    def reload_config(self) -> None:
        """Reload configuration and clear cache."""
        self.prompt_cache.clear()
        self._load_config()
        logger.info("System prompt configuration reloaded")

    def get_info(self) -> Dict[str, Any]:
        """Get information about current configuration."""
        preset_info = {}
        
        for preset_name, prompt_source in self.config.items():
            if isinstance(prompt_source, str) and (
                prompt_source.endswith('.md') or 
                prompt_source.endswith('.txt') or
                '/' in prompt_source
            ):
                file_path = Path.cwd() / prompt_source if not Path(prompt_source).is_absolute() else Path(prompt_source)
                preset_info[preset_name] = {
                    "type": "file",
                    "source": prompt_source,
                    "exists": file_path.exists(),
                    "cached": prompt_source in self.prompt_cache
                }
            else:
                preset_info[preset_name] = {
                    "type": "inline",
                    "source": "config",
                    "exists": True,
                    "cached": False
                }
        
        return {
            "config_path": str(self.config_path),
            "prompts_dir": str(self.prompts_dir),
            "presets_configured": len(self.config),
            "cache_size": len(self.prompt_cache),
            "presets": preset_info
        } 