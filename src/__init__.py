"""MLX Inference CLI - Local LLM inference on Apple Silicon."""

__version__ = "0.1.0"
__author__ = "Stephen Sanwo"
__description__ = "Local LLM inference CLI with MLX on Apple Silicon"

from .model_manager import ModelManager
from .inference_engine import InferenceEngine

__all__ = ["ModelManager", "InferenceEngine"] 