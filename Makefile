.PHONY: help install dev clean model benchmark test format cli

PYTHON := uv run python
MODEL ?= qwen-32b
PROMPT ?= "Explain machine learning"
PORT ?= 8000
SOURCE ?= mlx


install:
	uv sync

dev:
	uv sync --all-extras

# CLI Commands
info:
	$(PYTHON) -m src.cli info

models:
	$(PYTHON) -m src.cli models --detailed

load:
	$(PYTHON) -m src.cli load $(MODEL)

chat:
	$(PYTHON) -m src.cli chat $(PROMPT) --model $(MODEL)

stream:
	$(PYTHON) -m src.cli stream --model $(MODEL)

health:
	$(PYTHON) -m src.cli health

unload:
	$(PYTHON) -m src.cli unload

# History Management
history-list:
	$(PYTHON) -m src.cli history list

history-show:
	$(PYTHON) -m src.cli history show $(FILE)

history-clean:
	$(PYTHON) -m src.cli history clean

# Model Management
download:
	$(PYTHON) -m src.cli download $(MODEL) --source $(SOURCE)

benchmark:
	$(PYTHON) -m src.cli benchmark --model $(MODEL) --prompts 5


clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

example-qwen:
	@echo "Example: Download and run Qwen model"
	make download MODEL=qwen-32b
	make stream MODEL=qwen-32b

# Quick setup for new users
setup: install
	@echo "Creating directories..."
	@mkdir -p models config src
	@echo "MLX CLI is ready! Try: make info" 