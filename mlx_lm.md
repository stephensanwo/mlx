
### Models

~/.cache/huggingface/hub/

huggingface-cli scan-cache

### Generate
```bash
uv run mlx_lm.generate --model "mlx-community/Llama-3.2-3B-Instruct-4bit" --prompt "What is eBPF" --max-tokens 1024
```

### Interactive session
```bash
uv run mlx_lm.chat --model "mlx-community/Llama-3.2-3B-Instruct-4bit"
```

### Prompt Caching

1. Cache a long context (like a codebase summary)

```bash
echo "This is a FastAPI python project..." | uv run mlx_lm.cache_prompt --model "mlx-community/Llama-3.2-3B-Instruct-4bit" --prompt - --prompt-cache-file project_context.safetensors
```

You can also cat from a file

```bash
cat fake_fastapi_docs.txt | uv run mlx_lm.cache_prompt --model "mlx-community/Llama-3.2-3B-Instruct-4bit" --prompt - --prompt-cache-file fastapi_context.safetensors
```

2. Reuse cached context for multiple queries, the output should use the context and respond to the following prompts as a FastAPI project

```bash
uv run mlx_lm.generate --prompt-cache-file project_context.safetensors --prompt "Give me an example of error handling for an endpoint"

uv run mlx_lm.generate --prompt-cache-file project_context.safetensors --prompt "Write unit tests for the database connection"
```


### System Prompts

```bash
uv run mlx_lm.generate --model "mlx-community/Llama-3.2-3B-Instruct-4bit" --system-prompt "You are an expert Python developer who writes clean, well-documented code. Always start your output with this comment '# This is an AI generated output' and always write code in typescript" --prompt "Write a function to reverse a string"
```

Generate system prompts from files

```bash
uv run mlx_lm.cache_prompt --model "mlx-community/Llama-3.2-3B-Instruct-4bit" --system-prompt"$(cat system_prompt.txt)" --prompt "$(cat prompt.txt)" --prompt-cache-file project_context.safetensors
```

### Quantization

```bash
rm -rf ./quantized_models & uv run mlx_lm.convert --hf-path "mlx-community/Llama-3.2-3B-Instruct" --mlx-path "./quantized_models" --quantize --q-bits 8 --q-group-size 64
```

Generate with the quantized model

```bash
uv run mlx_lm.generate --model "./quantized_models" --prompt "Write a function to reverse a string"
```

### LORA & QLoRA

1. Ask a question about Techflow before fine tuning
```bash
uv run mlx_lm.generate --model "mlx-community/Llama-3.2-3B-Instruct-4bit" --prompt "What is TechFlow Inc's code review process?" --max-tokens 512
```

2. Train the model

```bash
uv run mlx_lm.lora --model "mlx-community/Llama-3.2-3B-Instruct-4bit" --data "./techflow_data" --train --batch-size 2  --iters 1000
```

1. Ask a question about Techflow after fine tuning, the response show have the factual information the model was fine tuned on
```bash
uv run mlx_lm.generate --model "mlx-community/Llama-3.2-3B-Instruct-4bit" --adapter-path "./adapters" --prompt "What is TechFlow Inc's code review process?" --max-tokens 512
```