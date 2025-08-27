#!/bin/bash

# MLX CLI Aliases Installer
# This script will add clean, current MLX aliases to your shell

SHELL_RC=""
if [[ "$SHELL" == *"zsh"* ]]; then
    SHELL_RC="$HOME/.zshrc"
elif [[ "$SHELL" == *"bash"* ]]; then
    SHELL_RC="$HOME/.bashrc"
else
    echo "Unsupported shell. Please add aliases manually."
    exit 1
fi

echo "🍎 Installing MLX CLI aliases to $SHELL_RC..."

# Remove old MLX aliases if they exist
if grep -q "# MLX CLI Aliases" "$SHELL_RC" 2>/dev/null; then
    echo "🧹 Removing old MLX aliases..."
    # Remove everything between the MLX alias markers
    sed -i.bak '/# ============================================================================/,/# End MLX CLI Aliases/d' "$SHELL_RC"
    sed -i.bak '/# MLX CLI Aliases - Added by MLX setup script/,/# ============================================================================/d' "$SHELL_RC"
fi

# Add current, clean aliases
cat >> "$SHELL_RC" << 'EOF'

# ============================================================================
# MLX CLI Aliases (Current)
# ============================================================================

# Core MLX command
alias mlx="uv run python -m src.cli"

# Primary interfaces
alias ask='mlx chat'                    # Q&A mode
alias chat='mlx stream'                 # Interactive streaming
alias mlx-qa='mlx chat'                 # Alternative Q&A
alias mlx-chat='mlx stream'             # Alternative streaming

# Model management
alias mlx-models="mlx models --detailed"
alias mlx-download="mlx download"
alias mlx-load="mlx load"
alias mlx-unload="mlx unload"

# System commands
alias mlx-info="mlx info"
alias mlx-health="mlx health"
alias mlx-benchmark="mlx benchmark"

# History management
alias mlx-history="mlx history list"
alias mlx-clean="mlx history clean"

# Model shortcuts (update as needed)
alias qwen="mlx stream --model qwen-32b"
alias qwen-ask="mlx chat --model qwen-32b"

# Help
alias mlx-help="mlx --help"

# ============================================================================
# End MLX CLI Aliases
# ============================================================================
EOF

echo "✅ MLX aliases installed!"
echo "🔄 Run 'source $SHELL_RC' or restart your terminal to use the new aliases."
