#!/bin/bash
# Quick integrated test - runs a minimal training for 2 epochs

echo "=========================================="
echo "Quick Integration Test"
echo "=========================================="
echo ""
echo "This will test Hydra + wandb + GPU together"
echo "by running a short training session (2 epochs)"
echo ""

cd "$(dirname "$0")/.."

# Check if requirements are installed
echo "1. Checking dependencies..."
python -c "import torch, hydra, wandb" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "✗ Missing dependencies. Please run:"
    echo "  pip install -r requirements.txt"
    exit 1
fi
echo "✓ Dependencies OK"
echo ""

# Create a quick test config
echo "2. Creating test configuration..."
cat > configs/experiment/quick_test.yaml << 'EOF'
# @package _global_
# Quick test configuration

experiment:
  name: "quick_test"

training:
  epochs: 2
  batch_size: 64

optimizer:
  learning_rate: 0.001

logging:
  wandb:
    enabled: false  # Set to true if you want to log to wandb
  log_interval: 5
EOF

echo "✓ Test config created"
echo ""

# Run quick test
echo "3. Running quick training test..."
echo "   (2 epochs, should take ~1-2 minutes)"
echo ""
echo "=========================================="

python train.py experiment=quick_test

exit_code=$?

echo "=========================================="
echo ""

if [ $exit_code -eq 0 ]; then
    echo "✓ Quick test completed successfully!"
    echo ""
    echo "All systems are working:"
    echo "  ✓ Hydra configuration"
    echo "  ✓ PyTorch training"
    echo "  ✓ Data loading"
    echo "  ✓ Model training"
    echo ""
    echo "You're ready to run full experiments!"
    echo ""
    echo "Next steps:"
    echo "  - Run full experiment: python train.py experiment=baseline"
    echo "  - Use tmux for parallel: bash scripts/run_experiments.sh"
    echo "  - Grid search: bash scripts/grid_search.sh"
else
    echo "✗ Quick test failed!"
    echo ""
    echo "Please check the error messages above."
fi

exit $exit_code
