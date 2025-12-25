#!/bin/bash
# HARPO-MT v2 Training Script with nohup
# 
# This script runs training in background so it continues even if SSH disconnects
#
# Usage:
#   ./run_training.sh                    # Start training
#   ./run_training.sh --resume sft_final # Resume from checkpoint
#
# Monitor logs:
#   tail -f training.log                 # Stream logs
#   tail -f training.log | grep -E "Epoch|Loss|✓"  # Key events only

# Configuration
OUTPUT_DIR="./harpo_deepseek_output"
SFT_DATA="sft_data.json"
PREF_DATA="preference_data.json"
LOG_FILE="training.log"

# Parse arguments
EXTRA_ARGS=""
if [ "$1" == "--resume" ] && [ -n "$2" ]; then
    EXTRA_ARGS="--resume $2"
    echo "Will resume from checkpoint: $2"
fi

# Create output directory
mkdir -p $OUTPUT_DIR

# Print info
echo "=================================================="
echo "HARPO-MT v2 Training"
echo "=================================================="
echo "Output: $OUTPUT_DIR"
echo "Log: $LOG_FILE"
echo "SFT Data: $SFT_DATA"
echo "Pref Data: $PREF_DATA"
echo ""

# Check if data files exist
if [ ! -f "$SFT_DATA" ]; then
    echo "ERROR: SFT data not found: $SFT_DATA"
    exit 1
fi

if [ ! -f "$PREF_DATA" ]; then
    echo "ERROR: Preference data not found: $PREF_DATA"
    exit 1
fi

# Check GPU
echo "Checking GPUs..."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# Start training with nohup
echo "Starting training in background..."
echo "Use 'tail -f $LOG_FILE' to monitor progress"
echo ""

nohup accelerate launch \
    --config_file accelerate_config.yaml \
    train_optimized.py \
    --sft $SFT_DATA \
    --pref $PREF_DATA \
    --output $OUTPUT_DIR \
    $EXTRA_ARGS \
    > $LOG_FILE 2>&1 &

# Save PID
PID=$!
echo $PID > training.pid
echo "Training started with PID: $PID"
echo "PID saved to: training.pid"
echo ""
echo "Commands:"
echo "  tail -f $LOG_FILE              # Stream logs"
echo "  kill \$(cat training.pid)       # Stop training"
echo "  ps aux | grep train_optimized  # Check if running"