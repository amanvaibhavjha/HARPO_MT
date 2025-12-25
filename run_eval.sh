#!/bin/bash
# HARPO-MT v2 Evaluation Script with nohup
#
# Usage:
#   ./run_eval.sh                                    # Evaluate final checkpoint
#   ./run_eval.sh --checkpoint path/to/checkpoint   # Evaluate specific checkpoint
#
# Monitor logs:
#   tail -f eval.log

LOG_FILE="eval.log"
CHECKPOINT="${1:-./harpo_deepseek_output/checkpoints/final}"

# If first arg is --checkpoint, use second arg as checkpoint
if [ "$1" == "--checkpoint" ] && [ -n "$2" ]; then
    CHECKPOINT="$2"
fi

echo "=================================================="
echo "HARPO-MT v2 Evaluation"
echo "=================================================="
echo "Checkpoint: $CHECKPOINT"
echo "Log: $LOG_FILE"
echo ""

# Check checkpoint exists
if [ ! -d "$CHECKPOINT" ]; then
    echo "ERROR: Checkpoint not found: $CHECKPOINT"
    echo "Available checkpoints:"
    ls -la ./harpo_deepseek_output/checkpoints/ 2>/dev/null || echo "  No checkpoints found"
    exit 1
fi

echo "Starting evaluation in background..."
echo "Use 'tail -f $LOG_FILE' to monitor progress"
echo ""

nohup python run_evaluation.py \
    --checkpoint "$CHECKPOINT" \
    --clear-cache \
    > $LOG_FILE 2>&1 &

PID=$!
echo $PID > eval.pid
echo "Evaluation started with PID: $PID"
echo ""
echo "Commands:"
echo "  tail -f $LOG_FILE        # Stream logs"
echo "  kill \$(cat eval.pid)     # Stop evaluation"