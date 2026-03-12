#!/bin/bash
# Grid search over hyperparameters using tmux

SESSION_NAME="grid_search"

# Hyperparameters to search
LEARNING_RATES=(0.0001 0.001 0.01)
BATCH_SIZES=(32 64 128)

echo "Starting grid search..."
echo "Learning rates: ${LEARNING_RATES[@]}"
echo "Batch sizes: ${BATCH_SIZES[@]}"

# Check if tmux session exists
tmux has-session -t $SESSION_NAME 2>/dev/null
if [ $? == 0 ]; then
    echo "Killing existing session: $SESSION_NAME"
    tmux kill-session -t $SESSION_NAME
fi

# Create new session
tmux new-session -d -s $SESSION_NAME

window_idx=0

# Grid search
for lr in "${LEARNING_RATES[@]}"; do
    for bs in "${BATCH_SIZES[@]}"; do
        exp_name="lr${lr}_bs${bs}"
        
        if [ $window_idx -eq 0 ]; then
            tmux rename-window -t $SESSION_NAME:0 "$exp_name"
            tmux send-keys -t $SESSION_NAME:0 "cd $(pwd)" C-m
            tmux send-keys -t $SESSION_NAME:0 "python train.py experiment.name=$exp_name optimizer.learning_rate=$lr training.batch_size=$bs" C-m
        else
            tmux new-window -t $SESSION_NAME:$window_idx -n "$exp_name"
            tmux send-keys -t $SESSION_NAME:$window_idx "cd $(pwd)" C-m
            tmux send-keys -t $SESSION_NAME:$window_idx "python train.py experiment.name=$exp_name optimizer.learning_rate=$lr training.batch_size=$bs" C-m
        fi
        
        window_idx=$((window_idx + 1))
        
        echo "Started experiment: $exp_name (window $window_idx)"
    done
done

# Add GPU monitoring window
tmux new-window -t $SESSION_NAME:$window_idx -n 'gpu'
tmux send-keys -t $SESSION_NAME:$window_idx "watch -n 1 nvidia-smi" C-m

echo ""
echo "Grid search started! $window_idx experiments running."
echo "To attach: tmux attach -t $SESSION_NAME"
echo "To kill all: tmux kill-session -t $SESSION_NAME"

# Attach to session
tmux attach -t $SESSION_NAME
