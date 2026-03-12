#!/bin/bash
# Run multiple experiments in parallel using tmux

SESSION_NAME="experiments"

# Check if tmux session already exists
tmux has-session -t $SESSION_NAME 2>/dev/null

if [ $? != 0 ]; then
    echo "Creating new tmux session: $SESSION_NAME"
    
    # Create new tmux session
    tmux new-session -d -s $SESSION_NAME
    
    # Create windows for different experiments
    # Window 0: Baseline experiment
    tmux rename-window -t $SESSION_NAME:0 'baseline'
    tmux send-keys -t $SESSION_NAME:0 "cd $(pwd)" C-m
    tmux send-keys -t $SESSION_NAME:0 "echo 'Running baseline experiment...'" C-m
    tmux send-keys -t $SESSION_NAME:0 "python train.py experiment=baseline" C-m
    
    # Window 1: Large learning rate experiment
    tmux new-window -t $SESSION_NAME:1 -n 'large_lr'
    tmux send-keys -t $SESSION_NAME:1 "cd $(pwd)" C-m
    tmux send-keys -t $SESSION_NAME:1 "echo 'Running large learning rate experiment...'" C-m
    tmux send-keys -t $SESSION_NAME:1 "python train.py experiment=large_lr" C-m
    
    # Window 2: GPU monitoring
    tmux new-window -t $SESSION_NAME:2 -n 'gpu_monitor'
    tmux send-keys -t $SESSION_NAME:2 "watch -n 1 nvidia-smi" C-m
    
    # Window 3: Interactive shell
    tmux new-window -t $SESSION_NAME:3 -n 'shell'
    tmux send-keys -t $SESSION_NAME:3 "cd $(pwd)" C-m
    
    # Select first window
    tmux select-window -t $SESSION_NAME:0
    
    echo "Tmux session created successfully!"
    echo "To attach to the session, run: tmux attach -t $SESSION_NAME"
    echo ""
    echo "Tmux commands:"
    echo "  Ctrl+b, d       - Detach from session (experiments continue in background)"
    echo "  Ctrl+b, n       - Next window"
    echo "  Ctrl+b, p       - Previous window"
    echo "  Ctrl+b, 0-3     - Jump to window 0-3"
    echo "  Ctrl+b, c       - Create new window"
    echo ""
    
    # Automatically attach to the session
    tmux attach -t $SESSION_NAME
else
    echo "Tmux session '$SESSION_NAME' already exists."
    echo "To attach: tmux attach -t $SESSION_NAME"
    echo "To kill: tmux kill-session -t $SESSION_NAME"
fi
