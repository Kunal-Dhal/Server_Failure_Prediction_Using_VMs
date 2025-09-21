#!/bin/bash

# Get absolute project root (one level up from scripts/)
PROJECT_ROOT="$(cd .. && pwd)"
export PYTHONPATH=$PROJECT_ROOT:$PYTHONPATH

echo "Training model..."
python $PROJECT_ROOT/models/train_lstm.py \
  --data $PROJECT_ROOT/data/synthetic_server_dataset.csv \
  --save $PROJECT_ROOT/models/saved_model.pth
echo "Model training completed."

echo "Starting Streamlit dashboard..."
streamlit run $PROJECT_ROOT/app/streamlit_app.py
