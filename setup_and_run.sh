#!/bin/bash

# Create a new conda environment
conda create --name force-pred -y

# Initialize conda for shell use
conda init

# Activate the new environment
conda activate force-pred

# Install required Python packages
pip install -r requirements.txt

# Run the model training script
python train.py
