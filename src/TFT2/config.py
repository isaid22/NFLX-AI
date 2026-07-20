# config.py
import os

class TrainingConfig:
    # --- File Paths ---
    TRANSACTION_PATH = "transaction_history.parquet"
    REGISTRY_PATH = "asset_registry.csv"
    CALENDAR_PATH = "operational_calendar.csv"
    LOG_DIR = "tb_logs"
    MODEL_CHECKPOINT_DIR = "checkpoints"

    # --- Hardware Constraints (Optimized for Laptop RTX 4060 8GB) ---
    BATCH_SIZE = 128             # Lower if you encounter CUDA OOM errors
    NUM_WORKERS = 4              # Match CPU cores for background data pre-fetching
    PIN_MEMORY = True            # Speeds up host-to-device (RAM to GPU) transfers
    
    # --- Local Subsampling Configuration (To Prevent System OOM) ---
    # Set to a positive integer to train on a compact subset of branches (e.g., 2), or None for the full dataset.
    SUBSET_BRANCH_COUNT = 2

    # --- TFT Temporal Framing Parameters ---
    MAX_ENCODER_LENGTH = 90      # Lookback: Model reviews the past 90 days of history
    MAX_PREDICTION_LENGTH = 35   # Horizon: Predict the next 35 days sequentially

    # --- TFT Network Hyperparameters ---
    EPOCHS = 10                  # Max training epochs
    LEARNING_RATE = 1e-3
    HIDDEN_SIZE = 64             # Size of hidden layers in LSTM and Attention components
    ATTENTION_HEADS = 4          # Number of self-attention heads
    DROPOUT = 0.15               # Prevents overfitting on high-frequency noise
    GRADIENT_CLIP_VAL = 0.5      # Prevents exploding gradients in long timelines

    # --- Target Splitting Cut-Offs ---
    # Data max is 2026-05-25. Let's carve out the exact final slices.
    VALIDATION_CUTOFF = "2026-04-20"  # Train up to here
    # Test/Holdout handles everything past this date automatically