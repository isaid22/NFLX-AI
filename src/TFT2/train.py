# train.py
import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss

from config import TrainingConfig
from dataset import prepare_data_loaders

def main():
    # Set PyTorch float32 matrix multiplication precision for optimal Tensor Core utilization on RTX 4060
    torch.set_float32_matmul_precision("medium")

    # 1. Pipeline Data Preparation
    train_loader, val_loader, train_dataset = prepare_data_loaders()

    # 2. Configure Standard TensorBoard Tracking Metrics
    # PyTorch Lightning natively handles logging training vs. validation loss, 
    # overlaying them on a single chart in TensorBoard when grouped under the same sub-directory name space.
    logger = TensorBoardLogger(
        save_dir=TrainingConfig.LOG_DIR,
        name="ATM_TFT_Forecaster",
        default_hp_metric=False
    )

    # 3. Establish Training Strategy Callpoints
    checkpoint_callback = ModelCheckpoint(
        dirpath=TrainingConfig.MODEL_CHECKPOINT_DIR,
        filename="tft-epoch={epoch:02d}-val_loss={val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=2
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=2, # Halts execution if the validation parameters fail to improve for 2 straight epochs
        mode="min"
    )

    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    # 4. Initialize Network Weights Configuration Architecture Mapping
    print("Building Temporal Fusion Transformer Network Graph...")
    tft = TemporalFusionTransformer.from_dataset(
        train_dataset,
        learning_rate=TrainingConfig.LEARNING_RATE,
        hidden_size=TrainingConfig.HIDDEN_SIZE,
        attention_head_size=TrainingConfig.ATTENTION_HEADS,
        dropout=TrainingConfig.DROPOUT,
        loss=QuantileLoss(), # Standard output for tracking bounds [0.1, 0.5, 0.9]
        reduce_on_plateau_patience=4
    )
    print(f"Network Parameters Created. Total Model Size Count: {tft.size()/1e6:.2f}M parameters.")

    # 5. Define Driver Engine Parameters Execution (Targeting single RTX 4060 GPU)
    trainer = pl.Trainer(
        max_epochs=TrainingConfig.EPOCHS,
        accelerator="gpu",
        devices=1,                            # Binds explicitly to your local RTX4060
        gradient_clip_val=TrainingConfig.GRADIENT_CLIP_VAL,
        logger=logger,
        callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
        precision="bf16-mixed"                # Uses Bfloat16 to utilize Tensor Cores without FP16 overflow issues
    )

    # 6. Execute Training Workload Pipeline
    print("Beginning Training Run Operation...")
    trainer.fit(
        tft,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader
    )

if __name__ == "__main__":
    main()