# dataset.py
import pandas as pd
from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from config import TrainingConfig

def prepare_data_loaders():
    print("Reading and joining relational data sources...")
    
    # Load metadata and sync text columns to standard string objects
    assets = pd.read_csv(TrainingConfig.REGISTRY_PATH)
    assets['device_id'] = assets['device_id'].astype(str)
    assets['branch_id'] = assets['branch_id'].astype(str)
    
    # Subsampling branch logic to prevent local system Out-Of-Memory (OOM) failures
    if getattr(TrainingConfig, 'SUBSET_BRANCH_COUNT', None) is not None:
        selected_branches = assets['branch_id'].unique()[:TrainingConfig.SUBSET_BRANCH_COUNT].tolist()
        assets = assets[assets['branch_id'].isin(selected_branches)].copy()
        selected_devices = assets['device_id'].tolist()
        print(f"Limiting to first {TrainingConfig.SUBSET_BRANCH_COUNT} branches ({len(selected_devices)} devices) for local resource footprint optimization.")
        df = pd.read_parquet(TrainingConfig.TRANSACTION_PATH, filters=[('device_id', 'in', selected_devices)])
    else:
        df = pd.read_parquet(TrainingConfig.TRANSACTION_PATH)
    
    # Cast target bill_count explicitly to standard float32 representation
    # This avoids PyTorch finfo type compatibility check errors under target normalizer processing
    df['bill_count'] = df['bill_count'].astype('float32')
    
    calendar = pd.read_csv(TrainingConfig.CALENDAR_PATH)
    calendar['date'] = pd.to_datetime(calendar['date'])
    # Deduplicate calendar to a unique timeline sequence (since all branch entities share standard calendar bounds)
    calendar = calendar[calendar['branch_id'] == calendar['branch_id'].iloc[0]].drop(columns=['branch_id'])
    
    # Execute structural joins
    df = df.merge(assets, on='device_id', how='left')
    df = df.merge(calendar, on='date', how='left')
    
    # Convert dates to a sequential integer time index required by PyTorch Forecasting
    df['time_idx'] = (df['date'] - df['date'].min()).dt.days
    
    # Create a unified unique group identifier for each specific time-series track
    # 22,000 devices * 3 denominations * 2 directions = 132,000 unique series entities
    df['series_id'] = df['device_id'] + "_" + df['denomination'].astype(str) + "_" + df['direction'].astype(str)
    
    # Convert categoricals to strings for the embedder layer
    df['denomination'] = df['denomination'].astype(str)
    df['device_type'] = df['device_type'].astype(str)
    df['location_profile'] = df['location_profile'].astype(str)
    df['day_of_week'] = df['day_of_week'].astype(str)
    
    # Cast booleans explicitly to strings so TFT recognizes them as categorical classes
    df['is_recycling'] = df['is_recycling'].astype(str)
    df['is_branch_open'] = df['is_branch_open'].astype(str)
    df['is_federal_holiday'] = df['is_federal_holiday'].astype(str)
    df['is_payday_cycle'] = df['is_payday_cycle'].astype(str)

    # Programmatic Time-Split Segmentation
    cutoff_date = pd.to_datetime(TrainingConfig.VALIDATION_CUTOFF)
    # The validation set needs lookback history (encoder window) before the cutoff
    # to construct the input sequences for predicting future horizons.
    val_start_date = cutoff_date - pd.Timedelta(days=TrainingConfig.MAX_ENCODER_LENGTH)
    
    df_train = df[df['date'] <= cutoff_date].copy()
    df_val = df[df['date'] > val_start_date].copy()

    print(f"Instantiating TimeSeriesDataSet architecture maps...")
    
    training_dataset = TimeSeriesDataSet(
        df_train,
        time_idx="time_idx",
        target="bill_count",
        group_ids=["series_id"],
        min_encoder_length=TrainingConfig.MAX_ENCODER_LENGTH // 2, 
        max_encoder_length=TrainingConfig.MAX_ENCODER_LENGTH,
        min_prediction_length=1,
        max_prediction_length=TrainingConfig.MAX_PREDICTION_LENGTH,
        
        # Mapping static dimensions to categorical feature embeddings
        static_categoricals=["device_id", "branch_id", "device_type", "is_recycling", "location_profile", "denomination", "direction"],
        static_reals=["max_capacity_notes"],
        
        # Temporal properties changing dynamically but deterministic (Known Future Inputs)
        time_varying_known_categoricals=["day_of_week", "is_branch_open", "is_federal_holiday", "is_payday_cycle"],
        time_varying_known_reals=["day_of_month", "days_until_holiday"],
        
        # Historical target information (Observed Past Inputs)
        time_varying_unknown_categoricals=[],
        time_varying_unknown_reals=["bill_count"],
        
        # Group normalization normalizes values scale specifically per entity id tracking loop
        target_normalizer=GroupNormalizer(groups=["series_id"], transformation="softplus"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    # Generate the validation data format using the training dataset metadata blueprint
    validation_dataset = TimeSeriesDataSet.from_dataset(training_dataset, df_val, predict=True, stop_randomization=True)

    # Convert to standard PyTorch DataLoaders
    train_dataloader = training_dataset.to_dataloader(
        train=True, 
        batch_size=TrainingConfig.BATCH_SIZE, 
        num_workers=TrainingConfig.NUM_WORKERS,
        pin_memory=TrainingConfig.PIN_MEMORY
    )
    
    val_dataloader = validation_dataset.to_dataloader(
        train=False, 
        batch_size=TrainingConfig.BATCH_SIZE * 4, # Validation memory requirements are lower (no gradients)
        num_workers=TrainingConfig.NUM_WORKERS,
        pin_memory=TrainingConfig.PIN_MEMORY
    )

    return train_dataloader, val_dataloader, training_dataset