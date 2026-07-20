import pandas as pd
import numpy as np
import os
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime

def generate_lean_transaction_parquet(asset_registry_path, calendar_path, output_path, seed=42):
    np.random.seed(seed)
    
    # 1. Load the structural dependencies
    print("Loading asset registry and calendar lookup matrices...")
    assets = pd.read_csv(asset_registry_path)
    calendar = pd.read_csv(calendar_path)
    
    calendar['date'] = pd.to_datetime(calendar['date'])
    
    min_historical_date = pd.to_datetime("2025-01-01")
    max_historical_date = pd.to_datetime("2026-05-25") 
    
    historical_calendar = calendar[
        (calendar['date'] >= min_historical_date) & 
        (calendar['date'] <= max_historical_date)
    ].copy()
    
    dates_pool = historical_calendar['date'].values
    num_days = len(dates_pool)
    print(f"Compressed training history window size down to: {num_days} days.")
    
    is_weekend = historical_calendar['day_of_week'].isin(['SATURDAY', 'SUNDAY']).values
    is_payday = historical_calendar['is_payday_cycle'].values
    is_holiday = historical_calendar['is_federal_holiday'].values
    days_to_holiday = historical_calendar['days_until_holiday'].values
    
    denominations = [5, 20, 100]
    directions = ['WITHDRAWAL', 'DEPOSIT']
    
    denom_weights = {5: 0.15, 20: 0.65, 100: 0.20}
    device_scale = {'ATM': 1.0, 'TCR': 2.5, 'TCD': 1.5, 'CASH_DRAWER': 0.5}

    unique_branches = assets['branch_id'].unique()
    total_branches = len(unique_branches)
    
    print(f"Beginning streaming transaction generation across {total_branches} branches...")
    
    if os.path.exists(output_path):
        os.remove(output_path)
        
    total_rows_written = 0
    parquet_writer = None
    
    # 2. Process branch-by-branch
    for idx, branch in enumerate(unique_branches):
        branch_assets = assets[assets['branch_id'] == branch]
        branch_rows = []
        
        is_branch_open = historical_calendar['is_branch_open'].values
        
        for _, asset in branch_assets.iterrows():
            dev_id = asset['device_id']
            dev_type = asset['device_type']
            is_recycler = asset['is_recycling']
            base_scale = device_scale[dev_type] * np.random.uniform(0.7, 1.3)
            
            for denom in denominations:
                w_denom = denom_weights[denom]
                
                for direction in directions:
                    if direction == 'DEPOSIT' and dev_type == 'TCD':
                        continue 
                    if direction == 'DEPOSIT' and dev_type == 'ATM' and not is_recycler:
                        dir_scale = 0.25 
                    else:
                        dir_scale = 1.0 if direction == 'WITHDRAWAL' else 0.8
                        
                    base_lambda = 50 * base_scale * w_denom * dir_scale
                    lambdas = np.full(num_days, base_lambda)
                    
                    lambdas = np.where(is_weekend & (dev_type != 'ATM'), lambdas * 0.05, lambdas)
                    lambdas = np.where(is_weekend & (dev_type == 'ATM'), lambdas * 1.4, lambdas)
                    lambdas = np.where(is_payday, lambdas * 1.8, lambdas)
                    lambdas = np.where(is_holiday, lambdas * 0.1, lambdas)
                    lambdas = np.where((days_to_holiday <= 3) & (days_to_holiday > 0), lambdas * 1.3, lambdas)
                    
                    if dev_type != 'ATM':
                        lambdas = np.where(~is_branch_open, 0, lambdas)

                    bill_counts = np.random.poisson(lambdas)
                    
                    downtime_mask = np.random.choice([0, 1], size=num_days, p=[0.01, 0.99])
                    bill_counts = bill_counts * downtime_mask
                    
                    df_set = pd.DataFrame({
                        'date': dates_pool,
                        'device_id': dev_id,
                        'denomination': denom,
                        'direction': direction,
                        'bill_count': bill_counts
                    })
                    
                    df_set['device_id'] = df_set['device_id'].astype(str) # PyArrow handles text cleaner as strings
                    df_set['denomination'] = df_set['denomination'].astype('int8')
                    df_set['direction'] = df_set['direction'].astype(str)
                    df_set['bill_count'] = df_set['bill_count'].astype('int32')
                    
                    branch_rows.append(df_set)
                    
        if branch_rows:
            chunk_df = pd.concat(branch_rows, ignore_index=True)
            
            # Convert the Pandas DataFrame chunk to a native PyArrow Table
            table = pa.Table.from_pandas(chunk_df, preserve_index=False)
            
            # Initialize the writer with the first chunk's schema
            if parquet_writer is None:
                parquet_writer = pq.ParquetWriter(output_path, table.schema, compression='snappy')
            
            # Stream write the table directly to disk
            parquet_writer.write_table(table)
            total_rows_written += len(chunk_df)
            
        if (idx + 1) % 50 == 0 or (idx + 1) == total_branches:
            print(f"  Processed [{idx + 1}/{total_branches}] branches... Total records compiled: {total_rows_written:,}")

    # CRITICAL: Always close the stream writer to cleanly finalize metadata footprints
    if parquet_writer is not None:
        parquet_writer.close()

    print(f"\nSuccess! Completed generating optimized Parquet data ledger.")
    print(f"Final Destination File: {output_path} ({total_rows_written:,} records)")

if __name__ == "__main__":
    REGISTRY_FILE = "asset_registry.csv"
    CALENDAR_FILE = "operational_calendar.csv"
    PARQUET_OUTPUT_FILE = "transaction_history.parquet"
    
    if not os.path.exists(REGISTRY_FILE) or not os.path.exists(CALENDAR_FILE):
        print(f"Error: Missing structural prerequisites.")
    else:
        start_time = datetime.now()
        generate_lean_transaction_parquet(REGISTRY_FILE, CALENDAR_FILE, PARQUET_OUTPUT_FILE)
        end_time = datetime.now()
        print(f"Total processing runtime duration: {end_time - start_time}")