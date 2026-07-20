import pandas as pd
import numpy as np

def generate_asset_registry(num_atms=20000, num_branches=500, seed=42):
    # Set seed for reproducible synthetic data
    np.random.seed(seed)
    
    # 1. Generate our Branch Pool
    # Formats branches as BR_10001 through BR_10500
    branch_ids = [f"BR_{10000 + i}" for i in range(1, num_branches + 1)]
    
    # Define realistic profiles for the locations
    location_profiles = ['RETAIL_BRANCH', 'COMMERCIAL_HUB', 'DRIVE_THRU_ONLY', 'OFFSITE_KIOSK']
    branch_profile_map = {b: np.random.choice(location_profiles, p=[0.50, 0.20, 0.15, 0.15]) for b in branch_ids}

    # 2. Estimate total devices based on ATM count
    # If we have 20,000 ATMs, let's assume we also have teller infrastructure distributed 
    # across our 500 branches (approx 4-6 teller devices per brick-and-mortar branch)
    records = []
    
    # Generate the 20,000 ATMs
    for i in range(1, num_atms + 1):
        device_id = f"ATM_{100000 + i}"
        assigned_branch = np.random.choice(branch_ids)
        profile = branch_profile_map[assigned_branch]
        
        # Offsite kiosks or drive-thrus are rarely recyclers. Traditional branches have a higher mix.
        if profile in ['DRIVE_THRU_ONLY', 'OFFSITE_KIOSK']:
            is_recycling = np.random.choice([True, False], p=[0.05, 0.95])
        else:
            is_recycling = np.random.choice([True, False], p=[0.30, 0.70])
            
        records.append({
            'device_id': device_id,
            'device_type': 'ATM',
            'is_recycling': is_recycling,
            'branch_id': assigned_branch,
            'location_profile': profile,
            'max_capacity_notes': 10000 if is_recycling else 8000 # 4 cassettes x ~2000-2500 notes
        })
        
    # Generate the Teller Infrastructure for the 500 branches
    # (Note: Offsite kiosks and drive-thru-only locations don't have indoor teller lines)
    for branch_id in branch_ids:
        profile = branch_profile_map[branch_id]
        if profile in ['DRIVE_THRU_ONLY', 'OFFSITE_KIOSK']:
            continue
            
        # Standard branches typically have 2 TCRs, 1 TCD, and a couple of backup traditional cash drawers
        num_tcrs = np.random.randint(1, 4)  # 1 to 3 Teller Cash Recyclers
        num_tcds = np.random.randint(0, 2)  # 0 to 1 Teller Cash Dispensers
        num_drawers = np.random.randint(2, 5) # 2 to 4 manual backup cash drawers
        
        # Add TCRs (Always recycling by definition)
        for t in range(1, num_tcrs + 1):
            records.append({
                'device_id': f"TCR_{branch_id[-3:]}_{t}",
                'device_type': 'TCR',
                'is_recycling': True,
                'branch_id': branch_id,
                'location_profile': profile,
                'max_capacity_notes': 12000 # Large indoor vault capacities
            })
            
        # Add TCDs (Always dispense-only, non-recycling)
        for d in range(1, num_tcds + 1):
            records.append({
                'device_id': f"TCD_{branch_id[-3:]}_{d}",
                'device_type': 'TCD',
                'is_recycling': False,
                'branch_id': branch_id,
                'location_profile': profile,
                'max_capacity_notes': 6000
            })
            
        # Add Manual Cash Drawers (Non-recycling structural system limits)
        for c in range(1, num_drawers + 1):
            records.append({
                'device_id': f"CDR_{branch_id[-3:]}_{c}",
                'device_type': 'CASH_DRAWER',
                'is_recycling': False,
                'branch_id': branch_id,
                'location_profile': profile,
                'max_capacity_notes': 3000
            })

    # 3. Compile and Export
    df = pd.DataFrame(records)
    return df

if __name__ == "__main__":
    print("Generating synthetic asset registry...")
    # Generate 20k ATMs mapped across 500 branches alongside corresponding teller tech
    asset_df = generate_asset_registry(num_atms=20000, num_branches=500)
    
    output_filename = "asset_registry.csv"
    asset_df.to_csv(output_filename, index=False)
    
    print(f"Success! Generated {len(asset_df):,} total cash-handling assets.")
    
    # Print out distribution summary for validation
    print("\nDevice Type Distribution Summary:")
    print(asset_df['device_type'].value_counts())
    
    print("\nRecycling Capability Breakdown:")
    print(asset_df.groupby(['device_type', 'is_recycling']).size().unstack(fill_value=0))
    
    print("\nSample Data Preview (Top 5 rows):")
    print(asset_df.head())