import pandas as pd
import numpy as np
import holidays

def generate_calendar(start_year=2023, end_year=2030, branch_list=None):
    # 1. Generate the base date range
    start_date = f"{start_year}-01-01"
    end_date = f"{end_year}-12-31"
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Create base dataframe
    df = pd.DataFrame({'date': dates})
    
    # 2. Extract Core Temporal Features
    df['day_of_week'] = df['date'].dt.day_name().str.upper()
    df['day_of_month'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    
    # 3. Handle Federal Holidays using the holidays library (US regional standard)
    us_holidays = holidays.US(years=range(start_year, end_year + 1))
    df['is_federal_holiday'] = df['date'].apply(lambda x: x in us_holidays)
    
    # Calculate Days Until Next Holiday (Crucial for TFT to anticipate cash runs)
    holiday_dates = sorted(list(us_holidays.keys()))
    # Filter holidays to match our range bounds to avoid boundary lookup errors
    holiday_series = pd.Series(holiday_dates)
    
    def get_days_until_holiday(current_date):
        # Find the next holiday that is >= current_date
        future_holidays = holiday_series[holiday_series >= current_date.date()]
        if not future_holidays.empty:
            return (future_holidays.iloc[0] - current_date.date()).days
        return 999 # Fallback if beyond known holiday array
        
    df['days_until_holiday'] = df['date'].apply(get_days_until_holiday)
    
    # 4. Standard Banking Payday Logic (1st and 15th of the month)
    # If the 1st or 15th falls on a weekend, payroll often hits on the preceding Friday
    df['is_payday_cycle'] = False
    
    # Target standard days
    paydays = [1, 15]
    
    for idx, row in df.iterrows():
        dt = row['date']
        # Direct hit on 1st or 15th (assuming weekday)
        if dt.day in paydays and dt.dayofweek < 5:
            df.at[idx, 'is_payday_cycle'] = True
        # If payday is Saturday, shift to Friday
        elif dt.dayofweek == 4 and (dt + pd.Timedelta(days=1)).day in paydays:
            df.at[idx, 'is_payday_cycle'] = True
        # If payday is Sunday, shift to Friday
        elif dt.dayofweek == 4 and (dt + pd.Timedelta(days=2)).day in paydays:
            df.at[idx, 'is_payday_cycle'] = True

    # 5. Month End / Month Start Flags
    df['is_month_start'] = df['date'].dt.is_month_start
    df['is_month_end'] = df['date'].dt.is_month_end

    # 6. Replicate Calendar Across Branches if provided
    if branch_list:
        # Cross join (Cartesian product) to create a row for every date-branch combo
        branches_df = pd.DataFrame({'branch_id': branch_list})
        df = df.merge(branches_df, how='cross')
        
        # Branch operational logic (e.g., standard branches closed on Sundays & Federal Holidays)
        # Tellers won't be open, though external ATMs still run.
        is_sunday = df['day_of_week'] == 'SUNDAY'
        df['is_branch_open'] = ~(is_sunday | df['is_federal_holiday'])
        
        # Reorder columns to place branch_id up front
        cols = ['date', 'branch_id'] + [c for c in df.columns if c not in ['date', 'branch_id']]
        df = df[cols]
    else:
        # If no branch list is provided, default operational flag to standard week definition
        df['is_branch_open'] = ~(df['day_of_week'] == 'SUNDAY' | df['is_federal_holiday'])

    return df

# --- Execution Example ---
if __name__ == "__main__":
    # Example branch network footprint
    mock_branches = ['BR_TX_DALLAS01', 'BR_TX_AUSTIN01', 'BR_TX_HOUSTON01']
    
    print("Generating operational calendar (2023 - 2030)...")
    calendar_data = generate_calendar(start_year=2023, end_year=2030, branch_list=mock_branches)
    
    # Save to CSV
    output_filename = "operational_calendar.csv"
    calendar_data.to_csv(output_filename, index=False)
    print(f"Success! Saved {len(calendar_data):,} rows to '{output_filename}'.")
    
    # Quick preview of a known holiday window (e.g., late December 2026)
    preview = calendar_data[
        (calendar_data['branch_id'] == 'BR_TX_DALLAS01') & 
        (calendar_data['date'].between('2026-12-23', '2026-12-26'))
    ]
    print("\nSample Output Data Preview:")
    print(preview[['date', 'branch_id', 'day_of_week', 'is_federal_holiday', 'days_until_holiday', 'is_branch_open']])