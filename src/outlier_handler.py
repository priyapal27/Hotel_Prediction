import pandas as pd
import numpy as np

def handle_outliers(df):
    """
    Detects and caps outliers in numerical columns.
    
    Args:
        df (pd.DataFrame): DataFrame.
        
    Returns:
        pd.DataFrame: DataFrame with capped outliers.
    """
    # Columns to check for outliers
    numeric_cols = ['lead_time', 'avg_price_per_room', 'no_of_previous_cancellations']
    
    for col in numeric_cols:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Cap values
            df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
            df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
            
            print(f"Handled outliers for {col}")
            
    return df
