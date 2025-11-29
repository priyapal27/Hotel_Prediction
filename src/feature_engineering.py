import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Creates new features for the dataset.
    
    Args:
        df (pd.DataFrame): DataFrame.
        
    Returns:
        pd.DataFrame: DataFrame with new features.
    """
    # 1. Total stay nights
    df['total_stay_nights'] = df['no_of_weekend_nights'] + df['no_of_week_nights']
    
    # 2. Total guests
    # Note: 'no_of_adults' and 'no_of_children' exist. 'babies' is not in this dataset based on EDA output.
    df['total_guests'] = df['no_of_adults'] + df['no_of_children']
    
    # 3. Booking lead time category
    # Short: < 7 days, Medium: 7-30 days, Long: > 30 days
    def get_lead_time_category(days):
        if days < 7:
            return 'Short'
        elif days <= 30:
            return 'Medium'
        else:
            return 'Long'
    
    df['lead_time_category'] = df['lead_time'].apply(get_lead_time_category)
    
    # 4. Average ADR per person
    # Avoid division by zero
    df['avg_price_per_person'] = df.apply(
        lambda row: row['avg_price_per_room'] / row['total_guests'] if row['total_guests'] > 0 else 0, 
        axis=1
    )
    
    # 5. Weekend booking flag
    df['is_weekend_booking'] = df['no_of_weekend_nights'].apply(lambda x: 1 if x > 0 else 0)
    
    print("Feature engineering completed.")
    return df
