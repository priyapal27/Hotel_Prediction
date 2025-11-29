import pandas as pd
from sklearn.preprocessing import LabelEncoder

def clean_data(df):
    """
    Performs data cleaning steps.
    
    Args:
        df (pd.DataFrame): Raw DataFrame.
        
    Returns:
        pd.DataFrame: Cleaned DataFrame.
    """
    # Drop Booking_ID as it's not useful for prediction
    if 'Booking_ID' in df.columns:
        df = df.drop('Booking_ID', axis=1)
        
    # Check for missing values (already confirmed none in EDA, but good practice)
    if df.isnull().sum().sum() > 0:
        print("Warning: Missing values found. Filling with mode/mean.")
        # Simple strategy: fill numeric with mean, categorical with mode
        for col in df.columns:
            if df[col].dtype in ['float64', 'int64']:
                df[col] = df[col].fillna(df[col].mean())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
                
    return df

def encode_categorical(df):
    """
    Encodes categorical variables.
    
    Args:
        df (pd.DataFrame): DataFrame with categorical columns.
        
    Returns:
        pd.DataFrame: DataFrame with encoded columns.
        dict: Dictionary of LabelEncoders for inverse transform if needed.
    """
    le_dict = {}
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le
        print(f"Encoded {col}")
        
    return df, le_dict
