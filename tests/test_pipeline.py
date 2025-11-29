"""
Unit tests for the ML pipeline components.
These tests use mock data and don't require the actual dataset.
"""

import pytest
import pandas as pd
import numpy as np
from src.data_loader import load_data
from src.preprocess import clean_data, encode_categorical
from src.feature_engineering import engineer_features
from src.outlier_handler import handle_outliers


@pytest.fixture
def sample_data():
    """Create a small sample dataset for testing."""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'Booking_ID': [f'INN{i:05d}' for i in range(n_samples)],
        'no_of_adults': np.random.randint(1, 4, n_samples),
        'no_of_children': np.random.randint(0, 3, n_samples),
        'no_of_weekend_nights': np.random.randint(0, 3, n_samples),
        'no_of_week_nights': np.random.randint(1, 5, n_samples),
        'type_of_meal_plan': np.random.choice(['Meal Plan 1', 'Meal Plan 2', 'Not Selected'], n_samples),
        'required_car_parking_space': np.random.randint(0, 2, n_samples),
        'room_type_reserved': np.random.choice(['Room_Type 1', 'Room_Type 2', 'Room_Type 3'], n_samples),
        'lead_time': np.random.randint(0, 300, n_samples),
        'arrival_year': np.random.choice([2017, 2018], n_samples),
        'arrival_month': np.random.randint(1, 13, n_samples),
        'arrival_date': np.random.randint(1, 29, n_samples),
        'market_segment_type': np.random.choice(['Online', 'Offline', 'Corporate'], n_samples),
        'repeated_guest': np.random.randint(0, 2, n_samples),
        'no_of_previous_cancellations': np.random.randint(0, 3, n_samples),
        'no_of_previous_bookings_not_canceled': np.random.randint(0, 5, n_samples),
        'avg_price_per_room': np.random.uniform(50, 200, n_samples),
        'no_of_special_requests': np.random.randint(0, 4, n_samples),
        'booking_status': np.random.choice(['Canceled', 'Not_Canceled'], n_samples)
    }
    
    return pd.DataFrame(data)


def test_data_loader_structure(sample_data, tmp_path):
    """Test that data loader returns a DataFrame with expected structure."""
    # Save sample data to temp file
    temp_file = tmp_path / "test_data.csv"
    sample_data.to_csv(temp_file, index=False)
    
    # Load data
    df = load_data(str(temp_file))
    
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert 'booking_status' in df.columns


def test_clean_data(sample_data):
    """Test data cleaning function."""
    # Add some missing values
    df_with_nulls = sample_data.copy()
    df_with_nulls.loc[0, 'no_of_adults'] = np.nan
    
    cleaned_df = clean_data(df_with_nulls)
    
    assert isinstance(cleaned_df, pd.DataFrame)
    assert cleaned_df.isnull().sum().sum() == 0  # No null values


def test_feature_engineering(sample_data):
    """Test feature engineering function."""
    df = sample_data.copy()
    
    # Clean first
    df = clean_data(df)
    
    # Engineer features
    df_engineered = engineer_features(df)
    
    assert isinstance(df_engineered, pd.DataFrame)
    # Check if new features are created
    assert 'total_guests' in df_engineered.columns or len(df_engineered.columns) >= len(df.columns)


def test_encode_categorical(sample_data):
    """Test categorical encoding function."""
    df = sample_data.copy()
    df = clean_data(df)
    df = engineer_features(df)
    
    df_encoded, encoders = encode_categorical(df)
    
    assert isinstance(df_encoded, pd.DataFrame)
    assert isinstance(encoders, dict)
    # Check that categorical columns are encoded
    assert df_encoded.select_dtypes(include=['object']).shape[1] <= df.select_dtypes(include=['object']).shape[1]


def test_handle_outliers(sample_data):
    """Test outlier handling function."""
    df = sample_data.copy()
    df = clean_data(df)
    
    df_no_outliers = handle_outliers(df)
    
    assert isinstance(df_no_outliers, pd.DataFrame)
    assert len(df_no_outliers) > 0


def test_pipeline_integration(sample_data, tmp_path):
    """Test the entire pipeline integration."""
    # Save sample data
    temp_file = tmp_path / "test_data.csv"
    sample_data.to_csv(temp_file, index=False)
    
    # Run pipeline steps
    df = load_data(str(temp_file))
    df = clean_data(df)
    df = handle_outliers(df)
    df = engineer_features(df)
    df_encoded, _ = encode_categorical(df)
    
    # Verify final output
    assert isinstance(df_encoded, pd.DataFrame)
    assert len(df_encoded) > 0
    assert 'booking_status' in df_encoded.columns
    
    # Verify data types are suitable for ML
    numeric_cols = df_encoded.select_dtypes(include=[np.number]).columns
    assert len(numeric_cols) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
