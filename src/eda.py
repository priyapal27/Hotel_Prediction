import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# Add parent directory to path to allow imports from src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_loader import load_data

# Set plot style
sns.set(style="whitegrid")

def perform_eda(file_path):
    print("--- Starting Exploratory Data Analysis ---")
    
    # Load Data
    df = load_data(file_path)
    
    # 1. Dataset Summary
    print("\n1. Dataset Shape:")
    print(df.shape)
    
    # ... (rest of the logic is same, but I need to reproduce it)
    
    print("\n2. Data Types:")
    print(df.dtypes)
    
    print("\n3. Missing Values:")
    print(df.isnull().sum())
    
    print("\n4. Duplicates:")
    duplicates = df.duplicated().sum()
    print(f"Number of duplicate rows: {duplicates}")
    
    # 5. Basic Statistics
    print("\n5. Basic Statistics:")
    print(df.describe())
    
    # Visualizations
    output_dir = "eda_outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    # Target Variable Distribution
    if 'booking_status' in df.columns:
        plt.figure(figsize=(6, 4))
        sns.countplot(x='booking_status', data=df)
        plt.title('Distribution of Booking Status')
        plt.savefig(f"{output_dir}/booking_status_distribution.png")
        print(f"\nSaved booking_status_distribution.png to {output_dir}")
    
    # Correlation Matrix (Numerical only)
    plt.figure(figsize=(12, 10))
    numerical_df = df.select_dtypes(include=['float64', 'int64'])
    corr = numerical_df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm')
    plt.title('Correlation Matrix')
    plt.savefig(f"{output_dir}/correlation_matrix.png")
    print(f"Saved correlation_matrix.png to {output_dir}")
    
    print("\n--- EDA Completed ---")

if __name__ == "__main__":
    # Assuming the file is in the src directory, and data is in root
    # We need to point to the file in the root directory
    FILE_PATH = os.path.join(os.path.dirname(__file__), '..', "Hotel Reservations.csv")
    perform_eda(FILE_PATH)
