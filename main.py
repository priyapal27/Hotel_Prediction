import logging
import sys
import matplotlib
matplotlib.use('Agg')
from src.data_loader import load_data
from src.preprocess import clean_data, encode_categorical
from src.feature_engineering import engineer_features
from src.outlier_handler import handle_outliers
from src.train import train_models

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("pipeline.log"),
        logging.StreamHandler(sys.stdout)
    ]
)

def main():
    logging.info("Starting Hotel Booking Cancellation Prediction Pipeline")
    
    try:
        # 1. Load Data
        file_path = "Hotel Reservations.csv"
        logging.info(f"Loading data from {file_path}")
        df = load_data(file_path)
        
        # 2. Preprocess
        logging.info("Cleaning data...")
        df = clean_data(df)
        
        logging.info("Handling outliers...")
        df = handle_outliers(df)
        
        logging.info("Engineering features...")
        df = engineer_features(df)
        
        logging.info("Encoding categorical variables...")
        df, _ = encode_categorical(df)
        
        # 3. Train and Evaluate
        logging.info("Training and evaluating models...")
        best_model = train_models(df)
        
        logging.info("Pipeline completed successfully.")
        
    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
