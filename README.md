# Hotel Booking Cancellation Prediction

A machine learning pipeline to predict hotel booking cancellations using various ML algorithms including Logistic Regression, Random Forest, and XGBoost.

## Project Structure

```
.
├── .github/
│   └── workflows/
│       ├── test_pipeline.yml      # Automated code quality checks (runs on every push)
│       └── ml_pipeline.yml        # Manual ML training workflow
├── src/
│   ├── data_loader.py            # Data loading utilities
│   ├── preprocess.py             # Data cleaning and preprocessing
│   ├── feature_engineering.py    # Feature creation
│   ├── outlier_handler.py        # Outlier detection and handling
│   ├── train.py                  # Model training and hyperparameter tuning
│   ├── evaluate.py               # Model evaluation metrics
│   └── eda.py                    # Exploratory data analysis
├── tests/
│   └── test_pipeline.py          # Unit tests for pipeline components
├── main.py                       # Main pipeline execution script
└── requirements.txt              # Python dependencies
```

## Features

- **Data Preprocessing**: Handles missing values, outliers, and data cleaning
- **Feature Engineering**: Creates meaningful features from raw data
- **Class Imbalance Handling**: Uses SMOTE for balanced training
- **Multiple Models**: Trains and compares Logistic Regression, Random Forest, and XGBoost
- **Hyperparameter Tuning**: Grid search for optimal model parameters
- **Model Evaluation**: Comprehensive metrics including accuracy, precision, recall, F1-score
- **CI/CD Integration**: Automated testing and code quality checks

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare the dataset**:
   - Place `Hotel Reservations.csv` in the project root directory
   - The dataset should contain booking information with a `booking_status` target column

## Usage

### Local Execution

Run the complete ML pipeline:

```bash
python main.py
```

This will:
1. Load and clean the data
2. Handle outliers
3. Engineer features
4. Train multiple models
5. Evaluate and select the best model
6. Save the best model to `models/best_model.pkl`

### Running Tests

Run unit tests to validate pipeline components:

```bash
pytest tests/ -v
```

## CI/CD Workflows

### Automated Code Quality Checks

The `test_pipeline.yml` workflow runs automatically on every push and pull request:
- Linting with flake8
- Project structure validation
- Import validation
- Unit tests (with mock data)

### Manual ML Training

The `ml_pipeline.yml` workflow can be triggered manually from the GitHub Actions tab:
1. Go to the "Actions" tab in your GitHub repository
2. Select "ML Pipeline (Manual)"
3. Click "Run workflow"

**Note**: This workflow requires the `Hotel Reservations.csv` dataset. You have two options:
- Upload the dataset to your repository (if it's not too large)
- Set up cloud storage (S3, GCS) and modify the workflow to download the data

## Model Output

After successful training, the pipeline generates:
- **Best Model**: Saved to `models/best_model.pkl`
- **Evaluation Metrics**: Displayed in console and logs
- **Feature Importance**: Top 10 most important features
- **Model Comparison**: Performance comparison of all trained models

## Dataset Requirements

The dataset should include the following columns:
- `Booking_ID`: Unique booking identifier
- `no_of_adults`: Number of adults
- `no_of_children`: Number of children
- `no_of_weekend_nights`: Weekend nights booked
- `no_of_week_nights`: Weekday nights booked
- `type_of_meal_plan`: Meal plan type
- `required_car_parking_space`: Parking requirement
- `room_type_reserved`: Room type
- `lead_time`: Days between booking and arrival
- `arrival_year`, `arrival_month`, `arrival_date`: Arrival date components
- `market_segment_type`: Market segment
- `repeated_guest`: Whether guest has stayed before
- `no_of_previous_cancellations`: Previous cancellations count
- `no_of_previous_bookings_not_canceled`: Previous successful bookings
- `avg_price_per_room`: Average room price
- `no_of_special_requests`: Number of special requests
- `booking_status`: Target variable (Canceled/Not_Canceled)

## Troubleshooting

### GitHub Actions Pipeline Fails

If the ML training pipeline fails:
1. Ensure the dataset is available (either in the repo or via cloud storage)
2. Check the workflow logs for specific error messages
3. The code quality checks workflow should still pass even without the dataset

### Local Execution Issues

- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Verify the dataset file exists at `Hotel Reservations.csv`
- Check Python version (3.9+ recommended)

## License

This project is for educational and assessment purposes.
