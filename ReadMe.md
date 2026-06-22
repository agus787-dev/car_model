# Car Model Classification Project

This project implements a modular machine learning pipeline for classifying car brands using vehicle attributes, pricing, and descriptions. The pipeline includes data loading, preprocessing, feature engineering, and multi-algorithm model training with comprehensive evaluation metrics.

## Project Overview

The goal is to predict car brands (Chevrolet, Daewoo, KIA, BYD, Hyundai, Chery, Mercedes-Benz) based on features extracted from car listings including price, year, model name, trim, description, and location.

## Dataset

- **Source**: `data/merged/all_brands.csv` - Merged car listings from multiple brands
- **Size**: 1,500 samples with 7 columns
- **Features**:
  - `brand`: Target variable (car brand)
  - `model`: Car model name
  - `trim`: Trim variant  
  - `price`: Sale price
  - `year`: Year of manufacture
  - `description`: Full vehicle description text
  - `place`: Location/city of listing

## Project Structure

```
car_model/
├── ReadMe.md                          # This file
├── requirements.txt                   # Python dependencies
├── data/
│   ├── brands/                        # Individual brand CSV files
│   ├── merged/                        # Merged dataset
│   └── preprocessed/                  # Processed train/test splits
├── models/                            # Saved trained models
│   └── baseline/                      # Baseline model results
├── logs/                              # Training and preprocessing logs
├── notebooks/                         # Jupyter notebooks for exploration
│   ├── eda.ipynb                      # Exploratory data analysis
│   ├── preprocessing.ipynb            # Data preprocessing
│   ├── feature_engineering.ipynb      # Feature engineering workflow
│   └── data_extraction.ipynb          # Data collection
├── scripts/                           # Executable scripts
│   ├── preprocessing.py               # Data preprocessing pipeline
│   ├── modeling.py                    # Model training and evaluation
│   └── data_extraction.py             # Data extraction from source
├── src/                               # Core source code modules
│   ├── data_loader.py                 # Data loading and splitting
│   ├── preprocess.py                  # Preprocessing class (fillna, encoding, scaling)
│   ├── feature_engineering.py         # Feature engineering and selection
│   ├── model.py                       # Model training and evaluation
│   └── logger.py                      # Logging utility
└── myenv/                             # Python virtual environment
```

## Setup and Installation

### Prerequisites
- Python 3.9+
- pip or conda

### Installation

1. **Clone/Extract the project**
   ```bash
   cd car_model
   ```

2. **Create virtual environment**
   ```bash
   python -m venv myenv
   source myenv/bin/activate  # On Windows: myenv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Workflow

### Step 1: Data Preprocessing

Prepare the raw data for modeling:

```bash
python scripts/preprocessing.py
```

This script:
- Loads merged dataset from `data/merged/all_brands.csv`
- Fills missing values (mean for numeric, mode for categorical)
- Applies label encoding to categorical variables
- Normalizes numeric features using StandardScaler
- Splits into train/test sets (80/20)
- Saves preprocessed data to `data/preprocessed/`

**Output files**:
- `x_train.csv` - Training features
- `x_test.csv` - Test features
- `y_train.csv` - Training labels
- `y_test.csv` - Test labels
- `preprocessed_data.csv` - Full dataset with target

### Step 2: Feature Engineering (Optional)

Enhance features for better model performance:

See `notebooks/feature_engineering.ipynb` for:
- Feature creation (age, price_per_year, indicator flags)
- Skewness analysis and log transformation
- Feature selection using Lasso and RandomForest
- Handling multiclass targets

### Step 3: Model Training and Evaluation

Train and evaluate models:

```bash
python scripts/modeling.py
```

This script:
- Trains 4 classification algorithms:
  - LogisticRegression
  - DecisionTreeClassifier
  - OneVsOne (Logistic Regression)
  - OneVsRest (Logistic Regression)
- Evaluates each model on test set
- Selects best model by accuracy
- Saves best model to `models/baseline/`
- Saves results summary to `models/algorithm_results.csv`

**Output**: Classification reports, accuracy, precision, recall, and F1-score for each model

## Models

### Available Algorithms

1. **LogisticRegression**: Linear classification with L2 regularization
2. **DecisionTreeClassifier**: Tree-based classifier with random_state=42
3. **OneVsOne**: Multiclass strategy using LogisticRegression classifiers
4. **OneVsRest**: One-vs-rest multiclass strategy using LogisticRegression

### Model Selection

The best model is selected based on **accuracy** on the test set and automatically saved to `models/baseline/{algorithm_name}.joblib`.

## Usage

### Training Models

```python
from src.model import ModelTrainer
import pandas as pd

# Load preprocessed data
x_train = pd.read_csv("data/preprocessed/x_train.csv")
y_train = pd.read_csv("data/preprocessed/y_train.csv")
x_test = pd.read_csv("data/preprocessed/x_test.csv")
y_test = pd.read_csv("data/preprocessed/y_test.csv")

# Train all models
trainer = ModelTrainer(log_file="training.log")
trainer.train_all(x_train, y_train.values.ravel())

# Get results summary
results = trainer.get_all_results(x_test, y_test.values.ravel())
print(results)

# Select best model and save
best_name, best_model = trainer.select_best(x_test, y_test.values.ravel())
```

### Getting Results as Table

View model performance comparison:

```python
results_df = trainer.get_all_results(x_test, y_test.values.ravel())
# Automatically saves to: models/algorithm_results.csv
# Prints formatted table with accuracy, precision, recall, f1_score
```

### Making Predictions

```python
import joblib

# Load trained model
model = joblib.load("models/baseline/DecisionTree.joblib")

# Make predictions
predictions = model.predict(x_test)
```

## Logging

All operations are logged to files in the `logs/` directory:
- `base_model_training.log.log` - Model training details
- Other module-specific logs

View logs for debugging and tracking execution flow.

## Key Modules

### `src/data_loader.py`
Loads CSV data and splits into train/test sets (80/20 by default).

### `src/preprocess.py`
Handles data preprocessing:
- `fillna_train()` - Fill missing values in training data
- `encode_train()` - Encode categorical features
- `scale_train()` - Normalize numeric features

### `src/feature_engineering.py`
Advanced feature creation and selection:
- `add_features()` - Engineer new features from raw data
- `fix_skewness()` - Identify and transform skewed features
- `lasso_selector()` - Feature selection using LassoCV
- `random_forest_selector()` - Feature importance selection

### `src/model.py`
Multi-algorithm training and evaluation:
- `train_all()` - Train all models simultaneously
- `select_best()` - Find best model by accuracy
- `get_all_results()` - Generate comprehensive results table and save to CSV

## Output Files

After successful run, check:
- `models/baseline/{algorithm_name}.joblib` - Best trained model
- `models/algorithm_results.csv` - Results summary table
- `logs/base_model_training.log.log` - Execution log

## Results Example

Typical output from `get_all_results()`:

```
                    accuracy  precision    recall  f1_score
algorithm
LogisticRegression     0.8400     0.8350    0.8400    0.8375
DecisionTree           0.8533     0.8550    0.8533    0.8540
OnevsOne               0.8467     0.8480    0.8467    0.8473
OnevsRest              0.8400     0.8420    0.8400    0.8409
```

## Dependencies

See `requirements.txt` for complete list:
- pandas
- numpy
- scikit-learn
- joblib
- matplotlib
- jupyter

## Notes

- All metrics use **weighted average** for multiclass problems
- Models are trained with `random_state=42` for reproducibility
- StandardScaler is applied separately per feature to prevent data leakage
- Label encoding is applied to categorical variables before model training

## Future Improvements

- Add hyperparameter tuning (GridSearchCV)
- Implement cross-validation
- Add more sophisticated feature engineering
- Explore ensemble methods (Voting, Stacking)
- Add class imbalance handling

## Author

Created as a modular machine learning project demonstrating best practices in data science workflows.

## License

Open for educational and research purposes.
