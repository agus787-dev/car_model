import sys
sys.path.append("..")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.feature_engineering import FeatureEngineer
from src.preprocess          import Preprocessor
from src.data_loader         import DataLoader
from sklearn.metrics import accuracy_score, classification_report


loader=DataLoader("../data/merged/all_brands.csv", "feature_engineering")

df = loader.load()

x_train, x_test, y_train, y_test = loader.split(target_column="brand")

prep = Preprocessor()

x_train_filled, fill_values = prep.fillna_train(df=x_train)
x_test_filled = prep.fillna_test(df=x_test, fill_values=fill_values)

fe = FeatureEngineer()

x_train_fe = fe.add_features(x_train_filled)
x_test_fe = fe.add_features(x_test_filled)

x_train_encoded, encoders, one_hot_cols = prep.encode_train(df=x_train_fe)
x_test_encoded = prep.encode_test(
  df=x_test_fe, 
  encoders=encoders, 
  onehot_cols=one_hot_cols, 
  train_columns=x_train_fe.columns
)


skewed_features = fe.fix_skewness(df=x_train_encoded)


continuous_cols = [
    "price",
    "price_per_year",
    "age"
]

X_train_transformed = x_train_encoded.copy()
X_test_transformed = x_test_encoded.copy()

for col in continuous_cols:
    if (X_train_transformed[col] >= 0).all():
        
        X_train_transformed[col] = np.log1p(X_train_transformed[col])
        X_test_transformed[col] = np.log1p(X_test_transformed[col])


x_train_scaled, scalers = prep.scale_train(df=X_train_transformed)
x_test_scaled = prep.scale_test(df=X_test_transformed, scalers=scalers)

x_train_selected, x_test_selected = fe.random_forest_selector(x_train_scaled, x_test_scaled, y_train)

from src.model import ModelTrainer
model_trainer = ModelTrainer("feature_engineering")

model_trainer.train_all(x_train_selected, y_train)

best_name, best_model = model_trainer.select_best(x_test_selected, y_test, path="../models/engineered")

model_trainer.get_all_results(x_test_selected, y_test)