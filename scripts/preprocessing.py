
import pandas as pd
import sys
import os

sys.path.append("..")
from src.preprocess import Preprocessor
from src.data_loader import DataLoader


loader=DataLoader("../data/merged/all_brands.csv", "preprocessor")

df = loader.load()

x_train, x_test, y_train, y_test = loader.split(target_column="brand")

prep = Preprocessor()

x_train_filled, fill_values = prep.fillna_train(df=x_train)
x_test_filled = prep.fillna_test(df=x_test, fill_values=fill_values)

x_train_encoded, encoders, one_hot_cols = prep.encode_train(df=x_train_filled)
x_test_encoded = prep.encode_test(
  df=x_test_filled, 
  encoders=encoders, 
  onehot_cols=one_hot_cols, 
  train_columns=x_train_encoded.columns
)

x_train_scaled, scalers = prep.scale_train(df=x_train_encoded)
x_test_scaled = prep.scale_test(df=x_test_encoded, scalers=scalers)

os.makedirs("../data/preprocessed", exist_ok=True)

x_train_scaled.to_csv("../data/preprocessed/x_train.csv", index=False)
x_test_scaled.to_csv("../data/preprocessed/x_test.csv",  index=False)
y_train.to_csv("../data/preprocessed/y_train.csv",  index=False)
y_test.to_csv("../data/preprocessed/y_test.csv",  index=False)

# Save full preprocessed dataset by recombining processed features with target values.
train_full = x_train_scaled.reset_index(drop=True).copy()
test_full = x_test_scaled.reset_index(drop=True).copy()
train_full["brand"] = y_train.reset_index(drop=True)
test_full["brand"] = y_test.reset_index(drop=True)
preprocessed_full = pd.concat([train_full, test_full], ignore_index=True)
preprocessed_full.to_csv("../data/preprocessed/preprocessed_data.csv", index=False)
