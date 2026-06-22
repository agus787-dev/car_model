import pandas as pd
import sys
import joblib
import os

sys.path.append("..")
from src.model import ModelTrainer


x_train = pd.read_csv("../data/preprocessed/x_train.csv")
y_train = pd.read_csv("../data/preprocessed/y_train.csv")
x_test = pd.read_csv("../data/preprocessed/x_test.csv")
y_test = pd.read_csv("../data/preprocessed/y_test.csv")


trainer = ModelTrainer(log_file="base_model_training.log")
trainer.train_all(x_train, y_train)
best_name, best_model = trainer.select_best(x_test, y_test, path="../models/baseline")
