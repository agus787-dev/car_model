
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

sys.path.append("..")
from src.logger import Logger


class FeatureEngineer:
    def __init__(self):
        self.skewed_cols  = []
        self.logger = Logger("feature_engineering")
        self.logger.info("FeatureEngineer initialized")

    def add_features(self, df):
        self.logger.info("Starting feature engineering")
        df = df.copy()
        self.logger.info(f"Input dataframe shape: {df.shape}")

        current_year = int(df["year"].max()) if not df["year"].isna().all() else 2026
        self.logger.info(f"Using current_year={current_year} for age calculation")

        df["age"] = current_year - df["year"]
        df["age"] = df["age"].fillna(0).astype(int)
        df["age"] = df["age"].replace(0, 1)
        age_zero_count = (df["age"] == 1).sum()
        self.logger.info(f"Computed age and replaced invalid/missing ages. age=1 count: {age_zero_count}")

        df["price_per_year"] = df["price"] / df["age"]
        self.logger.info("Computed price per year as price / age")

        df["is_automatic"] = df["description"].str.contains(r"avtomat|automatic", case=False, na=False).astype(int)
        df["is_manual"] = df["description"].str.contains(r"mexanik|manual", case=False, na=False).astype(int)
        df["is_petrol"] = df["description"].str.contains(r"benzin|gasoline|petrol", case=False, na=False).astype(int)
        df["is_diesel"] = df["description"].str.contains(r"dizel|diesel", case=False, na=False).astype(int)
        df["is_toshkent"] = df["place"].str.contains(r"toshkent", case=False, na=False).astype(int)
        self.logger.info("Computed indicator flags from description and place text")

        added_features = [
            "age",
            "price_per_year",
            "is_automatic",
            "is_manual",
            "is_petrol",
            "is_diesel",
            "is_toshkent"
        ]
        self.logger.info(f"Added engineered features: {added_features}")
        self.logger.info(f"Output dataframe shape: {df.shape}")
        self.logger.info("Completed feature engineering")
        return df

    def fix_skewness(self, df, threshold=0.75):
        self.logger.info(f"Checking skewness with threshold {threshold}")
        df = df.copy()
        numeric_df = df.select_dtypes(include="number")
        self.logger.info(f"Numeric feature count for skewness check: {numeric_df.shape[1]}")
        skewness = numeric_df.skew()
        skewed_features = skewness[(skewness >= threshold)].sort_values(ascending=False)
        self.logger.info(f"Found {len(skewed_features)} skewed numeric features above threshold: {skewed_features.index.tolist()}")
        return skewed_features.index.tolist()

    def check_skewness(self, df):
        self.logger.info("Checking skewness for numeric features")
        num_cols = df.select_dtypes(include="number").columns.tolist()
        self.logger.info(f"Numeric columns found for skewness check: {num_cols}")
        skew_df = df[num_cols].skew().abs().sort_values(ascending=False)
        self.logger.info(f"Skewness summary (top 5):\n{skew_df.head(5).to_string()}")
        return skew_df
    
    def lasso_selector(self, x_train, x_test, y_train):
        self.logger.info("Starting Lasso feature selection")
        X_train_lasso = x_train.copy()
        X_test_lasso = x_test.copy()
        self.logger.info(f"Lasso selector input shapes: X_train={X_train_lasso.shape}, X_test={X_test_lasso.shape}")

        lasso = LassoCV(cv=5, random_state=42)
        lasso.fit(X_train_lasso, y_train)
        nonzero_count = (lasso.coef_ != 0).sum()
        self.logger.info(f"Lasso trained with alpha={lasso.alpha_:.6f} and selected {nonzero_count} non-zero coefficients")

        selected_features_lasso = X_train_lasso.columns[lasso.coef_ != 0].tolist()
        self.logger.info(f"Selected features for linear models: {selected_features_lasso}")
        print("Selected features for Linear Models:", selected_features_lasso)

        X_train_lasso_selected = X_train_lasso[selected_features_lasso]
        X_test_lasso_selected = X_test_lasso[selected_features_lasso]
        self.logger.info(f"Reduced train/test to selected Lasso features: {len(selected_features_lasso)} features")
        return X_train_lasso_selected, X_test_lasso_selected
    def random_forest_selector(self, x_train, x_test, y_train):
        self.logger.info("Starting RandomForest feature importance selection")
        X_train_tree = x_train.copy()
        X_test_tree = x_test.copy()
        self.logger.info(f"RandomForest selector input shapes: X_train={X_train_tree.shape}, X_test={X_test_tree.shape}")

        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train_tree, y_train)
        self.logger.info("RandomForest classifier trained")

        importances = pd.Series(rf.feature_importances_, index=X_train_tree.columns)
        importances_sorted = importances.sort_values(ascending=False)
        self.logger.info(f"Computed feature importances for {len(importances_sorted)} features")
        self.logger.info(f"Top 10 feature importances:\n{importances_sorted.head(10).to_string()}")

        top_features_tree = importances_sorted.head(10).index.tolist()
        self.logger.info(f"Top features for tree models: {top_features_tree}")
        print("Top features for Tree Models:", top_features_tree)

        X_train_tree_selected = X_train_tree[top_features_tree]
        X_test_tree_selected = X_test_tree[top_features_tree]
        self.logger.info(f"Reduced train/test to selected RandomForest features: {len(top_features_tree)} features")
        return X_train_tree_selected, X_test_tree_selected
        