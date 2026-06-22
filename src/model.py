import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

sys.path.append("..")
from src.logger import Logger

class ModelTrainer:
    def __init__(self, log_file: str):
        self.log_file = log_file
        self.logger = Logger(log_file)
        self.models = {
            "LogisticRegression": LogisticRegression(),
            "DecisionTree": DecisionTreeClassifier(random_state=42),
            "OnevsOne": OneVsOneClassifier(LogisticRegression(max_iter=1000, random_state=42)),
            "OnevsRest": OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=42))
        }
        self.trained   = {}
        self.best_name = None
        self.best_mdl  = None
        self.best_score = 0
        self.logger.info("ModelTrainer initialized with models: RandomForest, LinearRegression")


    def train_all(self, X_train, y_train):
        self.logger.info("Starting training for all models")
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            self.trained[name] = model
            self.logger.info(f"Trained model: {name}")
        self.logger.info("Completed training for all models")
        return self.trained

    def select_best(self, X_test, y_test, path: str = "models/baseline"):
        self.logger.info("Selecting best model based on accuracy")
        results = self.get_all_results(X_test, y_test)
        for name, row in results.iterrows():
            score = row["accuracy"]
            if score > self.best_score:
                self.best_score = score
                self.best_name = name
                self.best_mdl = self.trained[name]

        self.logger.info(f"Best model selected: {self.best_name} with accuracy {self.best_score:.4f}")

        if self.best_mdl is None:
            raise ValueError("No trained models available to select as best.")

        save_path = Path(path) / f"{self.best_name}.joblib"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.best_mdl, save_path)
        self.logger.info(f"Saved best model to {save_path}")

        return self.best_name, self.best_mdl

    def get_all_results(self, X_test, y_test):
        self.logger.info("Computing results for all algorithms")
        if not self.trained:
            raise ValueError("No trained models found. Train models first.")

        rows = []
        for name, model in self.trained.items():
            predictions = model.predict(X_test)
            accuracy = accuracy_score(y_test, predictions)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, predictions, average="weighted", zero_division=0)
            report = classification_report(y_test, predictions)
            self.logger.info(f"Model {name} accuracy={accuracy:.4f}, precision={precision:.4f}, recall={recall:.4f}, f1={f1:.4f}")
            self.logger.debug(f"Classification report for {name}:\n{report}")

            rows.append({
                "algorithm": name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "report": report,
            })

        results = pd.DataFrame(rows).set_index("algorithm")
        print(results[["accuracy", "precision", "recall", "f1_score"]].to_string())
        return results

