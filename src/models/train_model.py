from pathlib import Path
import pandas as pd
from pandas.core.common import random_state

from preprocessing_data.pre_process import separate_features_target

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

TARGET_COLUMN = "loan_status"

#load the cleaned dataset
def load_data(file_path: Path) -> pd.DataFrame:
    return pd.read_csv(file_path)


#Split model into 80/20 training/test data
def split_data(X: pd.DataFrame, y: pd.Series):
    return train_test_split( X, y, test_size=0.2, random_state=42, stratify=y )


#Train the chosen models: Logistic Regression, Decision Tree, and Random Forest.
def train_models(X_train: pd.DataFrame, y_train: pd.Series):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    logistic_model = LogisticRegression(max_iter=1000, random_state=42)
    logistic_model.fit(X_train_scaled, y_train)

    decision_tree_model = DecisionTreeClassifier(random_state=42)
    decision_tree_model.fit(X_train, y_train)

    random_forest_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    random_forest_model.fit(X_train, y_train)

    models = {
        "Logistic Regression": logistic_model,
        "Decision Tree": decision_tree_model,
        "Random Forest": random_forest_model
    }
    
    return models, scaler

#evaluate a single model and return metrics
def evaluate_model(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0)
    }


#evaluate all the trained models on the test set
def evaluate_all_models(models: dict, scaler, X_test: pd.DataFrame, y_test: pd.Series):
    results = {}

    X_test_scaled = scaler.transform(X_test)

    for model_name, model in models.items():
        if model_name == "Logistic Regression":
            y_pred = model.predict(X_test_scaled)
        else:
            y_pred = model.predict(X_test)
        
        results[model_name] = evaluate_model(y_test, y_pred)

    return results

#prints metrics
def print_results(results: dict):
    for model_name, metrics in results.items():
        print(f"\nModel: {model_name}")
        print(f"Accuracy : {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall   : {metrics['recall']:.4f}")
        print(f"F1 Score : {metrics['f1_score']:.4f}")


#finds the best model based on the accuracy metric
def find_best_model(results: dict):
    best_model_name = max(results, key=lambda name: results[name]["accuracy"])
    return best_model_name
        
