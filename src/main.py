from pathlib import Path

from models.train_model import (
    load_data,
    split_data,
    train_models,
    evaluate_all_models,
    print_results,
    find_best_model,
)
from models.predict_model import make_predictions
from preprocessing_data.pre_process import separate_features_target

def main():
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "processed" / "cleaned_loan_data.csv"

    # Load cleaned data
    df = load_data(data_path)
    print("Loaded cleaned dataset successfully.")
    print("Dataset shape:", df.shape)

    # Split into features and target
    X, y = separate_features_target(df)

    # Train/test split
    X_train, X_test, y_train, y_test = split_data(X, y)
    print("\nTrain/Test Split Complete")
    print("X_train shape:", X_train.shape)
    print("X_test shape :", X_test.shape)

    # Train models
    models, scaler = train_models(X_train, y_train)
    print("\nModels trained successfully.")

    # Evaluate models
    results = evaluate_all_models(models, scaler, X_test, y_test)
    print_results(results)

    # Find best model
    best_model_name = find_best_model(results)
    best_model = models[best_model_name]

    print(f"\nBest Model: {best_model_name}")

    # Make sample predictions using the best model
    if best_model_name == "Logistic Regression":
        X_test_for_prediction = scaler.transform(X_test)
    else:
        X_test_for_prediction = X_test

    sample_predictions = make_predictions(best_model, X_test_for_prediction)

    print("\nFirst 10 predictions from the best model:")
    print(sample_predictions[:10])


if __name__ == "__main__":
    main()