import pandas as pd


def load_data(file_path):
    """
    Load dataset from CSV file
    """
    try:
        df = pd.read_csv(file_path)
        print("Data loaded successfully.")
        return df
    except Exception as e:
        print("Error loading data:", e)


def show_basic_info(df):
    """
    Display basic information about the dataset
    """
    print("\nDataset Shape:", df.shape)
    print("\nColumns:", df.columns)
    print("\nFirst 5 Rows:")
    print(df.head())


def save_predictions(df, file_path):
    """
    Save predictions to CSV file
    """
    try:
        df.to_csv(file_path, index=False)
        print("Predictions saved successfully.")
    except Exception as e:
        print("Error saving file:", e)