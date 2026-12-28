from src.utils import load_data
from src.data_preprocessing import preprocess_data
from src.model_training import train_model

file_path = "data/sales_data_project.csv"

df = load_data(file_path)

df = preprocess_data(df)

model = train_model(df)