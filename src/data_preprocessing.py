import pandas as pd

def preprocess_data(df):

    df['order_date'] = pd.to_datetime(df['order_date'])

    df['month'] = df['order_date'].dt.month
    df['year'] = df['order_date'].dt.year
    df['day'] = df['order_date'].dt.day
    df['weekday'] = df['order_date'].dt.weekday

    # product encoding
    df = pd.get_dummies(df, columns=['product_id'], drop_first=True)

    return df