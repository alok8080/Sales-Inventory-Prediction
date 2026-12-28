from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt


def train_model(df):

    # Features and Target
    X = df.drop(['quantity', 'order_date'], axis=1)
    y = df['quantity']

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Improved Random Forest Model
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    # Train Model
    model.fit(X_train, y_train)

    # Predictions
    preds = model.predict(X_test)

    # Evaluation
    mse = mean_squared_error(y_test, preds)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, preds)

    print("RMSE:", rmse)
    print("R2 Score:", r2)

    # Feature Importance Plot
    importances = model.feature_importances_
    features = X.columns

    plt.figure(figsize=(8,5))
    plt.barh(features, importances)
    plt.title("Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Features")
    plt.show()

    return model