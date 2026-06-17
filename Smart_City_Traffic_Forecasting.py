# Smart City Traffic Forecasting using Linear Regression

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Sample traffic dataset
data = {
    'Hour': [1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20],
    'Traffic_Volume': [50,45,40,38,42,60,120,200,250,300,280,260,240,220,250,300,350,400,320,200]
}

df = pd.DataFrame(data)

# Features and Target
X = df[['Hour']]
y = df['Traffic_Volume']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Model evaluation
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

# Predict traffic for a future hour
future_hour = np.array([[21]])
prediction = model.predict(future_hour)

print(f"Predicted Traffic Volume at Hour 21: {prediction[0]:.2f}")
