import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Extended sample dataset
data = {
    'Area (sq ft)': [1000, 1200, 1500, 1800, 2000, 2200, 2500, 2800, 3000, 3500],
    'Price ($)': [200000, 240000, 280000, 310000, 330000, 355000, 390000, 410000, 430000, 460000]
}

df = pd.DataFrame(data)

# Features and target
X = df[['Area (sq ft)']]
y = df['Price ($)']

# Train-Test Split with enough test data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

# Model training
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Output coefficients
print(f"Intercept: {model.intercept_}")
print(f"Coefficient: {model.coef_[0]}")

# Evaluation
if len(y_test) > 1:
    print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred)}")
    print(f"R2 Score: {r2_score(y_test, y_pred)}")
else:
    print("Not enough data points in the test set to compute R² Score.")

# Visualization
plt.scatter(X, y, color='blue', label='Actual Prices')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.xlabel('Area (sq ft)')
plt.ylabel('Price ($)')
plt.title('Linear Regression - House Price Prediction')
plt.legend()
plt.grid(True)
plt.show()
