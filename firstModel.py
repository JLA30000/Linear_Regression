# 1. Import necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 2. Create a sample dataset
data = {
    'Size (sqft)': [1500, 1600, 1700, 1800, 2000, 2200, 2500],
    'Price ($)': [300000, 320000, 340000, 360000, 400000, 440000, 500000]
}
df = pd.DataFrame(data)

# 3. Prepare features (X) and labels (y)
X = df[['Size (sqft)']]  # Feature must be 2D
y = df['Price ($)']      # Label is 1D

# 4. Split the dataset into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 5. Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Make predictions on the test set
predictions = model.predict(X_test)

# 7. Output model parameters
print("Model Coefficients:")
print(f"  Slope (m): {model.coef_[0]}")
print(f"  Intercept (b): {model.intercept_}")
print()

# 8. Predict the price of a 2100 sqft house
house_size = 2100
predicted_price = model.predict([[house_size]])[0]
print(
    f"Predicted price for a {house_size} sqft house: ${predicted_price:,.2f}")

# 9. Visualize the data and the regression line
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red',
         linewidth=2, label='Regression Line')
plt.xlabel('Size (sqft)')
plt.ylabel('Price ($)')
plt.title('House Price Prediction using Linear Regression')
plt.legend()
plt.grid(True)
