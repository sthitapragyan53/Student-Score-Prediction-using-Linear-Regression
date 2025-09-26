import pandas as pd 
import numpy as np   
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib   

# show plots inline in Notebook
# %matplotlib inline

# Cell 3: Create the dataset for number of hours and getting scores
data = {
    "Hours": [1.5, 2.5, 3.0, 3.5, 4.5, 5.0, 5.5, 6.5, 7.0, 8.0, 9.0, 9.5],
    "Scores": [20, 30, 35, 40, 50, 55, 60, 70, 75, 85, 90, 95]
}
df = pd.DataFrame(data)
df  # displays the table


#stats and scatter plot
print(df.describe())    # summary statistics (count, mean, std, min, max ...)
plt.scatter(df['Hours'], df['Scores'])
plt.xlabel('Hours Studied')
plt.ylabel('Scores Obtained')
plt.title('Hours vs Scores')
plt.grid(True)
plt.show()

X = df[['Hours']]   # 2D input (shape: n_samples x n_features)
y = df['Scores']    # 1D target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("X_train shape:", X_train.shape)
print("X_test shape: ", X_test.shape)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

print("Model slope (coefficient):", model.coef_[0])
print("Model intercept:", model.intercept_)

y_pred = model.predict(X_test)

comparison = pd.DataFrame({
    "Hours": X_test['Hours'].values,
    "Actual": y_test.values,
    "Predicted": np.round(y_pred, 2)
}).sort_values(by="Hours")
comparison

# Cell 8: Plot data points and the regression line (smooth)
# Create points across the Hours range for a smooth line
X_grid = np.linspace(df['Hours'].min(), df['Hours'].max(), 100).reshape(-1, 1)

plt.scatter(df['Hours'], df['Scores'], label='Data points')
plt.plot(X_grid, model.predict(X_grid), label='Regression line', linewidth=2)
plt.xlabel('Hours Studied')
plt.ylabel('Scores')
plt.title('Linear Regression Fit')
plt.legend()
plt.grid(True)
plt.show()


# Cell 9: Evaluation metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.3f}")
print(f"Root MSE (RMSE): {rmse:.3f}")
print(f"R² Score: {r2:.3f}")


# Cell 10: Predict for a new student who studies 9.25 hours
new_hours = np.array([[9.25]])
predicted_score = model.predict(new_hours)
print(f"Predicted score for {new_hours[0][0]} hours = {predicted_score[0]:.2f}"
)


# Cell 11: Save the model
joblib.dump(model, 'student_score_lr_model.pkl')

# To load later:
# loaded_model = joblib.load('student_score_lr_model.pkl')
# loaded_model.predict([[9.25]])

# Cell 12: Residual plot to check errors
residuals = y_test.values - y_pred
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals (Actual - Predicted)')
plt.title('Residual Plot')
plt.grid(True)
plt.show()

