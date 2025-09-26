# 🎓 Student Score Prediction using Linear Regression

This project demonstrates how to use **Linear Regression** to predict student scores based on the number of study hours.  
It is implemented in **Python** using **Jupyter Notebook** and popular data science libraries.

---

## 🛠 Technologies Used

- **Pandas** → Handling datasets (load and manipulate data; like Excel in Python).  
- **NumPy** → Numerical calculations (supports mathematical operations, arrays, linear algebra).  
- **Matplotlib** → Visualization of graphs (scatter plots, line plots, regression lines).  
- **train_test_split (from sklearn.model_selection)** → Splits data into training (to learn) and testing (to evaluate).  
- **sklearn.linear_model.LinearRegression** → ML model used to predict student scores.  
- **sklearn.metrics** → Model evaluation (`mean_squared_error`, `r2_score`) to check prediction accuracy.  
- **joblib** → Save and load the trained model for future use.  

---

## 📊 Step-by-Step Workflow

### **Step 1: Create Dataset**
- Defined a dictionary `data` with **Hours (input feature)** and **Scores (target)**.  
- Converted dictionary into a **Pandas DataFrame** (`pd.DataFrame(data)`).  
- A DataFrame is like an Excel sheet (2D labeled data), making analysis and ML easier.  

---

### **Step 2: Explore Data**
- **Statistical Summary**:  
  `df.describe()` gives count, mean, std, min, max, and quartiles (25%, 50%, 75%).  

- **Scatter Plot**:  
  ```python
  plt.scatter(df['Hours'], df['Scores'])

  X-axis → Hours studied

Y-axis → Scores obtained

Shows positive correlation (more hours studied → higher scores).

Step 3: Split Data (Train/Test)

Defined features and target:

X = df[['Hours']]
y = df['Scores']

Used train_test_split(X, y, test_size=0.2, random_state=42).

80% → Training data

20% → Testing data

random_state=42 ensures reproducibility (same split each time).

Step 4: Train the Model

Created a Linear Regression model:
model = LinearRegression()
model.fit(X_train, y_train)


The model learns the best-fit line:


y=m×x+c

m (slope) → how much score increases per hour studied.

c (intercept) → base score if hours = 0.

Step 5: Make Predictions

Predicted test data:
y_pred = model.predict(X_test)

Compared actual vs predicted values in a table.

Step 6: Visualize Regression Line

Plotted scatter of all data points.

Drew regression line:
plt.plot(X_grid, model.predict(X_grid))

Blue dots → Actual scores

Red line → Regression line (model’s prediction)

Step 7: Evaluate Model

Mean Squared Error (MSE): average squared error.

Root MSE (RMSE): easier to interpret (same unit as target).

R² Score: how well the model explains data (closer to 1 = better).

Step 8: Predict New Data

Example: Predict for a student studying 9.25 hours.

Predicted score ≈ 92–93.


🚀 How to Run
1.Clone this repository

2.Install dependencies
-pip install pandas numpy matplotlib scikit-learn joblib
-
3.Open Jupyter Notebook or googlecolab

Run the notebook step by step.

📜 License
 This project is open-source
 

