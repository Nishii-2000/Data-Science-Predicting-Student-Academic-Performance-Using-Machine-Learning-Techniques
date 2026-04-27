
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load the dataset
df = pd.read_csv('student-mat.csv', sep=';')

# Convert categorical variables to numeric (One-Hot Encoding)
df_encoded = pd.get_dummies(df, drop_first=True)

# Define X (features) and y (target - G3 final grade)
X = df_encoded.drop('G3', axis=1)
y = df_encoded['G3']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Visualize correlation between top factors and Final Grade (G3)
plt.figure(figsize=(12, 8))
# Focus on numeric columns only for the heatmap
numeric_df = df.select_dtypes(include=['int64', 'float64'])
sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm')
plt.title('Correlation Matrix of Student Features')
plt.show()
import seaborn as sns
import matplotlib.pyplot as plt

# Filter for numeric columns only to calculate correlation
numeric_df = df.select_dtypes(include=['int64', 'float64'])

plt.figure(figsize=(12, 10))
sns.heatmap(numeric_df.corr(), annot=False, cmap='coolwarm')
plt.title('Correlation Heatmap of Student Features')
plt.show()
plt.figure(figsize=(8, 5))
sns.histplot(df['G3'], kde=True, color='purple')
plt.title('Distribution of Final Grades (G3)')
plt.xlabel('Final Grade (0-20)')
plt.ylabel('Count of Students')
plt.show()
plt.figure(figsize=(8, 5))
plt.figure(figsize=(8, 6))
sns.boxplot(x='schoolsup', y='G3', data=df, palette='Set2')
plt.title('Impact of Educational Support on Final Grades')
plt.xlabel('Educational Support (yes/no)')
plt.ylabel('Final Grade')
plt.show()
# Assuming you have y_test (actual) and y_pred (predicted)
plt.figure(figsize=(8, 6))
sns.regplot(x=y_test, y=y_pred, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title('Actual vs. Predicted Final Grades')
plt.xlabel('Actual G3')
plt.ylabel('Predicted G3')
plt.show()
plt.figure(figsize=(8, 6))
# Create the plot
sns.boxplot(y=df['G3'], color='skyblue')

# Add labels for report professionalism
plt.title('Distribution of Final Grades (G3)')
plt.ylabel('Final Grade (0-20)')
plt.show()
# Calculate the average of the G3 column
average_grade = df['G3'].mean()
print(f"The average final grade is: {average_grade:.2f}")
 

# 1. Load and Prepare Data
df = pd.read_csv('student-mat.csv', sep=';')
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop('G3', axis=1)
y = df_encoded['G3']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Train Models
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)

 
print("--- Model Performance Metrics ---")
print(f"Linear Regression R2: {r2_score(y_test, lr_pred):.4f}")
print(f"Linear Regression MSE: {mean_squared_error(y_test, lr_pred):.4f}")
print(f"Random Forest R2: {r2_score(y_test, rf_pred):.4f}")
print(f"Random Forest MSE: {mean_squared_error(y_test, rf_pred):.4f}")

 
plt.figure(figsize=(10, 6))
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
importances.nlargest(10).plot(kind='barh')
plt.title('Top 10 Factors Influencing Final Grade')
plt.tight_layout()
plt.show()  