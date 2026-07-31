import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Load the model
model = joblib.load('kmeans_model.pkl')
print(f"Model expects {model.n_features_in_} features")

# Load original data
df_original = pd.read_csv("Mall_Customers.csv")
print(f"Original data columns: {list(df_original.columns)}")

# Encode Gender
df_original['Gender'] = (df_original['Gender'] == 'Male').astype(int)
print(f"After encoding Gender: {list(df_original.columns)}")

# Prepare features for training
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)', 'Gender']
X = df_original[features]
print(f"Features shape: {X.shape}")
print(f"Features: {list(X.columns)}")

# Create scaler and fit on original data
scaler = StandardScaler()
scaler.fit(X)

# Test with sample input (Age=30, Income=50, Spending=50, Gender=1 for Male)
test_input = pd.DataFrame({
    'Age': [30],
    'Annual Income (k$)': [50],
    'Spending Score (1-100)': [50],
    'Gender': [1]
})

print(f"\nTest input before scaling: {test_input.values}")

# Scale the input
scaled_input = scaler.transform(test_input)
print(f"Test input after scaling: {scaled_input}")
print(f"Scaled input shape: {scaled_input.shape}")

# Make prediction
try:
    cluster = model.predict(scaled_input)[0]
    print(f"\nSuccess! Predicted cluster: {cluster}")
except Exception as e:
    print(f"\nError during prediction: {e}")
