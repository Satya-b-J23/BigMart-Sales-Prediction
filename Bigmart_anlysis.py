import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Sklearn imports
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# 1. Load Data
file_path = 'bigmart.csv'
try:
    bigmart_data = pd.read_csv(file_path)
except FileNotFoundError:
    print("Error: 'bigmart.csv' not found. Please ensure the file is in the folder.")
    exit()

# 2. Select Columns
columns_to_use = [
    'Item_Weight', 'Item_Fat_Content', 'Item_Visibility', 'Item_Type', 'Item_MRP',
    'Outlet_Establishment_Year', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type', 'Item_Outlet_Sales'
]
data = bigmart_data[columns_to_use].copy()

# Feature Engineering
data['Outlet_Age'] = 2024 - data['Outlet_Establishment_Year']
data['Log_Item_Visibility'] = np.log1p(data['Item_Visibility'])

numerical_cols = ['Item_Weight', 'Item_MRP', 'Outlet_Age', 'Log_Item_Visibility']
categorical_cols = ['Item_Fat_Content', 'Item_Type', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']

# 3. Robust Pipeline Setup (FIXED)
# We now treat Numerical and Categorical columns with separate pipelines to handle NaNs safely.

# Numerical Pipeline: Fill missing numbers with Median -> Scale
num_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical Pipeline: Fill missing text with 'Missing' -> OneHotEncode
# This prevents the "NaN" error you saw in the loop
cat_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, numerical_cols),
        ('cat', cat_pipeline, categorical_cols)
    ])

# 4. Split Data
X = data.drop('Item_Outlet_Sales', axis=1)
y = data['Item_Outlet_Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Build Final Model Pipeline
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

print("Training the model...")
model.fit(X_train, y_train)
print("Model training complete.")

# 6. Evaluate
y_pred = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
accuracy = 100 - (np.mean(np.abs((y_test - y_pred) / y_test)) * 100)

print(f'\n--- Model Performance ---')
print(f'Root Mean Squared Error (RMSE): {rmse:.2f}')
print(f'R^2 Score: {r2:.2f}')
print(f'Accuracy (100 - MAPE): {accuracy:.2f}%')

# 7. Visualization (FIXED seaborn warning)
# Extract feature names
# Note: Accessing nested pipeline steps to get feature names
cat_feature_names = model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder'].get_feature_names_out(categorical_cols)
feature_names = numerical_cols + list(cat_feature_names)
importances = model.named_steps['regressor'].feature_importances_

feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feat_df = feat_df.sort_values(by='Importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
# FIX: Added hue='Feature' and legend=False to satisfy new Seaborn requirements
sns.barplot(x='Importance', y='Feature', data=feat_df, hue='Feature', palette='viridis', legend=False)
plt.title('Top 10 Key Revenue Drivers')
plt.tight_layout()
plt.show()

# 8. Future Sales Prediction Loop (FIXED)
print("\nGenerating future sales predictions...")

unique_items = bigmart_data['Item_Identifier'].unique()[:50] # Limit to 50 items for speed
unique_outlets = bigmart_data['Outlet_Identifier'].unique()

predictions = []

for item_id in unique_items:
    # Get basic item details (safely handling potential missing values in raw data)
    item_subset = bigmart_data[bigmart_data['Item_Identifier'] == item_id]
    if item_subset.empty: continue
    
    item_row = item_subset.iloc[0]
    
    for outlet_id in unique_outlets:
        outlet_subset = bigmart_data[bigmart_data['Outlet_Identifier'] == outlet_id]
        if outlet_subset.empty: continue
        
        outlet_row = outlet_subset.iloc[0]
        
        # Construct row. Note: We pass raw values (even NaNs). 
        # The 'cat_pipeline' we built above will now handle NaNs automatically!
        sample_data = pd.DataFrame({
            'Item_Weight': [item_row['Item_Weight']],
            'Item_Fat_Content': [item_row['Item_Fat_Content']],
            'Item_Visibility': [item_row['Item_Visibility']], # Use specific item visibility
            'Item_Type': [item_row['Item_Type']],
            'Item_MRP': [item_row['Item_MRP']],
            'Outlet_Establishment_Year': [outlet_row['Outlet_Establishment_Year']],
            'Outlet_Size': [outlet_row['Outlet_Size']],
            'Outlet_Location_Type': [outlet_row['Outlet_Location_Type']],
            'Outlet_Type': [outlet_row['Outlet_Type']]
        })
        
        # Apply Feature Engineering
        sample_data['Outlet_Age'] = 2024 - sample_data['Outlet_Establishment_Year']
        sample_data['Log_Item_Visibility'] = np.log1p(sample_data['Item_Visibility'])
        
        try:
            predicted_sales = model.predict(sample_data)[0]
            
            predictions.append({
                'Item_Identifier': item_id,
                'Outlet_Identifier': outlet_id,
                'Predicted_Sales': predicted_sales
            })
        except Exception as e:
            # If a specific weird row fails, skip it and print error
            print(f"Skipped {item_id}-{outlet_id}: {e}")
            continue

# Save results
if predictions:
    future_sales = pd.DataFrame(predictions)
    future_sales.to_csv('bigmart_future_sales_updated.csv', index=False)
    print(f"Success! Predictions generated for {len(future_sales)} combinations.")
    print("Saved to 'bigmart_future_sales_updated.csv'")
else:
    print("No predictions were generated.")
import joblib

# Save the entire pipeline (preprocessor + model) to a file
joblib.dump(model, 'bigmart_model.pkl')
print("Model saved as 'bigmart_model.pkl'!")