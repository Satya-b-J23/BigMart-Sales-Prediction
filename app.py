import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Load the saved model
# This loads the full pipeline (including the Imputer and OneHotEncoder)
try:
    model = joblib.load('bigmart_model.pkl')
except FileNotFoundError:
    st.error("Model file 'bigmart_model.pkl' not found. Please run your training script first to generate it.")
    st.stop()

# 2. App Title and Description
st.set_page_config(page_title="BigMart Sales Predictor", page_icon="🛒")
st.title("🛒 BigMart Sales Prediction App")
st.markdown("Enter product and store details below to forecast **Item Outlet Sales**.")

# 3. Create Input Form
with st.form("prediction_form"):
    st.header("Product Details")
    col1, col2 = st.columns(2)
    
    with col1:
        item_weight = st.number_input("Item Weight (kg)", min_value=0.0, value=10.0)
        item_fat = st.selectbox("Fat Content", ['Low Fat', 'Regular', 'LF', 'reg', 'low fat'])
        item_visibility = st.slider("Item Visibility (0-1)", 0.0, 1.0, 0.05)
        item_type = st.selectbox("Item Type", 
                               ['Dairy', 'Soft Drinks', 'Meat', 'Fruits and Vegetables', 
                                'Household', 'Baking Goods', 'Snack Foods', 'Frozen Foods', 
                                'Breakfast', 'Health and Hygiene', 'Hard Drinks', 'Canned', 
                                'Breads', 'Starchy Foods', 'Others', 'Seafood'])

    with col2:
        item_mrp = st.number_input("Item MRP (Price)", min_value=0.0, value=150.0)
        outlet_year = st.number_input("Outlet Establishment Year", min_value=1980, max_value=2024, value=1999)
        outlet_size = st.selectbox("Outlet Size", ['Small', 'Medium', 'High', 'Missing']) # 'Missing' handles NaNs
        outlet_loc = st.selectbox("Outlet Location Type", ['Tier 1', 'Tier 2', 'Tier 3'])
        outlet_type = st.selectbox("Outlet Type", 
                                 ['Supermarket Type1', 'Supermarket Type2', 
                                  'Supermarket Type3', 'Grocery Store'])

    # Submit Button
    submit_btn = st.form_submit_button("Predict Sales")

# 4. Logic when button is clicked
if submit_btn:
    # Create a DataFrame from inputs exactly like the training data
    input_data = pd.DataFrame({
        'Item_Weight': [item_weight],
        'Item_Fat_Content': [item_fat],
        'Item_Visibility': [item_visibility],
        'Item_Type': [item_type],
        'Item_MRP': [item_mrp],
        'Outlet_Establishment_Year': [outlet_year],
        'Outlet_Size': [outlet_size if outlet_size != 'Missing' else np.nan], # Handle 'Missing' UI choice
        'Outlet_Location_Type': [outlet_loc],
        'Outlet_Type': [outlet_type]
    })

    # Apply the SAME Feature Engineering as your training script
    input_data['Outlet_Age'] = 2024 - input_data['Outlet_Establishment_Year']
    input_data['Log_Item_Visibility'] = np.log1p(input_data['Item_Visibility'])

    # Make Prediction
    try:
        prediction = model.predict(input_data)[0]
        st.success(f"💰 Predicted Sales: ₹{prediction:,.2f}")
        
        # Optional: Show a little metric card
        st.metric(label="Estimated Revenue", value=f"₹{prediction:,.2f}")
        
    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")