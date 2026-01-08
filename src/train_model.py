import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from joblib import dump
import numpy as np

# 🚀 Load Data
df = pd.read_csv("data/data.csv")
print("✅ Data loaded")
print(f"🔢 Rows: {len(df)}")
print(df.head())

# 🔧 Convert Area to numeric (Marla/Kanal -> sqft)
def convert_area(area_str):
    area_str = str(area_str).lower().replace(',', '').strip()
    if 'marla' in area_str:
        num = float(area_str.replace('marla','').strip())
        return num * 272.25
    elif 'kanal' in area_str:
        num = float(area_str.replace('kanal','').strip())
        return num * 5445
    else:
        try:
            return float(area_str)
        except:
            return 0

df['Area'] = df['Area'].apply(convert_area)

# 🔧 Convert Price to numeric
def convert_price(price_str):
    price_str = str(price_str).replace('PKR','').replace(',','').strip().lower()
    if 'crore' in price_str:
        return float(price_str.replace('crore','').strip()) * 10_000_000
    elif 'lakh' in price_str:
        return float(price_str.replace('lakh','').strip()) * 100_000
    else:
        try:
            return float(price_str)
        except:
            return 0

df['Price'] = df['Price'].apply(convert_price)

# 🔧 Convert all numeric columns (like Baths, Beds, Kitchens...) to numeric
numeric_cols = ['Beds','Baths','Kitchens','Dining Room','Laundry Room','Store Rooms',
                'Drawing Room','Gym','Powder Room','Steam Room','No additional rooms',
                'Prayer Rooms','Lounge or Sitting Room']

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')  # convert invalids to NaN
    df[col] = df[col].fillna(0)  # replace NaN with 0

# 🏷 Features & Target
X = df.drop('Price', axis=1)
y = df['Price']

# 🏗 Column types
categorical_features = ['Location']
numerical_features = [col for col in X.columns if col not in categorical_features]

# 🔧 Preprocessing
preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])

# 🧠 Model Pipeline
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# 🔁 Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🎯 Train Model
print("🧠 Training model...")
model.fit(X_train, y_train)
print("✅ Model trained")

# 💾 Save Model
dump(model, "house_price_model.joblib")
print("🎉 Model saved successfully as joblib!")
