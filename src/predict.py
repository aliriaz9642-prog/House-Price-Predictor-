import pandas as pd
from joblib import load

# 🔁 Load Model
model = load("house_price_model.joblib")
print("✅ Model loaded successfully!\n")

# 🏠 Take Input
print("🏠 Enter house details for price prediction:")

Location = input("Location: ")
Area_sqft = float(input("Area (in sqft): "))
Beds = int(input("Beds: "))
Baths = int(input("Baths: "))
Kitchens = int(input("Kitchens: "))
Dining_Room = int(input("Dining Room: "))
Laundry_Room = int(input("Laundry Room: "))
Store_Rooms = int(input("Store Rooms: "))
Drawing_Room = int(input("Drawing Room: "))
Gym = int(input("Gym: "))
Powder_Room = int(input("Powder Room: "))
Steam_Room = int(input("Steam Room: "))
No_additional_rooms = int(input("No additional rooms: "))
Prayer_Rooms = int(input("Prayer Rooms: "))
Lounge_or_Sitting_Room = int(input("Lounge or Sitting Room: "))

# 🔧 Prepare DataFrame
input_data = pd.DataFrame([{
    'Location': Location,
    'Area': Area_sqft,
    'Beds': Beds,
    'Baths': Baths,
    'Kitchens': Kitchens,
    'Dining Room': Dining_Room,
    'Laundry Room': Laundry_Room,
    'Store Rooms': Store_Rooms,
    'Drawing Room': Drawing_Room,
    'Gym': Gym,
    'Powder Room': Powder_Room,
    'Steam Room': Steam_Room,
    'No additional rooms': No_additional_rooms,
    'Prayer Rooms': Prayer_Rooms,
    'Lounge or Sitting Room': Lounge_or_Sitting_Room
}])

# 🔮 Predict
predicted_price = model.predict(input_data)[0]
print(f"\n💰 Predicted Price: PKR {predicted_price:,.0f}")
