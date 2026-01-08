import pickle
import pandas as pd

# Load trained model
with open("house_price_model.pkl", "rb") as f:
    model = pickle.load(f)
print("✅ Model loaded successfully!\n")

# Function to convert area input
def convert_area_input(area_str):
    area_str = str(area_str).strip().lower()
    if 'marla' in area_str:
        num = float(area_str.replace('marla','').strip())
        return num * 272.25
    elif 'kanal' in area_str:
        num = float(area_str.replace('kanal','').strip())
        return num * 5445
    else:
        return float(area_str.replace(',','').replace('sqft',''))

# Get user input
print("🏠 Enter house details for price prediction:")

location = input("Location: ").strip()
area = convert_area_input(input("Area (e.g., 5 Marla, 1 Kanal, 1200 sqft): "))
beds = int(input("Beds: "))
baths = int(input("Baths: "))
kitchens = int(input("Kitchens: "))
dining = int(input("Dining Room: "))
laundry = int(input("Laundry Room: "))
store = int(input("Store Rooms: "))
drawing = int(input("Drawing Room: "))
gym = int(input("Gym: "))
powder = int(input("Powder Room: "))
steam = int(input("Steam Room: "))
no_additional = int(input("No additional rooms: "))
prayer = int(input("Prayer Rooms: "))
lounge = int(input("Lounge or Sitting Room: "))

# Create DataFrame for input
input_data = pd.DataFrame([{
    'Location': location,
    'Area': area,
    'Beds': beds,
    'Baths': baths,
    'Kitchens': kitchens,
    'Dining Room': dining,
    'Laundry Room': laundry,
    'Store Rooms': store,
    'Drawing Room': drawing,
    'Gym': gym,
    'Powder Room': powder,
    'Steam Room': steam,
    'No additional rooms': no_additional,
    'Prayer Rooms': prayer,
    'Lounge or Sitting Room': lounge
}])

# Predict price
predicted_price = model.predict(input_data)[0]

# Convert to readable format
if predicted_price >= 10000000:
    readable_price = f"PKR {predicted_price/10000000:.2f} Crore"
elif predicted_price >= 100000:
    readable_price = f"PKR {predicted_price/100000:.2f} Lakh"
else:
    readable_price = f"PKR {predicted_price:.0f}"

print(f"\n💰 Predicted House Price: {readable_price}")























# predict.py
import pandas as pd
import joblib

# 1️⃣ Load trained model
model = joblib.load("house_price_model.pkl")
print("✅ Model loaded successfully!\n")

# 2️⃣ User se input lena
print("🏠 Enter house details for price prediction:")

location = input("Location: ")
area = float(input("Area (in sqft): "))
beds = int(input("Beds: "))
baths = int(input("Baths: "))
kitchens = int(input("Kitchens: "))
dining_room = int(input("Dining Room: "))
laundry_room = int(input("Laundry Room: "))
store_rooms = int(input("Store Rooms: "))
drawing_room = int(input("Drawing Room: "))
gym = int(input("Gym: "))
powder_room = int(input("Powder Room: "))
steam_room = int(input("Steam Room: "))
no_additional_rooms = int(input("No additional rooms: "))
prayer_rooms = int(input("Prayer Rooms: "))
lounge_sitting_room = int(input("Lounge or Sitting Room: "))

# 3️⃣ Create DataFrame for prediction
input_data = pd.DataFrame([{
    "Location": location,
    "Area": area,
    "Beds": beds,
    "Baths": baths,
    "Kitchens": kitchens,
    "Dining Room": dining_room,
    "Laundry Room": laundry_room,
    "Store Rooms": store_rooms,
    "Drawing Room": drawing_room,
    "Gym": gym,
    "Powder Room": powder_room,
    "Steam Room": steam_room,
    "No additional rooms": no_additional_rooms,
    "Prayer Rooms": prayer_rooms,
    "Lounge or Sitting Room": lounge_sitting_room
}])

# 4️⃣ Predict price
predicted_price = model.predict(input_data)[0]

# 5️⃣ Output
print(f"\n💰 Predicted House Price: {predicted_price:.2f}")
