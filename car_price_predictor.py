import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Sample data banaya gaya hai. Apna CSV ho to use yahan load kar sakte ho.
np.random.seed(42)
n = 500
year = np.random.randint(2010, 2025, n)
km_driven = np.random.randint(5000, 150000, n)
fuel = np.random.choice([0, 1], n)  # 0 Petrol, 1 Diesel
transmission = np.random.choice([0, 1], n)  # 0 Manual, 1 Automatic
owner = np.random.randint(1, 4, n)

price = (
    300000
    + (year - 2010) * 45000
    - km_driven * 2.2
    + fuel * 50000
    + transmission * 80000
    - owner * 30000
    + np.random.randint(-40000, 40000, n)
)
price = np.maximum(price, 80000)

data = pd.DataFrame({
    "year": year,
    "km_driven": km_driven,
    "fuel": fuel,
    "transmission": transmission,
    "owner": owner,
    "price": price,
})

X = data.drop("price", axis=1)
y = data["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print("Model score:", round(model.score(X_test, y_test), 3))

print("\nCar details do:")
car_year = int(input("Year (example 2020): "))
car_km = int(input("KM driven: "))
car_fuel = int(input("Fuel: 0 Petrol, 1 Diesel: "))
car_trans = int(input("Transmission: 0 Manual, 1 Automatic: "))
car_owner = int(input("Owner number (1, 2, 3): "))

sample = pd.DataFrame([{
    "year": car_year,
    "km_driven": car_km,
    "fuel": car_fuel,
    "transmission": car_trans,
    "owner": car_owner,
}])
predicted = model.predict(sample)[0]
print(f"\nPredicted Price: Rs {predicted:,.0f}")
