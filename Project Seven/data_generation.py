import numpy as np
import pandas as pd

np.random.seed(42)

n = 5000

locations = {
    "Abdoun": 1800,
    "Dabouq": 1600,
    "Khalda": 1100,
    "Jubaiha": 900,
    "Tabarbour": 600
}

property_types = ["apartment", "villa"]

data = []

for _ in range(n):
    location = np.random.choice(list(locations.keys()))
    base_price = locations[location]

    area = np.random.randint(60, 400)
    bedrooms = np.random.randint(1, 6)
    bathrooms = np.random.randint(1, 5)
    year_built = np.random.randint(1990, 2024)
    distance = np.random.uniform(1, 20)
    has_parking = np.random.choice([0, 1])
    has_elevator = np.random.choice([0, 1])
    property_type = np.random.choice(property_types)

    modernity_factor = (year_built - 1990) * 500
    bedroom_factor = bedrooms * 3000
    distance_penalty = distance * 2000

    noise = np.random.normal(0, 20000)

    price = (
        base_price * area
        + modernity_factor
        + bedroom_factor
        - distance_penalty
        + has_parking * 5000
        + has_elevator * 4000
        + noise
    )

    data.append([
        area, bedrooms, bathrooms, location,
        property_type, year_built,
        distance, has_parking, has_elevator, price
    ])

df = pd.DataFrame(data, columns=[
    "area", "bedrooms", "bathrooms", "location",
    "property_type", "year_built",
    "distance_to_center", "has_parking",
    "has_elevator", "price"
])

df.to_csv("raw_data.csv", index=False)

print("Dataset generated successfully.")