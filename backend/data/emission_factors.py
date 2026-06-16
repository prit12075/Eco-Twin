"""
Emission factors for carbon footprint calculation.
All transport factors are in kg CO2e per km.
Food factors are in tons CO2e per year.
Energy factors are in kg CO2e per kWh.
Flight factors are in tons CO2e per flight.
Shopping factors are in tons CO2e per item/purchase.
"""

EMISSION_FACTORS = {
    "transport": {
        "petrol_car_per_km": 0.192,
        "diesel_car_per_km": 0.171,
        "electric_car_per_km": 0.053,
        "bus_per_km": 0.089,
        "train_per_km": 0.041,
        "motorcycle_per_km": 0.114,
    },
    "food": {
        "vegan": 1.5,
        "vegetarian": 1.7,
        "omnivore": 2.5,
        "heavy_meat": 3.3,
    },
    "energy": {
        "renewable_per_kwh": 0.020,
        "mixed_per_kwh": 0.233,
        "fossil_per_kwh": 0.450,
    },
    "flights": {
        "short_haul_per_flight": 0.255,
        "long_haul_per_flight": 1.620,
    },
    "shopping": {
        "clothing_item": 0.025,
        "electronics_item": 0.300,
        "general_purchase": 0.010,
    },
}

BENCHMARKS = {
    "global_avg": 4.7,
    "us_avg": 14.5,
    "eu_avg": 7.2,
    "uk_avg": 5.5,
    "target_2030": 2.5,
}
