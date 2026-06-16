import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.emission_factors import EMISSION_FACTORS, BENCHMARKS
from models.carbon import UserProfile, CarbonScore


def calculate_footprint(profile: UserProfile) -> CarbonScore:
    # Transport: weekly_km * 52 * emission_factor / 1000 (convert kg to tons)
    car_type_map = {
        "petrol": "petrol_car_per_km",
        "diesel": "diesel_car_per_km",
        "electric": "electric_car_per_km",
        "none": None,
    }
    transport_tons = 0.0
    if profile.transport.car_type != "none":
        factor_key = car_type_map.get(profile.transport.car_type, "petrol_car_per_km")
        transport_tons += (
            profile.transport.weekly_km * 52 * EMISSION_FACTORS["transport"][factor_key] / 1000
        )
    transport_tons += (
        profile.transport.public_transport_km
        * 52
        * EMISSION_FACTORS["transport"]["bus_per_km"]
        / 1000
    )

    # Food
    food_tons = EMISSION_FACTORS["food"][profile.food.diet_type]
    waste_multiplier = {"low": 0.9, "medium": 1.0, "high": 1.15}
    food_tons *= waste_multiplier.get(profile.food.food_waste_level, 1.0)

    # Energy: monthly_kwh * 12 * factor / 1000
    energy_factor_map = {
        "renewable": "renewable_per_kwh",
        "mixed": "mixed_per_kwh",
        "fossil": "fossil_per_kwh",
    }
    factor_key = energy_factor_map.get(profile.energy.energy_source, "mixed_per_kwh")
    energy_tons = (
        profile.energy.monthly_kwh * 12 * EMISSION_FACTORS["energy"][factor_key] / 1000
    )

    # Shopping
    shopping_tons = (
        profile.shopping.clothing_items_per_year * EMISSION_FACTORS["shopping"]["clothing_item"]
        + profile.shopping.electronics_per_year * EMISSION_FACTORS["shopping"]["electronics_item"]
        + profile.shopping.purchases_per_month * 12 * EMISSION_FACTORS["shopping"]["general_purchase"]
    )

    # Travel
    travel_tons = (
        profile.travel.short_haul_flights * EMISSION_FACTORS["flights"]["short_haul_per_flight"]
        + profile.travel.long_haul_flights * EMISSION_FACTORS["flights"]["long_haul_per_flight"]
    )

    total = transport_tons + food_tons + energy_tons + shopping_tons + travel_tons

    # Grade
    if total <= 3:
        grade = "A"
    elif total <= 6:
        grade = "B"
    elif total <= 10:
        grade = "C"
    elif total <= 15:
        grade = "D"
    else:
        grade = "F"

    # Percentile (lower footprint = better percentile)
    percentile = max(5, min(95, int(100 - (total / BENCHMARKS["global_avg"]) * 50)))

    return CarbonScore(
        total_tons=round(total, 2),
        breakdown={
            "transport": round(transport_tons, 2),
            "food": round(food_tons, 2),
            "energy": round(energy_tons, 2),
            "shopping": round(shopping_tons, 2),
            "travel": round(travel_tons, 2),
        },
        grade=grade,
        benchmarks=BENCHMARKS,
        percentile=percentile,
    )
