import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.carbon import UserProfile, SimulationResult
from services.carbon_calculator import calculate_footprint

SCENARIO_DESCRIPTIONS = {
    "vegetarian_diet": "Switch to vegetarian diet",
    "buy_ev": "Switch to electric vehicle",
    "install_solar": "Install solar panels",
    "public_transport_3x": "Use public transport 3x/week",
    "reduce_flights_50": "Reduce flights by 50%",
    "led_bulbs": "Switch to LED bulbs",
    "reduce_fast_fashion": "Buy 50% less clothing",
}


def simulate_scenario(profile: UserProfile, changes: dict) -> SimulationResult:
    from copy import deepcopy

    baseline = calculate_footprint(profile)
    modified = deepcopy(profile)

    if changes.get("vegetarian_diet"):
        modified.food.diet_type = "vegetarian"
    if changes.get("buy_ev"):
        modified.transport.car_type = "electric"
    if changes.get("install_solar"):
        modified.energy.energy_source = "renewable"
        modified.energy.monthly_kwh *= 0.2  # 80% reduction
    if changes.get("public_transport_3x"):
        modified.transport.weekly_km *= 0.4
        modified.transport.public_transport_km += modified.transport.weekly_km * 0.6
    if changes.get("reduce_flights_50"):
        modified.travel.short_haul_flights = int(modified.travel.short_haul_flights * 0.5)
        modified.travel.long_haul_flights = int(modified.travel.long_haul_flights * 0.5)
    if changes.get("led_bulbs"):
        modified.energy.monthly_kwh *= 0.92
    if changes.get("reduce_fast_fashion"):
        modified.shopping.clothing_items_per_year = int(
            modified.shopping.clothing_items_per_year * 0.5
        )

    new_score = calculate_footprint(modified)
    savings = baseline.total_tons - new_score.total_tons
    # Carbon price + fuel savings for EV
    money_saved = savings * 50 + (1200 if changes.get("buy_ev", False) else 0)
    # Each tree absorbs ~0.021 tons CO2 per year
    trees = int(savings / 0.021)

    return SimulationResult(
        original_tons=baseline.total_tons,
        new_tons=new_score.total_tons,
        savings_tons=round(savings, 2),
        money_saved=round(money_saved, 2),
        trees_equivalent=max(0, trees),
        percentage_reduction=round(
            (savings / baseline.total_tons * 100) if baseline.total_tons > 0 else 0, 1
        ),
        breakdown=new_score.breakdown,
    )
