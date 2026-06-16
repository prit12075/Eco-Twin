from pydantic import BaseModel
from typing import Optional, Dict, List


class TransportData(BaseModel):
    car_type: str = "petrol"  # petrol/diesel/electric/none
    weekly_km: float = 0
    public_transport_km: float = 0


class FoodData(BaseModel):
    diet_type: str = "omnivore"  # vegan/vegetarian/omnivore/heavy_meat
    food_waste_level: str = "medium"  # low/medium/high


class EnergyData(BaseModel):
    home_size: str = "medium"  # small/medium/large
    energy_source: str = "mixed"  # renewable/mixed/fossil
    monthly_kwh: float = 300


class ShoppingData(BaseModel):
    purchases_per_month: int = 5
    clothing_items_per_year: int = 20
    electronics_per_year: int = 2


class TravelData(BaseModel):
    short_haul_flights: int = 2
    long_haul_flights: int = 1


class UserProfile(BaseModel):
    transport: TransportData = TransportData()
    food: FoodData = FoodData()
    energy: EnergyData = EnergyData()
    shopping: ShoppingData = ShoppingData()
    travel: TravelData = TravelData()


class CarbonScore(BaseModel):
    total_tons: float
    breakdown: Dict[str, float]
    grade: str
    benchmarks: Dict[str, float]
    percentile: int


class SimulationResult(BaseModel):
    original_tons: float
    new_tons: float
    savings_tons: float
    money_saved: float
    trees_equivalent: int
    percentage_reduction: float
    breakdown: Dict[str, float]


class ChatMessage(BaseModel):
    message: str
    user_context: Dict = {}


class RoadmapMilestone(BaseModel):
    id: str
    title: str
    description: str
    difficulty: str
    cost_range: str
    co2_reduction: float
    timeline_days: int
    category: str
    completed: bool = False
