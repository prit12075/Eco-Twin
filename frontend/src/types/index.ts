export interface TransportData {
  car_type: 'petrol' | 'diesel' | 'electric' | 'none'
  weekly_km: number
  public_transport_km: number
}

export interface FoodData {
  diet_type: 'vegan' | 'vegetarian' | 'omnivore' | 'heavy_meat'
  food_waste_level: 'low' | 'medium' | 'high'
}

export interface EnergyData {
  home_size: 'small' | 'medium' | 'large'
  energy_source: 'renewable' | 'mixed' | 'fossil'
  monthly_kwh: number
}

export interface ShoppingData {
  purchases_per_month: number
  clothing_items_per_year: number
  electronics_per_year: number
}

export interface TravelData {
  short_haul_flights: number
  long_haul_flights: number
}

export interface UserProfile {
  transport: TransportData
  food: FoodData
  energy: EnergyData
  shopping: ShoppingData
  travel: TravelData
}

export interface CarbonScore {
  total_tons: number
  breakdown: {
    transport: number
    food: number
    energy: number
    shopping: number
    travel: number
  }
  grade: 'A' | 'B' | 'C' | 'D' | 'F'
  benchmarks: {
    global_avg: number
    us_avg: number
    eu_avg: number
    uk_avg: number
    target_2030: number
  }
  percentile: number
}

export interface SimulationResult {
  original_tons: number
  new_tons: number
  savings_tons: number
  money_saved: number
  trees_equivalent: number
  percentage_reduction: number
  breakdown: Record<string, number>
}

export interface ScenarioChanges {
  vegetarian_diet: boolean
  buy_ev: boolean
  install_solar: boolean
  public_transport_3x: boolean
  reduce_flights_50: boolean
  led_bulbs: boolean
  reduce_fast_fashion: boolean
}

export interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  timestamp: Date
}

export interface RoadmapMilestone {
  id: string
  title: string
  description: string
  difficulty: 'Easy' | 'Medium' | 'Hard'
  cost_range: string
  co2_reduction: number
  timeline_days: number
  category: string
  completed: boolean
}
