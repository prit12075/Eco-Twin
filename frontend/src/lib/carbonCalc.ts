import { UserProfile, CarbonScore, ScenarioChanges, SimulationResult } from '@/types'

const EMISSION_FACTORS = {
  transport: {
    petrol_car_per_km: 0.192,
    diesel_car_per_km: 0.171,
    electric_car_per_km: 0.053,
    bus_per_km: 0.089,
    train_per_km: 0.041,
  },
  food: {
    vegan: 1.5,
    vegetarian: 1.7,
    omnivore: 2.5,
    heavy_meat: 3.3,
  },
  energy: {
    renewable_per_kwh: 0.020,
    mixed_per_kwh: 0.233,
    fossil_per_kwh: 0.450,
  },
  flights: {
    short_haul_per_flight: 0.255,
    long_haul_per_flight: 1.620,
  },
  shopping: {
    clothing_item: 0.025,
    electronics_item: 0.300,
    general_purchase: 0.010,
  }
}

const BENCHMARKS = {
  global_avg: 4.7,
  us_avg: 14.5,
  eu_avg: 7.2,
  uk_avg: 5.5,
  target_2030: 2.5,
}

export function calculateCarbonFootprint(profile: UserProfile): CarbonScore {
  const carFactorMap: Record<string, keyof typeof EMISSION_FACTORS.transport> = {
    petrol: 'petrol_car_per_km',
    diesel: 'diesel_car_per_km',
    electric: 'electric_car_per_km',
  }

  let transport_tons = 0
  if (profile.transport.car_type !== 'none') {
    const factorKey = carFactorMap[profile.transport.car_type] || 'petrol_car_per_km'
    transport_tons += (profile.transport.weekly_km * 52 * EMISSION_FACTORS.transport[factorKey]) / 1000
  }
  transport_tons += (profile.transport.public_transport_km * 52 * EMISSION_FACTORS.transport.bus_per_km) / 1000

  const wasteMultiplier: Record<string, number> = { low: 0.9, medium: 1.0, high: 1.15 }
  const food_tons = EMISSION_FACTORS.food[profile.food.diet_type] * (wasteMultiplier[profile.food.food_waste_level] || 1.0)

  const energyFactorMap: Record<string, keyof typeof EMISSION_FACTORS.energy> = {
    renewable: 'renewable_per_kwh',
    mixed: 'mixed_per_kwh',
    fossil: 'fossil_per_kwh',
  }
  const energyFactor = EMISSION_FACTORS.energy[energyFactorMap[profile.energy.energy_source] || 'mixed_per_kwh']
  const energy_tons = (profile.energy.monthly_kwh * 12 * energyFactor) / 1000

  const shopping_tons =
    profile.shopping.clothing_items_per_year * EMISSION_FACTORS.shopping.clothing_item +
    profile.shopping.electronics_per_year * EMISSION_FACTORS.shopping.electronics_item +
    profile.shopping.purchases_per_month * 12 * EMISSION_FACTORS.shopping.general_purchase

  const travel_tons =
    profile.travel.short_haul_flights * EMISSION_FACTORS.flights.short_haul_per_flight +
    profile.travel.long_haul_flights * EMISSION_FACTORS.flights.long_haul_per_flight

  const total = transport_tons + food_tons + energy_tons + shopping_tons + travel_tons

  let grade: CarbonScore['grade'] = 'A'
  if (total > 15) grade = 'F'
  else if (total > 10) grade = 'D'
  else if (total > 6) grade = 'C'
  else if (total > 3) grade = 'B'

  return {
    total_tons: Math.round(total * 100) / 100,
    breakdown: {
      transport: Math.round(transport_tons * 100) / 100,
      food: Math.round(food_tons * 100) / 100,
      energy: Math.round(energy_tons * 100) / 100,
      shopping: Math.round(shopping_tons * 100) / 100,
      travel: Math.round(travel_tons * 100) / 100,
    },
    grade,
    benchmarks: BENCHMARKS,
    percentile: Math.max(5, Math.min(95, Math.round(100 - (total / BENCHMARKS.global_avg) * 50))),
  }
}

export function simulateScenario(profile: UserProfile, changes: ScenarioChanges): SimulationResult {
  const baseline = calculateCarbonFootprint(profile)
  const modified: UserProfile = JSON.parse(JSON.stringify(profile))

  if (changes.vegetarian_diet) modified.food.diet_type = 'vegetarian'
  if (changes.buy_ev) modified.transport.car_type = 'electric'
  if (changes.install_solar) {
    modified.energy.energy_source = 'renewable'
    modified.energy.monthly_kwh *= 0.2
  }
  if (changes.public_transport_3x) {
    modified.transport.weekly_km *= 0.4
  }
  if (changes.reduce_flights_50) {
    modified.travel.short_haul_flights = Math.floor(modified.travel.short_haul_flights * 0.5)
    modified.travel.long_haul_flights = Math.floor(modified.travel.long_haul_flights * 0.5)
  }
  if (changes.led_bulbs) {
    modified.energy.monthly_kwh *= 0.92
  }
  if (changes.reduce_fast_fashion) {
    modified.shopping.clothing_items_per_year = Math.floor(modified.shopping.clothing_items_per_year * 0.5)
  }

  const newScore = calculateCarbonFootprint(modified)
  const savings = baseline.total_tons - newScore.total_tons
  const money_saved = savings * 50 + (changes.buy_ev ? 1200 : 0)

  return {
    original_tons: baseline.total_tons,
    new_tons: newScore.total_tons,
    savings_tons: Math.round(savings * 100) / 100,
    money_saved: Math.round(money_saved * 100) / 100,
    trees_equivalent: Math.max(0, Math.round(savings / 0.021)),
    percentage_reduction: baseline.total_tons > 0 ? Math.round((savings / baseline.total_tons) * 1000) / 10 : 0,
    breakdown: newScore.breakdown,
  }
}
