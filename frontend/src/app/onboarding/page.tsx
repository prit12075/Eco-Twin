'use client'
import { useState } from 'react'
import { useRouter } from 'next/navigation'
import { Leaf, ChevronRight, ChevronLeft, Car, Utensils, Zap, ShoppingBag, Plane } from 'lucide-react'
import { useEcoTwinStore } from '@/lib/store'
import { calculateCarbonFootprint } from '@/lib/carbonCalc'
import { UserProfile } from '@/types'

const steps = [
  { id: 1, title: 'Transportation', icon: Car, desc: 'How do you get around?' },
  { id: 2, title: 'Food & Diet', icon: Utensils, desc: 'What do you eat?' },
  { id: 3, title: 'Home Energy', icon: Zap, desc: 'How do you power your home?' },
  { id: 4, title: 'Shopping', icon: ShoppingBag, desc: 'What do you buy?' },
  { id: 5, title: 'Travel', icon: Plane, desc: 'How far do you fly?' },
]

const defaultProfile: UserProfile = {
  transport: { car_type: 'petrol', weekly_km: 150, public_transport_km: 20 },
  food: { diet_type: 'omnivore', food_waste_level: 'medium' },
  energy: { home_size: 'medium', energy_source: 'mixed', monthly_kwh: 300 },
  shopping: { purchases_per_month: 5, clothing_items_per_year: 20, electronics_per_year: 2 },
  travel: { short_haul_flights: 2, long_haul_flights: 1 },
}

export default function OnboardingPage() {
  const [step, setStep] = useState(1)
  const [profile, setProfile] = useState<UserProfile>(defaultProfile)
  const { setUserProfile, setCarbonScore } = useEcoTwinStore()
  const router = useRouter()

  const updateTransport = (field: string, value: string | number) =>
    setProfile(p => ({ ...p, transport: { ...p.transport, [field]: value } }))
  const updateFood = (field: string, value: string) =>
    setProfile(p => ({ ...p, food: { ...p.food, [field]: value } }))
  const updateEnergy = (field: string, value: string | number) =>
    setProfile(p => ({ ...p, energy: { ...p.energy, [field]: value } }))
  const updateShopping = (field: string, value: number) =>
    setProfile(p => ({ ...p, shopping: { ...p.shopping, [field]: value } }))
  const updateTravel = (field: string, value: number) =>
    setProfile(p => ({ ...p, travel: { ...p.travel, [field]: value } }))

  const handleFinish = () => {
    const score = calculateCarbonFootprint(profile)
    setUserProfile(profile)
    setCarbonScore(score)
    router.push('/dashboard')
  }

  const labelClass = "block text-sm text-gray-400 mb-2"
  const selectClass = "w-full bg-gray-900/50 border border-emerald-900 text-white rounded-lg px-3 py-2.5 text-sm focus:outline-none focus:border-emerald-500"
  const inputClass = "w-full bg-gray-900/50 border border-emerald-900 text-white rounded-lg px-3 py-2.5 text-sm focus:outline-none focus:border-emerald-500"

  return (
    <div className="min-h-screen bg-[#0a0f0d] flex flex-col items-center justify-center px-4 py-12">
      <div className="w-full max-w-2xl">
        {/* Header */}
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-2 mb-4">
            <div className="w-8 h-8 bg-emerald-600 rounded-lg flex items-center justify-center">
              <Leaf className="w-5 h-5 text-white" />
            </div>
            <span className="font-bold text-lg text-white">EcoTwin</span>
          </div>
          <h1 className="text-3xl font-bold text-white mb-2">Carbon Snapshot</h1>
          <p className="text-gray-400">5 minutes to understand your footprint</p>
        </div>

        {/* Step indicators */}
        <div className="flex items-center justify-center gap-2 mb-8">
          {steps.map((s, i) => (
            <div key={s.id} className="flex items-center">
              <div className={`w-9 h-9 rounded-full flex items-center justify-center text-sm font-medium transition-all ${
                step === s.id ? 'bg-emerald-600 text-white' :
                step > s.id ? 'bg-emerald-900 text-emerald-400 border border-emerald-600' :
                'bg-gray-800 text-gray-500'
              }`}>
                {step > s.id ? '✓' : s.id}
              </div>
              {i < steps.length - 1 && <div className={`w-8 h-0.5 mx-1 ${step > s.id ? 'bg-emerald-600' : 'bg-gray-700'}`} />}
            </div>
          ))}
        </div>

        {/* Card */}
        <div className="bg-emerald-900/10 border border-emerald-900/40 rounded-2xl p-8">
          {step === 1 && (
            <div className="space-y-6">
              <div className="flex items-center gap-3 mb-6">
                <Car className="w-6 h-6 text-emerald-400" />
                <div>
                  <h2 className="text-xl font-semibold text-white">Transportation</h2>
                  <p className="text-sm text-gray-400">How do you get around day to day?</p>
                </div>
              </div>
              <div>
                <label className={labelClass}>Primary vehicle type</label>
                <select className={selectClass} value={profile.transport.car_type} onChange={e => updateTransport('car_type', e.target.value)}>
                  <option value="none">No car / walk/cycle only</option>
                  <option value="petrol">Petrol/Gasoline car</option>
                  <option value="diesel">Diesel car</option>
                  <option value="electric">Electric vehicle</option>
                </select>
              </div>
              <div>
                <label className={labelClass}>Weekly driving distance (km): {profile.transport.weekly_km} km</label>
                <input type="range" min="0" max="800" value={profile.transport.weekly_km} onChange={e => updateTransport('weekly_km', Number(e.target.value))} className="w-full accent-emerald-500" />
                <div className="flex justify-between text-xs text-gray-600 mt-1"><span>0</span><span>800 km</span></div>
              </div>
              <div>
                <label className={labelClass}>Weekly public transport (km): {profile.transport.public_transport_km} km</label>
                <input type="range" min="0" max="200" value={profile.transport.public_transport_km} onChange={e => updateTransport('public_transport_km', Number(e.target.value))} className="w-full accent-emerald-500" />
              </div>
            </div>
          )}

          {step === 2 && (
            <div className="space-y-6">
              <div className="flex items-center gap-3 mb-6">
                <Utensils className="w-6 h-6 text-emerald-400" />
                <div>
                  <h2 className="text-xl font-semibold text-white">Food & Diet</h2>
                  <p className="text-sm text-gray-400">Food choices are one of the biggest carbon factors</p>
                </div>
              </div>
              <div>
                <label className={labelClass}>Diet type</label>
                <div className="grid grid-cols-2 gap-3">
                  {[
                    { value: 'vegan', label: '🌱 Vegan', desc: '1.5t CO₂/yr' },
                    { value: 'vegetarian', label: '🥗 Vegetarian', desc: '1.7t CO₂/yr' },
                    { value: 'omnivore', label: '🍗 Omnivore', desc: '2.5t CO₂/yr' },
                    { value: 'heavy_meat', label: '🥩 Heavy Meat', desc: '3.3t CO₂/yr' },
                  ].map(opt => (
                    <button key={opt.value} onClick={() => updateFood('diet_type', opt.value)}
                      className={`p-3 rounded-xl border text-left transition-all ${profile.food.diet_type === opt.value ? 'border-emerald-500 bg-emerald-900/30' : 'border-gray-700 hover:border-gray-500'}`}>
                      <div className="font-medium text-white text-sm">{opt.label}</div>
                      <div className="text-xs text-gray-500">{opt.desc}</div>
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <label className={labelClass}>Food waste level</label>
                <select className={selectClass} value={profile.food.food_waste_level} onChange={e => updateFood('food_waste_level', e.target.value)}>
                  <option value="low">Low - I rarely waste food</option>
                  <option value="medium">Medium - Some goes in the bin</option>
                  <option value="high">High - I throw away a lot</option>
                </select>
              </div>
            </div>
          )}

          {step === 3 && (
            <div className="space-y-6">
              <div className="flex items-center gap-3 mb-6">
                <Zap className="w-6 h-6 text-emerald-400" />
                <div>
                  <h2 className="text-xl font-semibold text-white">Home Energy</h2>
                  <p className="text-sm text-gray-400">Your home&apos;s energy use and source</p>
                </div>
              </div>
              <div>
                <label className={labelClass}>Home size</label>
                <select className={selectClass} value={profile.energy.home_size} onChange={e => updateEnergy('home_size', e.target.value)}>
                  <option value="small">Small (studio/1 bed, &lt;60m²)</option>
                  <option value="medium">Medium (2-3 bed, 60-120m²)</option>
                  <option value="large">Large (4+ bed, &gt;120m²)</option>
                </select>
              </div>
              <div>
                <label className={labelClass}>Energy source</label>
                <select className={selectClass} value={profile.energy.energy_source} onChange={e => updateEnergy('energy_source', e.target.value)}>
                  <option value="renewable">100% Renewable (solar/wind)</option>
                  <option value="mixed">Mixed grid (some renewable)</option>
                  <option value="fossil">Mainly fossil fuels</option>
                </select>
              </div>
              <div>
                <label className={labelClass}>Monthly electricity usage (kWh): {profile.energy.monthly_kwh} kWh</label>
                <input type="range" min="50" max="1000" value={profile.energy.monthly_kwh} onChange={e => updateEnergy('monthly_kwh', Number(e.target.value))} className="w-full accent-emerald-500" />
                <div className="flex justify-between text-xs text-gray-600 mt-1"><span>50 kWh</span><span>1000 kWh</span></div>
              </div>
            </div>
          )}

          {step === 4 && (
            <div className="space-y-6">
              <div className="flex items-center gap-3 mb-6">
                <ShoppingBag className="w-6 h-6 text-emerald-400" />
                <div>
                  <h2 className="text-xl font-semibold text-white">Shopping</h2>
                  <p className="text-sm text-gray-400">Consumer goods and their embodied carbon</p>
                </div>
              </div>
              <div>
                <label className={labelClass}>General purchases per month: {profile.shopping.purchases_per_month}</label>
                <input type="range" min="0" max="30" value={profile.shopping.purchases_per_month} onChange={e => updateShopping('purchases_per_month', Number(e.target.value))} className="w-full accent-emerald-500" />
              </div>
              <div>
                <label className={labelClass}>Clothing items per year: {profile.shopping.clothing_items_per_year}</label>
                <input type="range" min="0" max="100" value={profile.shopping.clothing_items_per_year} onChange={e => updateShopping('clothing_items_per_year', Number(e.target.value))} className="w-full accent-emerald-500" />
              </div>
              <div>
                <label className={labelClass}>Electronics purchased per year: {profile.shopping.electronics_per_year}</label>
                <input type="range" min="0" max="10" value={profile.shopping.electronics_per_year} onChange={e => updateShopping('electronics_per_year', Number(e.target.value))} className="w-full accent-emerald-500" />
              </div>
            </div>
          )}

          {step === 5 && (
            <div className="space-y-6">
              <div className="flex items-center gap-3 mb-6">
                <Plane className="w-6 h-6 text-emerald-400" />
                <div>
                  <h2 className="text-xl font-semibold text-white">Air Travel</h2>
                  <p className="text-sm text-gray-400">Flights are a major source of emissions</p>
                </div>
              </div>
              <div>
                <label className={labelClass}>Short-haul flights per year (&lt;4 hrs): {profile.travel.short_haul_flights}</label>
                <input type="range" min="0" max="20" value={profile.travel.short_haul_flights} onChange={e => updateTravel('short_haul_flights', Number(e.target.value))} className="w-full accent-emerald-500" />
                <div className="text-xs text-gray-600 mt-1">0.26t CO₂ per return flight</div>
              </div>
              <div>
                <label className={labelClass}>Long-haul flights per year (&gt;4 hrs): {profile.travel.long_haul_flights}</label>
                <input type="range" min="0" max="10" value={profile.travel.long_haul_flights} onChange={e => updateTravel('long_haul_flights', Number(e.target.value))} className="w-full accent-emerald-500" />
                <div className="text-xs text-gray-600 mt-1">1.62t CO₂ per return flight</div>
              </div>
              <div className="bg-emerald-900/20 border border-emerald-800 rounded-xl p-4 mt-4">
                <div className="text-sm text-emerald-400 font-medium mb-1">✨ Almost done!</div>
                <div className="text-xs text-gray-400">Click &quot;Calculate My Footprint&quot; to see your personalized carbon score and get started with your EcoTwin AI coach.</div>
              </div>
            </div>
          )}

          {/* Navigation */}
          <div className="flex justify-between mt-8">
            {step > 1 ? (
              <button onClick={() => setStep(s => s - 1)} className="flex items-center gap-2 text-gray-400 hover:text-white px-4 py-2 rounded-lg border border-gray-700 hover:border-gray-500 transition-colors">
                <ChevronLeft className="w-4 h-4" /> Back
              </button>
            ) : <div />}
            {step < 5 ? (
              <button onClick={() => setStep(s => s + 1)} className="flex items-center gap-2 bg-emerald-600 hover:bg-emerald-500 text-white px-6 py-2 rounded-lg transition-colors">
                Next <ChevronRight className="w-4 h-4" />
              </button>
            ) : (
              <button onClick={handleFinish} className="flex items-center gap-2 bg-emerald-600 hover:bg-emerald-500 text-white px-6 py-2 rounded-lg transition-colors">
                Calculate My Footprint <ChevronRight className="w-4 h-4" />
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
