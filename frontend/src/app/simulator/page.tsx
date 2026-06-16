'use client'
import { useState } from 'react'
import { Navbar } from '@/components/layout/Navbar'
import { useEcoTwinStore } from '@/lib/store'
import { simulateScenario } from '@/lib/carbonCalc'
import { ScenarioChanges } from '@/types'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import { Zap, Car, Sun, Bus, Plane, Lightbulb, ShoppingBag, TreePine, DollarSign } from 'lucide-react'

const defaultProfile = {
  transport: { car_type: 'petrol' as const, weekly_km: 150, public_transport_km: 20 },
  food: { diet_type: 'omnivore' as const, food_waste_level: 'medium' as const },
  energy: { home_size: 'medium' as const, energy_source: 'mixed' as const, monthly_kwh: 300 },
  shopping: { purchases_per_month: 5, clothing_items_per_year: 20, electronics_per_year: 2 },
  travel: { short_haul_flights: 2, long_haul_flights: 1 },
}

const scenarioConfig = [
  { key: 'vegetarian_diet', label: 'Switch to Vegetarian Diet', icon: '🥗', desc: 'Eliminate meat from your diet' },
  { key: 'buy_ev', label: 'Buy an Electric Vehicle', icon: '⚡', desc: 'Replace your petrol/diesel car' },
  { key: 'install_solar', label: 'Install Solar Panels', icon: '☀️', desc: '80% reduction in home energy' },
  { key: 'public_transport_3x', label: 'Public Transport 3×/week', icon: '🚌', desc: 'Reduce driving by 60%' },
  { key: 'reduce_flights_50', label: 'Reduce Flights by 50%', icon: '✈️', desc: 'Cut air travel in half' },
  { key: 'led_bulbs', label: 'Switch to LED Bulbs', icon: '💡', desc: '8% reduction in home energy' },
  { key: 'reduce_fast_fashion', label: 'Buy 50% Less Clothing', icon: '👕', desc: 'Halve clothing purchases' },
]

const defaultScenarios: ScenarioChanges = {
  vegetarian_diet: false, buy_ev: false, install_solar: false, public_transport_3x: false,
  reduce_flights_50: false, led_bulbs: false, reduce_fast_fashion: false,
}

export default function SimulatorPage() {
  const { userProfile, carbonScore } = useEcoTwinStore()
  const profile = userProfile || defaultProfile
  const [scenarios, setScenarios] = useState<ScenarioChanges>(defaultScenarios)

  const toggle = (key: string) => setScenarios(s => ({ ...s, [key]: !s[key as keyof ScenarioChanges] }))
  const result = simulateScenario(profile, scenarios)

  const chartData = [
    { name: 'Current', value: result.original_tons, fill: '#ef4444' },
    { name: 'Simulated', value: result.new_tons, fill: '#10b981' },
  ]

  const categoryData = Object.entries(result.breakdown).map(([k, v]) => ({
    name: k.charAt(0).toUpperCase() + k.slice(1),
    value: Number(v.toFixed(2)),
    fill: ({ transport: '#ef4444', food: '#22c55e', energy: '#eab308', shopping: '#a855f7', travel: '#3b82f6' } as Record<string, string>)[k] || '#6b7280',
  }))

  return (
    <div className="min-h-screen bg-[#0a0f0d]">
      <Navbar />
      <div className="pt-16 max-w-7xl mx-auto px-4 py-8">
        <h1 className="text-3xl font-bold text-white mb-2">Impact Simulator</h1>
        <p className="text-gray-400 mb-8">Toggle lifestyle changes to see their real-time impact on your carbon footprint</p>

        <div className="grid lg:grid-cols-2 gap-8">
          {/* Toggles */}
          <div>
            <div className="space-y-3">
              {scenarioConfig.map(({ key, label, icon, desc }) => {
                const active = scenarios[key as keyof ScenarioChanges]
                return (
                  <button key={key} onClick={() => toggle(key)}
                    className={`w-full flex items-center gap-4 p-4 rounded-xl border transition-all text-left ${active ? 'border-emerald-500 bg-emerald-900/20' : 'border-gray-700/50 bg-gray-900/20 hover:border-gray-600'}`}>
                    <span className="text-2xl">{icon}</span>
                    <div className="flex-1">
                      <div className="font-medium text-white text-sm">{label}</div>
                      <div className="text-xs text-gray-500">{desc}</div>
                    </div>
                    <div className={`w-11 h-6 rounded-full transition-colors relative flex-shrink-0 ${active ? 'bg-emerald-600' : 'bg-gray-700'}`}>
                      <div className={`absolute top-1 w-4 h-4 bg-white rounded-full transition-transform ${active ? 'translate-x-6' : 'translate-x-1'}`} />
                    </div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Results */}
          <div className="space-y-4">
            {/* Main comparison */}
            <div className="bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-6">
              <h3 className="text-sm text-gray-400 uppercase tracking-wide mb-4">Current vs Simulated</h3>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={chartData}>
                  <XAxis dataKey="name" tick={{ fill: '#9ca3af', fontSize: 13 }} axisLine={false} tickLine={false} />
                  <YAxis tick={{ fill: '#9ca3af', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <Tooltip formatter={(v: number) => [`${v.toFixed(2)}t CO₂e/yr`, '']} contentStyle={{ background: '#0f1f14', border: '1px solid #065f46', borderRadius: '8px', color: '#fff' }} />
                  <Bar dataKey="value" radius={[6, 6, 0, 0]}>
                    {chartData.map((entry, i) => <Cell key={i} fill={entry.fill} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>

            {/* Stats cards */}
            <div className="grid grid-cols-3 gap-3">
              <div className="bg-emerald-900/20 border border-emerald-800/40 rounded-xl p-4 text-center">
                <div className="text-2xl font-bold text-emerald-400">{result.savings_tons.toFixed(1)}t</div>
                <div className="text-xs text-gray-500">CO₂ saved/yr</div>
              </div>
              <div className="bg-emerald-900/20 border border-emerald-800/40 rounded-xl p-4 text-center">
                <div className="text-2xl font-bold text-green-400">${result.money_saved.toFixed(0)}</div>
                <div className="text-xs text-gray-500">Money saved/yr</div>
              </div>
              <div className="bg-emerald-900/20 border border-emerald-800/40 rounded-xl p-4 text-center">
                <div className="text-2xl font-bold text-teal-400">{result.trees_equivalent}</div>
                <div className="text-xs text-gray-500">Trees equivalent</div>
              </div>
            </div>

            {result.percentage_reduction > 0 && (
              <div className="bg-gradient-to-r from-emerald-900/30 to-green-900/20 border border-emerald-700/40 rounded-xl p-4">
                <div className="text-lg font-bold text-white">
                  {result.percentage_reduction}% reduction in total footprint
                </div>
                <div className="text-sm text-gray-400 mt-1">
                  From {result.original_tons}t → {result.new_tons.toFixed(2)}t CO₂e/yr
                </div>
              </div>
            )}

            {/* Category breakdown */}
            <div className="bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-6">
              <h3 className="text-sm text-gray-400 uppercase tracking-wide mb-4">New Breakdown</h3>
              <ResponsiveContainer width="100%" height={160}>
                <BarChart data={categoryData} layout="vertical" margin={{ left: 10 }}>
                  <XAxis type="number" tick={{ fill: '#9ca3af', fontSize: 11 }} axisLine={false} tickLine={false} />
                  <YAxis dataKey="name" type="category" tick={{ fill: '#9ca3af', fontSize: 12 }} axisLine={false} tickLine={false} width={70} />
                  <Tooltip formatter={(v: number) => [`${v}t CO₂e`, '']} contentStyle={{ background: '#0f1f14', border: '1px solid #065f46', borderRadius: '8px', color: '#fff' }} />
                  <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                    {categoryData.map((e, i) => <Cell key={i} fill={e.fill} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
