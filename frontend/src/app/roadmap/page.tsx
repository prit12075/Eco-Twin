'use client'
import { useState, useEffect } from 'react'
import { Navbar } from '@/components/layout/Navbar'
import { useEcoTwinStore } from '@/lib/store'
import { roadmapApi } from '@/lib/api'
import { RoadmapMilestone } from '@/types'
import { CheckCircle, Circle, Zap, Leaf, ShoppingBag, Plane, Car } from 'lucide-react'

const TABS = ['30 Days', '90 Days', '1 Year', '5 Years']

const categoryColors: Record<string, string> = {
  energy: 'text-yellow-400', food: 'text-green-400',
  transport: 'text-blue-400', shopping: 'text-purple-400', travel: 'text-red-400',
}
const difficultyColors: Record<string, string> = { Easy: 'text-green-400 border-green-700 bg-green-900/20', Medium: 'text-yellow-400 border-yellow-700 bg-yellow-900/20', Hard: 'text-red-400 border-red-700 bg-red-900/20' }

const STATIC_MILESTONES: RoadmapMilestone[] = [
  { id: '1', title: 'Switch to LED lighting', description: 'Replace all bulbs with LEDs to cut lighting energy by 75%', difficulty: 'Easy', cost_range: '$20-50', co2_reduction: 0.15, timeline_days: 7, category: 'energy', completed: false },
  { id: '2', title: 'Meatless Mondays', description: 'Cut meat one day per week, reducing food emissions by ~14%', difficulty: 'Easy', cost_range: '$0', co2_reduction: 0.3, timeline_days: 14, category: 'food', completed: false },
  { id: '3', title: 'Public transport trial', description: 'Use public transit for commute 2-3 times per week for a month', difficulty: 'Medium', cost_range: '$0-30', co2_reduction: 0.5, timeline_days: 30, category: 'transport', completed: false },
  { id: '4', title: 'Green energy tariff', description: 'Switch electricity supplier to 100% renewable energy', difficulty: 'Easy', cost_range: '$0-20/month', co2_reduction: 1.2, timeline_days: 30, category: 'energy', completed: false },
  { id: '5', title: 'Reduce food waste', description: 'Meal plan weekly to cut food waste by 50%', difficulty: 'Easy', cost_range: '$0', co2_reduction: 0.25, timeline_days: 30, category: 'food', completed: false },
  { id: '6', title: 'Switch to vegetarian diet', description: 'Transition to plant-based diet for major footprint reduction', difficulty: 'Medium', cost_range: '$0', co2_reduction: 0.8, timeline_days: 90, category: 'food', completed: false },
  { id: '7', title: 'Smart thermostat', description: 'Automate heating/cooling for 10-15% energy savings', difficulty: 'Easy', cost_range: '$150-250', co2_reduction: 0.3, timeline_days: 60, category: 'energy', completed: false },
  { id: '8', title: 'Capsule wardrobe', description: 'Commit to buying max 10 new clothing items per year', difficulty: 'Medium', cost_range: '$0', co2_reduction: 0.3, timeline_days: 90, category: 'shopping', completed: false },
  { id: '9', title: 'Reduce air travel', description: 'Replace one flight with train or video call per year', difficulty: 'Medium', cost_range: '$0', co2_reduction: 1.6, timeline_days: 180, category: 'travel', completed: false },
  { id: '10', title: 'Buy an EV or hybrid', description: 'Switch to electric or hybrid vehicle on next purchase', difficulty: 'Hard', cost_range: '$5000+', co2_reduction: 2.5, timeline_days: 365, category: 'transport', completed: false },
  { id: '11', title: 'Install solar panels', description: 'Generate your own clean energy with rooftop solar', difficulty: 'Hard', cost_range: '$8000-20000', co2_reduction: 2.0, timeline_days: 365, category: 'energy', completed: false },
  { id: '12', title: 'Full diet transition', description: 'Commit to vegan diet and regenerative food choices', difficulty: 'Hard', cost_range: '$0', co2_reduction: 1.5, timeline_days: 1825, category: 'food', completed: false },
]

const tabDayRanges = [30, 90, 365, 1825]

export default function RoadmapPage() {
  const [activeTab, setActiveTab] = useState(0)
  const { roadmapProgress, toggleMilestone } = useEcoTwinStore()
  const milestones = STATIC_MILESTONES.filter(m => m.timeline_days <= tabDayRanges[activeTab])
  const completed = milestones.filter(m => roadmapProgress[m.id]).length
  const totalCO2 = milestones.reduce((sum, m) => sum + m.co2_reduction, 0)
  const savedCO2 = milestones.filter(m => roadmapProgress[m.id]).reduce((sum, m) => sum + m.co2_reduction, 0)

  return (
    <div className="min-h-screen bg-[#0a0f0d]">
      <Navbar />
      <div className="pt-16 max-w-5xl mx-auto px-4 py-8">
        <h1 className="text-3xl font-bold text-white mb-2">Carbon Reduction Roadmap</h1>
        <p className="text-gray-400 mb-6">Your personalized plan to a sustainable future</p>

        {/* Tabs */}
        <div className="flex gap-2 mb-6 p-1 bg-gray-900/50 rounded-xl w-fit">
          {TABS.map((tab, i) => (
            <button key={tab} onClick={() => setActiveTab(i)}
              className={`px-5 py-2 rounded-lg text-sm font-medium transition-all ${activeTab === i ? 'bg-emerald-600 text-white' : 'text-gray-400 hover:text-white'}`}>
              {tab}
            </button>
          ))}
        </div>

        {/* Progress */}
        <div className="bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-5 mb-6 grid grid-cols-3 gap-4">
          <div>
            <div className="text-sm text-gray-500 mb-1">Milestones</div>
            <div className="text-2xl font-bold text-white">{completed}/{milestones.length}</div>
          </div>
          <div>
            <div className="text-sm text-gray-500 mb-1">CO₂ Potential</div>
            <div className="text-2xl font-bold text-emerald-400">{totalCO2.toFixed(1)}t</div>
          </div>
          <div>
            <div className="text-sm text-gray-500 mb-1">CO₂ Saved</div>
            <div className="text-2xl font-bold text-green-400">{savedCO2.toFixed(1)}t</div>
          </div>
        </div>

        {/* Milestones */}
        <div className="space-y-3">
          {milestones.map(m => {
            const done = roadmapProgress[m.id]
            return (
              <div key={m.id} className={`border rounded-xl p-5 transition-all flex gap-4 ${done ? 'border-emerald-700/60 bg-emerald-900/10' : 'border-gray-700/40 bg-gray-900/10'}`}>
                <button onClick={() => toggleMilestone(m.id)} className="mt-0.5 flex-shrink-0">
                  {done ? <CheckCircle className="w-5 h-5 text-emerald-400" /> : <Circle className="w-5 h-5 text-gray-600" />}
                </button>
                <div className="flex-1">
                  <div className="flex flex-wrap items-start gap-2 mb-1">
                    <span className={`font-medium ${done ? 'text-gray-400 line-through' : 'text-white'}`}>{m.title}</span>
                    <span className={`text-xs px-2 py-0.5 rounded border ${difficultyColors[m.difficulty]}`}>{m.difficulty}</span>
                    <span className={`text-xs px-2 py-0.5 rounded bg-gray-800 border border-gray-700 ${categoryColors[m.category]}`}>{m.category}</span>
                  </div>
                  <p className="text-sm text-gray-400 mb-2">{m.description}</p>
                  <div className="flex flex-wrap gap-4 text-xs text-gray-500">
                    <span className="text-emerald-400">-{m.co2_reduction}t CO₂/yr</span>
                    <span>Cost: {m.cost_range}</span>
                    <span>Day {m.timeline_days}</span>
                  </div>
                </div>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
