'use client'
import { Navbar } from '@/components/layout/Navbar'
import { useEcoTwinStore } from '@/lib/store'
import { TreePine, Zap, Car, Plane, Award, Share2 } from 'lucide-react'

export default function ImpactPage() {
  const { carbonScore, roadmapProgress } = useEcoTwinStore()
  const score = carbonScore?.total_tons || 7.2
  const global_avg = 4.7
  const savings = Math.max(0, global_avg - score)
  const completedMilestones = Object.values(roadmapProgress).filter(Boolean).length

  const impactCards = [
    {
      icon: TreePine,
      color: 'text-green-400',
      bg: 'from-green-900/30 to-emerald-900/20 border-green-800/40',
      label: 'Trees Equivalent',
      value: Math.round(savings * 47.6),
      unit: 'trees planted',
      desc: 'The number of trees that would need to be planted to offset this saving annually',
    },
    {
      icon: Zap,
      color: 'text-yellow-400',
      bg: 'from-yellow-900/30 to-amber-900/20 border-yellow-800/40',
      label: 'Home Energy',
      value: Math.round(savings * 3.2),
      unit: 'months powered',
      desc: 'How long this CO₂ saving could power an average home with renewable energy',
    },
    {
      icon: Car,
      color: 'text-blue-400',
      bg: 'from-blue-900/30 to-cyan-900/20 border-blue-800/40',
      label: 'Car Journey',
      value: Math.round(savings * 5208),
      unit: 'km off the road',
      desc: 'The equivalent distance removed from road travel compared to an average driver',
    },
    {
      icon: Plane,
      color: 'text-purple-400',
      bg: 'from-purple-900/30 to-indigo-900/20 border-purple-800/40',
      label: 'Flights Avoided',
      value: Math.round(savings / 1.62 * 10) / 10,
      unit: 'long-haul flights',
      desc: 'The number of return long-haul flights your savings are equivalent to avoiding',
    },
  ]

  const badges = [
    { name: 'First Steps', desc: 'Completed carbon snapshot', earned: true, icon: '🌱' },
    { name: 'Dashboard Pro', desc: 'Visited dashboard', earned: !!carbonScore, icon: '📊' },
    { name: 'Action Taker', desc: 'Completed 3+ milestones', earned: completedMilestones >= 3, icon: '⚡' },
    { name: 'Eco Warrior', desc: 'Under 4t CO₂/yr', earned: score < 4, icon: '🛡️' },
    { name: 'Carbon Neutral', desc: 'Under 2.5t CO₂/yr', earned: score < 2.5, icon: '🌍' },
  ]

  return (
    <div className="min-h-screen bg-[#0a0f0d]">
      <Navbar />
      <div className="pt-16 max-w-5xl mx-auto px-4 py-8">
        <div className="flex items-center justify-between mb-8">
          <div>
            <h1 className="text-3xl font-bold text-white">Your EcoTwin Story</h1>
            <p className="text-gray-400 mt-1">The impact you&apos;ve made visualized in a way that matters</p>
          </div>
          <button className="flex items-center gap-2 border border-emerald-700 text-emerald-400 hover:bg-emerald-900/20 px-4 py-2 rounded-lg text-sm transition-colors">
            <Share2 className="w-4 h-4" /> Share
          </button>
        </div>

        {/* Impact cards */}
        <div className="grid md:grid-cols-2 gap-4 mb-8">
          {impactCards.map(({ icon: Icon, color, bg, label, value, unit, desc }) => (
            <div key={label} className={`bg-gradient-to-br ${bg} border rounded-xl p-6`}>
              <div className="flex items-start gap-4">
                <div className="w-10 h-10 bg-gray-900/50 rounded-xl flex items-center justify-center flex-shrink-0">
                  <Icon className={`w-5 h-5 ${color}`} />
                </div>
                <div>
                  <div className="text-xs text-gray-500 uppercase tracking-wide mb-1">{label}</div>
                  <div className="text-3xl font-bold text-white">{value.toLocaleString()}</div>
                  <div className={`text-sm ${color} mb-2`}>{unit}</div>
                  <div className="text-xs text-gray-400">{desc}</div>
                </div>
              </div>
            </div>
          ))}
        </div>

        {/* Score summary */}
        <div className="bg-gradient-to-r from-emerald-900/30 to-teal-900/20 border border-emerald-700/40 rounded-xl p-6 mb-8">
          <h3 className="text-lg font-semibold text-white mb-4">Your Carbon Profile</h3>
          <div className="grid grid-cols-3 gap-6 text-center">
            <div>
              <div className="text-3xl font-bold text-white">{score.toFixed(1)}t</div>
              <div className="text-sm text-gray-400">CO₂e per year</div>
            </div>
            <div>
              <div className={`text-3xl font-bold ${carbonScore ? (score < 6 ? 'text-emerald-400' : score < 10 ? 'text-yellow-400' : 'text-red-400') : 'text-gray-400'}`}>{carbonScore?.grade || 'C'}</div>
              <div className="text-sm text-gray-400">Sustainability grade</div>
            </div>
            <div>
              <div className="text-3xl font-bold text-emerald-400">{completedMilestones}</div>
              <div className="text-sm text-gray-400">Milestones completed</div>
            </div>
          </div>
        </div>

        {/* Badges */}
        <div className="bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-6">
          <div className="flex items-center gap-2 mb-6">
            <Award className="w-5 h-5 text-yellow-400" />
            <h3 className="text-lg font-semibold text-white">Badges Earned</h3>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
            {badges.map(b => (
              <div key={b.name} className={`text-center p-4 rounded-xl border transition-all ${b.earned ? 'border-emerald-700/60 bg-emerald-900/20' : 'border-gray-800 bg-gray-900/20 opacity-40'}`}>
                <div className="text-3xl mb-2">{b.icon}</div>
                <div className={`text-xs font-medium ${b.earned ? 'text-white' : 'text-gray-500'}`}>{b.name}</div>
                <div className="text-xs text-gray-600 mt-1">{b.desc}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
