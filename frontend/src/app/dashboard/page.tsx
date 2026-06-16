'use client'
import { useEffect } from 'react'
import { useRouter } from 'next/navigation'
import Link from 'next/link'
import { useEcoTwinStore } from '@/lib/store'
import { Navbar } from '@/components/layout/Navbar'
import { CarbonScoreCard } from '@/components/dashboard/CarbonScoreCard'
import { EmissionsChart } from '@/components/dashboard/EmissionsChart'
import { BenchmarkComparison } from '@/components/dashboard/BenchmarkComparison'
import { QuickActions } from '@/components/dashboard/QuickActions'
import { Leaf, ArrowRight, TrendingDown } from 'lucide-react'

const DEMO_SCORE = {
  total_tons: 7.2,
  breakdown: { transport: 2.1, food: 2.5, energy: 1.4, shopping: 0.7, travel: 0.5 },
  grade: 'C' as const,
  benchmarks: { global_avg: 4.7, us_avg: 14.5, eu_avg: 7.2, uk_avg: 5.5, target_2030: 2.5 },
  percentile: 45,
}

export default function DashboardPage() {
  const { carbonScore, userProfile } = useEcoTwinStore()
  const score = carbonScore || DEMO_SCORE
  const router = useRouter()

  const topCategory = Object.entries(score.breakdown).sort((a, b) => b[1] - a[1])[0]

  return (
    <div className="min-h-screen bg-[#0a0f0d]">
      <Navbar />
      <div className="pt-16 max-w-7xl mx-auto px-4 py-8">
        {/* Header */}
        <div className="flex items-center justify-between mb-8">
          <div>
            <h1 className="text-3xl font-bold text-white">Your Dashboard</h1>
            <p className="text-gray-400 mt-1">Here&apos;s your carbon intelligence overview</p>
          </div>
          {!userProfile && (
            <Link href="/onboarding" className="flex items-center gap-2 bg-emerald-600 hover:bg-emerald-500 text-white px-4 py-2 rounded-lg text-sm transition-colors">
              <Leaf className="w-4 h-4" /> Complete Setup
            </Link>
          )}
        </div>

        {/* AI Insight Banner */}
        <div className="bg-gradient-to-r from-emerald-900/30 to-teal-900/20 border border-emerald-800/40 rounded-xl p-4 mb-6 flex items-start gap-3">
          <div className="w-8 h-8 bg-emerald-600 rounded-lg flex items-center justify-center flex-shrink-0 mt-0.5">
            <Leaf className="w-4 h-4 text-white" />
          </div>
          <div>
            <div className="text-sm font-medium text-emerald-400 mb-1">EcoTwin AI Insight</div>
            <p className="text-sm text-gray-300">
              Your biggest opportunity is <strong className="text-white">{topCategory[0]}</strong> ({topCategory[1].toFixed(1)}t/yr).
              Switching to a vegetarian diet could save <strong className="text-emerald-400">0.8t CO₂</strong> per year —
              that&apos;s like taking your car off the road for 4 months.{' '}
              <Link href="/coach" className="text-emerald-400 hover:text-emerald-300 underline">Ask your coach for a plan →</Link>
            </p>
          </div>
        </div>

        {/* Main Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-6">
          <CarbonScoreCard score={score} />
          <div className="lg:col-span-2">
            <EmissionsChart breakdown={score.breakdown} />
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
          <BenchmarkComparison userScore={score.total_tons} benchmarks={score.benchmarks} />
          <QuickActions />
        </div>

        {/* Quick Wins */}
        <div className="bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-6">
          <h3 className="text-sm text-gray-400 uppercase tracking-wide mb-4">Top Quick Wins</h3>
          <div className="grid md:grid-cols-3 gap-4">
            {[
              { action: 'Switch to LED bulbs', saving: '0.15t/yr', effort: 'Easy', cost: '$20-50' },
              { action: 'Meatless Mondays', saving: '0.3t/yr', effort: 'Easy', cost: 'Free' },
              { action: 'Green energy tariff', saving: '1.2t/yr', effort: 'Easy', cost: '$0/mo' },
            ].map(({ action, saving, effort, cost }) => (
              <div key={action} className="flex items-start gap-3 p-3 bg-gray-900/30 rounded-lg">
                <TrendingDown className="w-5 h-5 text-emerald-400 flex-shrink-0 mt-0.5" />
                <div>
                  <div className="text-sm font-medium text-white">{action}</div>
                  <div className="text-xs text-emerald-400">{saving} saved</div>
                  <div className="text-xs text-gray-600">{effort} · {cost}</div>
                </div>
              </div>
            ))}
          </div>
          <Link href="/roadmap" className="flex items-center gap-1 text-emerald-400 hover:text-emerald-300 text-sm mt-4 transition-colors">
            See full roadmap <ArrowRight className="w-4 h-4" />
          </Link>
        </div>
      </div>
    </div>
  )
}
