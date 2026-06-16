'use client'
import { CarbonScore } from '@/types'
import { gradeColor, gradeBg } from '@/lib/utils'

interface Props {
  score: CarbonScore
}

export function CarbonScoreCard({ score }: Props) {
  const maxTons = 20
  const percentage = Math.min(100, (score.total_tons / maxTons) * 100)
  const circumference = 2 * Math.PI * 54
  const strokeDash = circumference - (percentage / 100) * circumference

  const gradeColors: Record<string, string> = {
    A: '#10b981', B: '#22c55e', C: '#eab308', D: '#f97316', F: '#ef4444'
  }
  const color = gradeColors[score.grade] || '#10b981'

  return (
    <div className="glass rounded-xl p-6 glow flex flex-col items-center">
      <h3 className="text-sm text-gray-400 uppercase tracking-wide mb-4">Carbon Score</h3>
      <div className="relative w-36 h-36">
        <svg className="w-full h-full -rotate-90" viewBox="0 0 120 120">
          <circle cx="60" cy="60" r="54" fill="none" stroke="#1a2e1a" strokeWidth="10" />
          <circle
            cx="60" cy="60" r="54"
            fill="none"
            stroke={color}
            strokeWidth="10"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDash}
            className="transition-all duration-1000"
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-3xl font-bold text-white">{score.total_tons.toFixed(1)}</span>
          <span className="text-xs text-gray-400">tons CO₂e/yr</span>
        </div>
      </div>
      <div className={`mt-4 px-4 py-1.5 rounded-full border text-2xl font-bold ${gradeBg(score.grade)}`}>
        <span className={gradeColor(score.grade)}>{score.grade}</span>
      </div>
      <p className="text-xs text-gray-500 mt-2">Top {100 - score.percentile}% globally</p>
      <div className="w-full mt-4 grid grid-cols-2 gap-2 text-xs">
        <div className="bg-gray-900/50 rounded p-2">
          <span className="text-gray-500">vs Global avg</span>
          <div className="text-white font-medium">{score.benchmarks.global_avg}t avg</div>
        </div>
        <div className="bg-gray-900/50 rounded p-2">
          <span className="text-gray-500">2030 Target</span>
          <div className="text-emerald-400 font-medium">{score.benchmarks.target_2030}t</div>
        </div>
      </div>
    </div>
  )
}
