'use client'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts'

interface Props {
  userScore: number
  benchmarks: Record<string, number>
}

export function BenchmarkComparison({ userScore, benchmarks }: Props) {
  const data = [
    { name: 'You', value: userScore, fill: '#10b981' },
    { name: 'UK', value: benchmarks.uk_avg, fill: '#3b82f6' },
    { name: 'EU', value: benchmarks.eu_avg, fill: '#8b5cf6' },
    { name: 'Global', value: benchmarks.global_avg, fill: '#6b7280' },
    { name: 'US', value: benchmarks.us_avg, fill: '#f97316' },
    { name: 'Target', value: benchmarks.target_2030, fill: '#22d3ee' },
  ]

  return (
    <div className="glass rounded-xl p-6">
      <h3 className="text-sm text-gray-400 uppercase tracking-wide mb-4">Global Comparison (tons CO₂e/yr)</h3>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} margin={{ top: 5, right: 10, left: -20, bottom: 5 }}>
          <XAxis dataKey="name" tick={{ fill: '#9ca3af', fontSize: 12 }} axisLine={false} tickLine={false} />
          <YAxis tick={{ fill: '#9ca3af', fontSize: 11 }} axisLine={false} tickLine={false} />
          <Tooltip
            formatter={(v: number) => [`${v.toFixed(1)}t`, 'CO₂e']}
            contentStyle={{ background: '#0f1f14', border: '1px solid #065f46', borderRadius: '8px', color: '#fff' }}
          />
          <Bar dataKey="value" radius={[4, 4, 0, 0]}>
            {data.map((entry, i) => (
              <Cell key={i} fill={entry.fill} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
