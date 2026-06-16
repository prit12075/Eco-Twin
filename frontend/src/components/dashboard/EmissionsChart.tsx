'use client'
import { PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend } from 'recharts'

interface Props {
  breakdown: Record<string, number>
}

const COLORS = {
  transport: '#ef4444',
  food: '#22c55e',
  energy: '#eab308',
  shopping: '#a855f7',
  travel: '#3b82f6',
}

export function EmissionsChart({ breakdown }: Props) {
  const data = Object.entries(breakdown).map(([key, value]) => ({
    name: key.charAt(0).toUpperCase() + key.slice(1),
    value,
    color: COLORS[key as keyof typeof COLORS] || '#6b7280',
  }))

  return (
    <div className="glass rounded-xl p-6">
      <h3 className="text-sm text-gray-400 uppercase tracking-wide mb-4">Emissions Breakdown</h3>
      <ResponsiveContainer width="100%" height={240}>
        <PieChart>
          <Pie data={data} cx="50%" cy="50%" innerRadius={60} outerRadius={90} paddingAngle={3} dataKey="value">
            {data.map((entry, i) => (
              <Cell key={i} fill={entry.color} />
            ))}
          </Pie>
          <Tooltip
            formatter={(value: number) => [`${value.toFixed(2)}t CO₂e`, '']}
            contentStyle={{ background: '#0f1f14', border: '1px solid #065f46', borderRadius: '8px', color: '#fff' }}
          />
          <Legend formatter={(value) => <span className="text-gray-300 text-xs">{value}</span>} />
        </PieChart>
      </ResponsiveContainer>
    </div>
  )
}
