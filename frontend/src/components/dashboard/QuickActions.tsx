'use client'
import Link from 'next/link'
import { Zap, MessageCircle, Map, TrendingDown } from 'lucide-react'

const actions = [
  { icon: Zap, label: 'Simulate Changes', href: '/simulator', desc: 'See impact of lifestyle changes', color: 'text-yellow-400' },
  { icon: MessageCircle, label: 'Ask AI Coach', href: '/coach', desc: 'Get personalized advice', color: 'text-blue-400' },
  { icon: Map, label: 'View Roadmap', href: '/roadmap', desc: 'Your reduction plan', color: 'text-purple-400' },
  { icon: TrendingDown, label: 'Track Impact', href: '/impact', desc: 'See your progress story', color: 'text-emerald-400' },
]

export function QuickActions() {
  return (
    <div className="glass rounded-xl p-6">
      <h3 className="text-sm text-gray-400 uppercase tracking-wide mb-4">Quick Actions</h3>
      <div className="grid grid-cols-2 gap-3">
        {actions.map(({ icon: Icon, label, href, desc, color }) => (
          <Link key={href} href={href} className="glass glass-hover rounded-lg p-3 transition-all">
            <Icon className={`w-5 h-5 ${color} mb-2`} />
            <div className="text-sm font-medium text-white">{label}</div>
            <div className="text-xs text-gray-500">{desc}</div>
          </Link>
        ))}
      </div>
    </div>
  )
}
