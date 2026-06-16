'use client'
import { useState, useEffect } from 'react'
import { Navbar } from '@/components/layout/Navbar'
import { communityApi } from '@/lib/api'
import { Trophy, Users, TrendingUp, Zap } from 'lucide-react'

export default function CommunityPage() {
  const [leaderboard, setLeaderboard] = useState<any[]>([])
  const [challenges, setChallenges] = useState<any[]>([])
  const [trending, setTrending] = useState<any[]>([])

  useEffect(() => {
    communityApi.leaderboard().then(d => setLeaderboard(d.users)).catch(() => {})
    communityApi.challenges().then(d => setChallenges(d.challenges)).catch(() => {})
    communityApi.trending().then(d => setTrending(d.actions)).catch(() => {})
  }, [])

  const gradeColor: Record<string, string> = { A: 'text-emerald-400', B: 'text-green-400', C: 'text-yellow-400', D: 'text-orange-400', F: 'text-red-400' }

  return (
    <div className="min-h-screen bg-[#0a0f0d]">
      <Navbar />
      <div className="pt-16 max-w-6xl mx-auto px-4 py-8">
        <h1 className="text-3xl font-bold text-white mb-2">Community Intelligence</h1>
        <p className="text-gray-400 mb-8">See how your community is making an impact</p>

        <div className="grid lg:grid-cols-3 gap-6">
          {/* Leaderboard */}
          <div className="lg:col-span-2 bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-6">
            <div className="flex items-center gap-2 mb-6">
              <Trophy className="w-5 h-5 text-yellow-400" />
              <h2 className="text-lg font-semibold text-white">This Week&apos;s Leaderboard</h2>
            </div>
            <div className="space-y-2">
              {leaderboard.map((user: any) => (
                <div key={user.rank} className={`flex items-center gap-4 p-3 rounded-lg ${user.rank <= 3 ? 'bg-emerald-900/20 border border-emerald-800/30' : 'bg-gray-900/20'}`}>
                  <div className={`w-8 h-8 rounded-full flex items-center justify-center text-sm font-bold ${user.rank === 1 ? 'bg-yellow-500 text-black' : user.rank === 2 ? 'bg-gray-400 text-black' : user.rank === 3 ? 'bg-amber-600 text-black' : 'bg-gray-800 text-gray-400'}`}>
                    {user.rank}
                  </div>
                  <div className="flex-1">
                    <div className="text-sm font-medium text-white">{user.name}</div>
                    <div className="text-xs text-gray-500">{user.city}</div>
                  </div>
                  <div className="text-right">
                    <div className={`text-sm font-bold ${gradeColor[user.grade]}`}>{user.score}t</div>
                    <div className="text-xs text-emerald-500">-{user.reduction}%</div>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-4">
            {/* Challenges */}
            <div className="bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-5">
              <div className="flex items-center gap-2 mb-4">
                <Zap className="w-4 h-4 text-yellow-400" />
                <h2 className="text-sm font-semibold text-white">Active Challenges</h2>
              </div>
              <div className="space-y-4">
                {challenges.map((c: any) => (
                  <div key={c.id}>
                    <div className="flex justify-between items-start mb-1">
                      <div className="text-xs font-medium text-white">{c.title}</div>
                      <div className="text-xs text-gray-500">{c.days_left}d left</div>
                    </div>
                    <div className="w-full bg-gray-800 rounded-full h-1.5 mb-1">
                      <div className="bg-emerald-500 h-1.5 rounded-full" style={{ width: `${(c.participants / c.target) * 100}%` }} />
                    </div>
                    <div className="text-xs text-gray-500">{c.participants.toLocaleString()} / {c.target.toLocaleString()} participants · {c.co2_saved}t saved</div>
                  </div>
                ))}
              </div>
            </div>

            {/* Trending */}
            <div className="bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-5">
              <div className="flex items-center gap-2 mb-4">
                <TrendingUp className="w-4 h-4 text-emerald-400" />
                <h2 className="text-sm font-semibold text-white">Trending Actions</h2>
              </div>
              <div className="space-y-3">
                {trending.map((a: any, i: number) => (
                  <div key={i} className="flex items-center gap-3">
                    <div className="text-xs font-bold text-gray-600 w-4">{i + 1}</div>
                    <div className="flex-1">
                      <div className="text-xs text-white">{a.action}</div>
                      <div className="text-xs text-gray-600">{a.count} people · {a.co2_impact}t CO₂</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
