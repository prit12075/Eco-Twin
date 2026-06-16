import Link from 'next/link'
import { Leaf, Zap, MessageCircle, Map, Users, Sparkles, ArrowRight, TrendingDown, Globe, Award } from 'lucide-react'

const features = [
  { icon: Zap, title: 'Carbon Snapshot', desc: 'Calculate your precise carbon footprint in 5 minutes with our science-backed assessment', color: 'text-yellow-400' },
  { icon: TrendingDown, title: 'Impact Simulator', desc: 'See exactly how lifestyle changes reduce your emissions in real-time', color: 'text-blue-400' },
  { icon: MessageCircle, title: 'AI Coach', desc: 'Get personalized advice from your AI sustainability coach powered by Claude', color: 'text-purple-400' },
  { icon: Map, title: 'Action Roadmap', desc: 'Follow a personalized 30/90/365-day plan to hit your carbon goals', color: 'text-emerald-400' },
  { icon: Users, title: 'Community', desc: 'Join city challenges and see how you rank against other eco-warriors', color: 'text-pink-400' },
  { icon: Sparkles, title: 'Impact Stories', desc: 'See your progress visualized in beautiful, shareable impact narratives', color: 'text-cyan-400' },
]

const stats = [
  { value: '12,450', label: 'Active users' },
  { value: '48,200t', label: 'CO₂ avoided' },
  { value: '2.3M', label: 'Trees equivalent' },
  { value: '94%', label: 'User satisfaction' },
]

export default function Home() {
  return (
    <div className="min-h-screen bg-[#0a0f0d]">
      {/* Nav */}
      <nav className="border-b border-emerald-900/40 px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 bg-emerald-600 rounded-lg flex items-center justify-center">
            <Leaf className="w-5 h-5 text-white" />
          </div>
          <span className="font-bold text-xl" style={{background:'linear-gradient(135deg,#10b981,#14b8a6)',WebkitBackgroundClip:'text',WebkitTextFillColor:'transparent'}}>EcoTwin</span>
        </div>
        <div className="flex items-center gap-4">
          <Link href="/dashboard" className="text-gray-400 hover:text-white text-sm transition-colors">Dashboard</Link>
          <Link href="/onboarding" className="bg-emerald-600 hover:bg-emerald-500 text-white px-4 py-2 rounded-lg text-sm font-medium transition-colors">
            Get Started Free
          </Link>
        </div>
      </nav>

      {/* Hero */}
      <div className="relative overflow-hidden">
        <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_top,rgba(16,185,129,0.15),transparent_60%)]" />
        <div className="absolute top-20 left-1/4 w-72 h-72 bg-emerald-600/10 rounded-full blur-3xl" />
        <div className="absolute top-40 right-1/4 w-96 h-96 bg-teal-600/10 rounded-full blur-3xl" />
        <div className="relative max-w-6xl mx-auto px-6 py-24 text-center">
          <div className="inline-flex items-center gap-2 bg-emerald-900/30 border border-emerald-700/50 rounded-full px-4 py-1.5 text-sm text-emerald-400 mb-8">
            <span className="w-2 h-2 bg-emerald-400 rounded-full animate-pulse" />
            AI-powered climate intelligence
          </div>
          <h1 className="text-6xl md:text-7xl font-bold text-white mb-6 leading-tight">
            Meet Your{' '}
            <span style={{background:'linear-gradient(135deg,#10b981,#14b8a6,#06b6d4)',WebkitBackgroundClip:'text',WebkitTextFillColor:'transparent'}}>
              EcoTwin
            </span>
          </h1>
          <p className="text-xl text-gray-400 mb-10 max-w-2xl mx-auto leading-relaxed">
            Your personal AI sustainability coach. Understand your carbon footprint, simulate lifestyle changes,
            and follow a personalized roadmap to a net-zero future.
          </p>
          <div className="flex items-center justify-center gap-4">
            <Link href="/onboarding" className="bg-emerald-600 hover:bg-emerald-500 text-white px-8 py-4 rounded-xl text-lg font-medium transition-all hover:shadow-[0_0_30px_rgba(16,185,129,0.3)] flex items-center gap-2">
              Calculate My Footprint <ArrowRight className="w-5 h-5" />
            </Link>
            <Link href="/dashboard" className="border border-emerald-700 text-emerald-400 hover:bg-emerald-900/30 px-8 py-4 rounded-xl text-lg font-medium transition-colors">
              View Demo
            </Link>
          </div>
        </div>
      </div>

      {/* Stats */}
      <div className="max-w-6xl mx-auto px-6 py-12">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {stats.map(({ value, label }) => (
            <div key={label} className="bg-emerald-900/10 border border-emerald-900/40 rounded-xl p-6 text-center">
              <div className="text-3xl font-bold text-emerald-400 mb-1">{value}</div>
              <div className="text-sm text-gray-500">{label}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Features */}
      <div className="max-w-6xl mx-auto px-6 py-16">
        <h2 className="text-4xl font-bold text-white text-center mb-4">Everything you need to go green</h2>
        <p className="text-gray-400 text-center mb-12">Science-backed tools powered by AI</p>
        <div className="grid md:grid-cols-3 gap-6">
          {features.map(({ icon: Icon, title, desc, color }) => (
            <div key={title} className="bg-emerald-900/10 border border-emerald-900/30 rounded-xl p-6 hover:border-emerald-700/50 transition-colors group">
              <Icon className={`w-8 h-8 ${color} mb-4 group-hover:scale-110 transition-transform`} />
              <h3 className="text-lg font-semibold text-white mb-2">{title}</h3>
              <p className="text-gray-400 text-sm leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* How it works */}
      <div className="max-w-6xl mx-auto px-6 py-16">
        <h2 className="text-4xl font-bold text-white text-center mb-12">How it works</h2>
        <div className="grid md:grid-cols-3 gap-8">
          {[
            { step: '01', title: 'Take the Snapshot', desc: 'Answer 15 questions about your transport, diet, energy, and shopping habits. Takes under 5 minutes.' },
            { step: '02', title: 'Get Your Score', desc: 'Receive your personalized carbon score with breakdown by category and comparison to global benchmarks.' },
            { step: '03', title: 'Reduce with AI', desc: 'Your EcoTwin AI coach creates a personalized plan and guides you to a sustainable lifestyle.' },
          ].map(({ step, title, desc }) => (
            <div key={step} className="text-center">
              <div className="w-16 h-16 bg-emerald-900/40 border border-emerald-700 rounded-2xl flex items-center justify-center mx-auto mb-4">
                <span className="text-2xl font-bold text-emerald-400">{step}</span>
              </div>
              <h3 className="text-xl font-semibold text-white mb-3">{title}</h3>
              <p className="text-gray-400 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </div>

      {/* CTA */}
      <div className="max-w-4xl mx-auto px-6 py-20 text-center">
        <div className="bg-gradient-to-br from-emerald-900/40 to-teal-900/20 border border-emerald-700/40 rounded-2xl p-12">
          <Globe className="w-12 h-12 text-emerald-400 mx-auto mb-6" />
          <h2 className="text-4xl font-bold text-white mb-4">The planet needs you. We&apos;ll help.</h2>
          <p className="text-gray-400 mb-8">Join thousands already reducing their impact with EcoTwin AI.</p>
          <Link href="/onboarding" className="inline-flex items-center gap-2 bg-emerald-600 hover:bg-emerald-500 text-white px-8 py-4 rounded-xl text-lg font-medium transition-all">
            Start for Free <ArrowRight className="w-5 h-5" />
          </Link>
        </div>
      </div>

      <footer className="border-t border-emerald-900/30 py-8 text-center text-gray-600 text-sm">
        © 2024 EcoTwin AI. Built with science, powered by AI. 🌍
      </footer>
    </div>
  )
}
