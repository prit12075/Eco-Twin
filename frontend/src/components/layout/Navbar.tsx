'use client'
import Link from 'next/link'
import { usePathname } from 'next/navigation'
import { Leaf, BarChart2, Zap, MessageCircle, Map, Users, Sparkles } from 'lucide-react'

const navItems = [
  { href: '/dashboard', label: 'Dashboard', icon: BarChart2 },
  { href: '/simulator', label: 'Simulator', icon: Zap },
  { href: '/coach', label: 'AI Coach', icon: MessageCircle },
  { href: '/roadmap', label: 'Roadmap', icon: Map },
  { href: '/community', label: 'Community', icon: Users },
  { href: '/impact', label: 'Impact', icon: Sparkles },
]

export function Navbar() {
  const pathname = usePathname()
  return (
    <nav className="fixed top-0 left-0 right-0 z-50 border-b border-emerald-900/50 bg-[#0a0f0d]/90 backdrop-blur-xl">
      <div className="max-w-7xl mx-auto px-4 flex items-center justify-between h-16">
        <Link href="/" className="flex items-center gap-2">
          <div className="w-8 h-8 bg-emerald-600 rounded-lg flex items-center justify-center">
            <Leaf className="w-5 h-5 text-white" />
          </div>
          <span className="font-bold text-lg gradient-text">EcoTwin</span>
        </Link>
        <div className="hidden md:flex items-center gap-1">
          {navItems.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              className={`flex items-center gap-1.5 px-3 py-2 rounded-lg text-sm transition-all ${
                pathname === href
                  ? 'bg-emerald-900/40 text-emerald-400 border border-emerald-700/50'
                  : 'text-gray-400 hover:text-white hover:bg-white/5'
              }`}
            >
              <Icon className="w-4 h-4" />
              {label}
            </Link>
          ))}
        </div>
        <Link href="/onboarding" className="bg-emerald-600 hover:bg-emerald-500 text-white px-4 py-2 rounded-lg text-sm font-medium transition-colors">
          Get Started
        </Link>
      </div>
    </nav>
  )
}
