'use client'
import { useState, useRef, useEffect } from 'react'
import { Navbar } from '@/components/layout/Navbar'
import { useEcoTwinStore } from '@/lib/store'
import { coachApi } from '@/lib/api'
import { Message } from '@/types'
import { Send, Leaf, Zap } from 'lucide-react'

const SUGGESTED_QUESTIONS = [
  "What contributes most to my footprint?",
  "Create my 30-day eco plan",
  "How can I reduce food emissions?",
  "What's the single biggest change I can make?",
  "How do I switch to renewable energy?",
  "Which is better: EV or public transport?",
]

const DAILY_CHALLENGE = "Today's Challenge: Walk or cycle instead of driving for trips under 2km. Save ~0.38kg CO₂!"

export default function CoachPage() {
  const { carbonScore, chatHistory, addMessage } = useEcoTwinStore()
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const bottomRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [chatHistory, isLoading])

  const sendMessage = async (text: string) => {
    if (!text.trim() || isLoading) return
    setInput('')
    const userMsg: Message = { id: Date.now().toString(), role: 'user', content: text, timestamp: new Date() }
    addMessage(userMsg)
    setIsLoading(true)
    try {
      const userContext = carbonScore ? { total_tons: carbonScore.total_tons, grade: carbonScore.grade, breakdown: carbonScore.breakdown } : {}
      const response = await coachApi.chat(text, userContext)
      addMessage({ id: (Date.now() + 1).toString(), role: 'assistant', content: response, timestamp: new Date() })
    } catch {
      addMessage({ id: (Date.now() + 1).toString(), role: 'assistant', content: "I'm having trouble connecting right now. Please make sure the backend is running and your API key is configured. In the meantime: the top 3 actions are switching to plant-based food, using renewable energy, and reducing flights.", timestamp: new Date() })
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-[#0a0f0d] flex flex-col">
      <Navbar />
      <div className="pt-16 flex flex-1 max-w-6xl mx-auto w-full">
        {/* Sidebar */}
        <div className="hidden md:flex flex-col w-72 border-r border-emerald-900/30 p-4 gap-4">
          {/* Daily Challenge */}
          <div className="bg-emerald-900/20 border border-emerald-800/40 rounded-xl p-4">
            <div className="flex items-center gap-2 text-emerald-400 text-xs font-medium mb-2">
              <Zap className="w-3.5 h-3.5" /> DAILY CHALLENGE
            </div>
            <p className="text-sm text-gray-300">{DAILY_CHALLENGE}</p>
          </div>
          {/* Suggested */}
          <div>
            <div className="text-xs text-gray-500 uppercase tracking-wide mb-3">Suggested Questions</div>
            <div className="space-y-2">
              {SUGGESTED_QUESTIONS.map(q => (
                <button key={q} onClick={() => sendMessage(q)} className="w-full text-left text-sm text-gray-400 hover:text-white hover:bg-emerald-900/20 px-3 py-2 rounded-lg transition-all border border-transparent hover:border-emerald-900/40">
                  {q}
                </button>
              ))}
            </div>
          </div>
          {/* Score summary */}
          {carbonScore && (
            <div className="bg-gray-900/50 rounded-xl p-4 mt-auto">
              <div className="text-xs text-gray-500 mb-2">Your Carbon Score</div>
              <div className="text-2xl font-bold text-white">{carbonScore.total_tons}t</div>
              <div className="text-sm text-emerald-400">Grade: {carbonScore.grade}</div>
            </div>
          )}
        </div>

        {/* Chat area */}
        <div className="flex-1 flex flex-col">
          <div className="flex-1 overflow-y-auto p-6 space-y-4">
            {chatHistory.length === 0 && (
              <div className="flex flex-col items-center justify-center h-full text-center py-20">
                <div className="w-16 h-16 bg-emerald-900/40 border border-emerald-700 rounded-2xl flex items-center justify-center mb-4">
                  <Leaf className="w-8 h-8 text-emerald-400" />
                </div>
                <h2 className="text-xl font-semibold text-white mb-2">EcoTwin AI Coach</h2>
                <p className="text-gray-400 max-w-md">I&apos;m your personal sustainability coach, powered by Claude AI. Ask me anything about reducing your carbon footprint, or try one of the suggested questions.</p>
              </div>
            )}
            {chatHistory.map((msg) => (
              <div key={msg.id} className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                {msg.role === 'assistant' && (
                  <div className="w-7 h-7 bg-emerald-700 rounded-full flex items-center justify-center flex-shrink-0 mt-1 mr-2">
                    <Leaf className="w-4 h-4 text-white" />
                  </div>
                )}
                <div className={`max-w-lg rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                  msg.role === 'user'
                    ? 'bg-emerald-600 text-white rounded-br-sm'
                    : 'bg-gray-800/80 text-gray-100 rounded-bl-sm border border-emerald-900/30'
                }`}>
                  {msg.content}
                </div>
              </div>
            ))}
            {isLoading && (
              <div className="flex justify-start">
                <div className="w-7 h-7 bg-emerald-700 rounded-full flex items-center justify-center flex-shrink-0 mt-1 mr-2">
                  <Leaf className="w-4 h-4 text-white" />
                </div>
                <div className="bg-gray-800/80 border border-emerald-900/30 rounded-2xl rounded-bl-sm px-4 py-3 flex items-center gap-1">
                  <span className="w-2 h-2 bg-emerald-400 rounded-full animate-bounce" style={{ animationDelay: '0ms' }} />
                  <span className="w-2 h-2 bg-emerald-400 rounded-full animate-bounce" style={{ animationDelay: '150ms' }} />
                  <span className="w-2 h-2 bg-emerald-400 rounded-full animate-bounce" style={{ animationDelay: '300ms' }} />
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>

          {/* Input */}
          <div className="border-t border-emerald-900/30 p-4">
            <form onSubmit={e => { e.preventDefault(); sendMessage(input) }} className="flex gap-3">
              <input
                value={input}
                onChange={e => setInput(e.target.value)}
                placeholder="Ask your EcoTwin coach anything..."
                className="flex-1 bg-gray-900/50 border border-emerald-900 text-white rounded-xl px-4 py-3 text-sm focus:outline-none focus:border-emerald-500 placeholder:text-gray-600"
              />
              <button type="submit" disabled={isLoading || !input.trim()} className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white rounded-xl px-4 py-3 transition-colors">
                <Send className="w-4 h-4" />
              </button>
            </form>
          </div>
        </div>
      </div>
    </div>
  )
}
