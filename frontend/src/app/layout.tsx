import type { Metadata } from 'next'
import './globals.css'

export const metadata: Metadata = {
  title: 'EcoTwin AI - Your Personal Carbon Intelligence Platform',
  description: 'Understand and reduce your carbon footprint with AI-powered insights, personalized coaching, and real-time impact simulation.',
}

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#0a0f0d] text-white antialiased">
        {children}
      </body>
    </html>
  )
}
