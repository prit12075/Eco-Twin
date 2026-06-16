import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatTons(tons: number): string {
  return `${tons.toFixed(1)}t`
}

export function gradeColor(grade: string): string {
  const colors: Record<string, string> = {
    A: 'text-emerald-400',
    B: 'text-green-400',
    C: 'text-yellow-400',
    D: 'text-orange-400',
    F: 'text-red-400',
  }
  return colors[grade] || 'text-gray-400'
}

export function gradeBg(grade: string): string {
  const colors: Record<string, string> = {
    A: 'bg-emerald-900/40 border-emerald-600',
    B: 'bg-green-900/40 border-green-600',
    C: 'bg-yellow-900/40 border-yellow-600',
    D: 'bg-orange-900/40 border-orange-600',
    F: 'bg-red-900/40 border-red-600',
  }
  return colors[grade] || 'bg-gray-900/40 border-gray-600'
}
