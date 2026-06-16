import { cn } from '@/lib/utils'
import { InputHTMLAttributes, forwardRef } from 'react'

interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  label?: string
  error?: string
}

export const Input = forwardRef<HTMLInputElement, InputProps>(
  ({ className, label, error, ...props }, ref) => (
    <div className="w-full">
      {label && <label className="block text-sm text-gray-400 mb-1">{label}</label>}
      <input
        ref={ref}
        className={cn(
          'w-full bg-gray-900/50 border border-emerald-900 text-white rounded-lg px-3 py-2 text-sm',
          'focus:outline-none focus:border-emerald-500 focus:ring-1 focus:ring-emerald-500/30',
          'placeholder:text-gray-600 transition-colors',
          error && 'border-red-500',
          className
        )}
        {...props}
      />
      {error && <p className="text-red-400 text-xs mt-1">{error}</p>}
    </div>
  )
)
Input.displayName = 'Input'
