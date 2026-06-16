import { cn } from '@/lib/utils'

interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: 'default' | 'success' | 'warning' | 'danger' | 'info'
}

export function Badge({ className, variant = 'default', children, ...props }: BadgeProps) {
  const variants = {
    default: 'bg-emerald-900/40 text-emerald-400 border-emerald-700',
    success: 'bg-green-900/40 text-green-400 border-green-700',
    warning: 'bg-yellow-900/40 text-yellow-400 border-yellow-700',
    danger: 'bg-red-900/40 text-red-400 border-red-700',
    info: 'bg-blue-900/40 text-blue-400 border-blue-700',
  }
  return (
    <span className={cn('inline-flex items-center px-2 py-0.5 rounded text-xs font-medium border', variants[variant], className)} {...props}>
      {children}
    </span>
  )
}
