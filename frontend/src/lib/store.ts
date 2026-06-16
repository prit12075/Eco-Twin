import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import { UserProfile, CarbonScore, ScenarioChanges, Message } from '@/types'

interface EcoTwinStore {
  userProfile: UserProfile | null
  carbonScore: CarbonScore | null
  scenarios: ScenarioChanges
  roadmapProgress: Record<string, boolean>
  chatHistory: Message[]
  setUserProfile: (profile: UserProfile) => void
  setCarbonScore: (score: CarbonScore) => void
  toggleScenario: (key: keyof ScenarioChanges) => void
  toggleMilestone: (id: string) => void
  addMessage: (msg: Message) => void
  clearChat: () => void
}

const defaultScenarios: ScenarioChanges = {
  vegetarian_diet: false,
  buy_ev: false,
  install_solar: false,
  public_transport_3x: false,
  reduce_flights_50: false,
  led_bulbs: false,
  reduce_fast_fashion: false,
}

export const useEcoTwinStore = create<EcoTwinStore>()(
  persist(
    (set) => ({
      userProfile: null,
      carbonScore: null,
      scenarios: defaultScenarios,
      roadmapProgress: {},
      chatHistory: [],
      setUserProfile: (profile) => set({ userProfile: profile }),
      setCarbonScore: (score) => set({ carbonScore: score }),
      toggleScenario: (key) =>
        set((state) => ({
          scenarios: { ...state.scenarios, [key]: !state.scenarios[key] },
        })),
      toggleMilestone: (id) =>
        set((state) => ({
          roadmapProgress: {
            ...state.roadmapProgress,
            [id]: !state.roadmapProgress[id],
          },
        })),
      addMessage: (msg) =>
        set((state) => ({ chatHistory: [...state.chatHistory, msg] })),
      clearChat: () => set({ chatHistory: [] }),
    }),
    { name: 'ecotwin-store' }
  )
)
