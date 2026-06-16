import axios from 'axios'
import { UserProfile, CarbonScore, SimulationResult, ScenarioChanges } from '@/types'

const api = axios.create({
  baseURL: '/api',
  headers: { 'Content-Type': 'application/json' },
})

export const carbonApi = {
  calculate: async (profile: UserProfile): Promise<CarbonScore> => {
    const res = await api.post('/carbon/calculate', profile)
    return res.data
  },
  benchmarks: async () => {
    const res = await api.get('/carbon/benchmarks')
    return res.data
  },
}

export const simulatorApi = {
  simulate: async (profile: UserProfile, changes: ScenarioChanges): Promise<SimulationResult> => {
    const res = await api.post('/simulator/simulate', { profile, changes })
    return res.data
  },
}

export const coachApi = {
  chat: async (message: string, userContext: object = {}): Promise<string> => {
    const res = await api.post('/coach/chat', { message, user_context: userContext })
    return res.data.response
  },
}

export const roadmapApi = {
  generate: async (profile: UserProfile) => {
    const res = await api.post('/roadmap/generate', profile)
    return res.data
  },
}

export const communityApi = {
  leaderboard: async () => {
    const res = await api.get('/community/leaderboard')
    return res.data
  },
  challenges: async () => {
    const res = await api.get('/community/challenges')
    return res.data
  },
  trending: async () => {
    const res = await api.get('/community/trending')
    return res.data
  },
}
