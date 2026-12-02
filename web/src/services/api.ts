import type { BiReport, PredictResponse, SampleFlow } from '../types/ids'

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    const detail = await response.text()
    throw new Error(`API error ${response.status}: ${detail}`)
  }
  return response.json() as Promise<T>
}

export function fetchBiReport(): Promise<BiReport> {
  return requestJson<BiReport>('/api/bi-report')
}

export function fetchSamples(): Promise<SampleFlow[]> {
  return requestJson<SampleFlow[]>('/api/samples')
}

export function predictFlow(payload: {
  features: Record<string, string | number>
  supervised_threshold?: number
  autoencoder_threshold?: number
}): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
}
