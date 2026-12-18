export interface HealthResponse {
  status: string;
}

export interface MockScoreResponse {
  title: string;
  bpm: number;
  time_signature: string;
  instrument: string;
  alphatex: string;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch('/api/health');
  if (!response.ok) {
    throw new Error(`Health check failed with status ${response.status}`);
  }
  return response.json() as Promise<HealthResponse>;
}

export async function fetchMockScore(): Promise<MockScoreResponse> {
  const response = await fetch('/api/mock-score');
  if (!response.ok) {
    throw new Error(`Failed to fetch mock score (HTTP ${response.status})`);
  }
  return response.json() as Promise<MockScoreResponse>;
}
