const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:5000';

export interface DashboardStats {
  total_claims: number;
  approved: number;
  rejected: number;
  open_tickets: number;
  recent_policies: number;
}

export interface Claim {
  id: string;
  patient_id?: string;
  patient_name?: string;
  procedure_code?: string;
  description?: string;
  dose?: number;
  units?: number;
  date_of_service?: string;
  diagnosis?: string;
  status?: string;
  decision?: string;
  reasoning?: string;
  confidence?: string | number;
  created_at?: string;
  processed_at?: string;
}

export interface PolicyUpdate {
  id: number;
  policy_code: string;
  change_description: string;
  impact: string;
  effective_date?: string;
  detected_at?: string;
}

export interface EscalationTicket {
  id: string;
  claim_id: string;
  patient_id: string;
  issue: string;
  priority: string;
  status: string;
  created_at: string;
  resolved_at?: string;
}

export interface WorkflowMessage {
  agent: string;
  message: string;
  status: string;
  ts: string;
}

export interface WorkflowStatusResponse {
  messages: WorkflowMessage[];
  status: string;
  current_step: string;
  error?: string;
}

export interface LangSmithStatus {
  enabled: boolean;
  project: string;
  api_key_set: boolean;
}

export interface LangSmithMetrics {
  total_runs: number;
  validation_runs: number;
  approved: number;
  rejected: number;
  accuracy: number;
}

export async function fetchStats(): Promise<DashboardStats> {
  const res = await fetch(`${API_BASE_URL}/api/stats`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Failed to fetch dashboard stats');
  return res.json();
}

export async function fetchClaims(): Promise<Claim[]> {
  const res = await fetch(`${API_BASE_URL}/api/claims`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Failed to fetch claims');
  return res.json();
}

export async function fetchPolicyUpdates(): Promise<PolicyUpdate[]> {
  const res = await fetch(`${API_BASE_URL}/api/policy-updates`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Failed to fetch policy updates');
  return res.json();
}

export async function fetchTickets(): Promise<EscalationTicket[]> {
  const res = await fetch(`${API_BASE_URL}/api/tickets`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Failed to fetch tickets');
  return res.json();
}

export async function uploadClaimFile(file: File): Promise<{ batch_id: string; claims: number; message: string }> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE_URL}/api/upload`, {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: 'Upload failed' }));
    throw new Error(errorData.detail || 'Failed to upload claim file');
  }

  return res.json();
}

export async function fetchWorkflows(): Promise<Array<{ id: string; claim_id: string; status: string; current_step: string; start_time: string }>> {
  const res = await fetch(`${API_BASE_URL}/api/workflows`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Failed to fetch workflows');
  return res.json();
}

export async function fetchWorkflowMessages(workflowId: string): Promise<WorkflowStatusResponse> {
  const res = await fetch(`${API_BASE_URL}/api/workflow/${workflowId}/messages`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Failed to fetch workflow state');
  return res.json();
}

export async function sendVoiceResponse(workflowId: string, response: 'YES' | 'NO'): Promise<void> {
  const res = await fetch(`${API_BASE_URL}/api/workflow/${workflowId}/voice-response`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ response }),
  });
  if (!res.ok) throw new Error('Failed to submit voice response');
}

export async function fetchLangSmithStatus(): Promise<LangSmithStatus> {
  const res = await fetch(`${API_BASE_URL}/api/langsmith/status`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Failed to fetch LangSmith status');
  return res.json();
}

export async function fetchLangSmithMetrics(): Promise<LangSmithMetrics> {
  const res = await fetch(`${API_BASE_URL}/api/langsmith/metrics`, { cache: 'no-store' });
  if (!res.ok) throw new Error('Failed to fetch LangSmith metrics');
  return res.json();
}
