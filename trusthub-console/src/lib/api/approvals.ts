import { apiClient } from "../api-client";
import type { Approval, DecisionEntry, GuardedComputer } from "../types/approvals";

export const DECISIONS_EXPORT = "/api/gateway/console/aarts/decisions/export";

export const approvalsApi = {
  list: () =>
    apiClient.get<{ waiting: Approval[]; answered: Approval[] }>("/console/aarts/approvals", { limit: 20 }),
  answer: (id: string, person: string, approve: boolean) =>
    apiClient.post<Approval>(`/console/aarts/approvals/${encodeURIComponent(id)}`, { person, approve }),
  decisions: (before?: number) =>
    apiClient.get<{ entries: DecisionEntry[] }>("/console/aarts/decisions", { limit: 25, before }),
  guards: () => apiClient.get<{ guards: GuardedComputer[] }>("/console/aarts/guards"),
  agree: (agent: string, person: string, seen: string) =>
    apiClient.post(`/console/aarts/guards/${encodeURIComponent(agent)}/agree`, { person, seen }),
  receipt: () => apiClient.get<{ n: number }>("/console/aarts/decisions/receipt"),
};
