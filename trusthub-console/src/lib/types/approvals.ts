export interface Approval {
  approval_id: string;
  agent: string;
  action: string;
  resource: string;
  details: string;
  rule: string;
  needed: number;
  state: "waiting" | "approved" | "refused" | "used" | "expired";
  votes: { person: string; approve: boolean; at: number; this_key: boolean }[];
  asked_at: number;
  expires_at: number;
  facts?: Record<string, string>;
  outside?: string[] | null;
  first_time?: boolean | null;
  tool_text?: string;
}

export interface GuardedComputer {
  agent: string;
  reported_at: number;
  silent: boolean;
  code: string; // names exactly this report, so nobody agrees with a newer one unseen
  things: Record<string, string>;
  changes: string[];
}

export interface DecisionEntry {
  n: number;
  at: string;
  kind: string;
  facts: Record<string, unknown>;
  hash: string;
}
