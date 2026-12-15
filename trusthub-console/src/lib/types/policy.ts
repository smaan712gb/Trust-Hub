export interface PolicyRule {
  name: string;
  subject: string;
  action: string;
  resource: string;
  effect: "allow" | "deny" | "audit_only" | "ask";
  priority: number;
  approvals?: number;
  over?: number;
  minutes?: number;
  after_outside?: boolean;
}

export interface Role {
  name: string;
  capabilities: string[];
}

export interface RoleBinding {
  role: string;
  subjects: string[];
}

export interface PolicyTestRequest {
  agent_did: string;
  action?: string;
  resource?: string;
}

export interface PolicyTestResult {
  effect: string;
  matched_rule: PolicyRule | null;
  reason: string;
}

export interface PolicyExport {
  version: string;
  default_effect: string;
  roles: Record<string, Role>;
  bindings: RoleBinding[];
  rules: PolicyRule[];
}

export interface AddRuleRequest {
  name: string;
  subject: string;
  action?: string;
  resource?: string;
  effect: string;
  priority?: number;
  approvals?: number;
  over?: number;
  minutes?: number;
  after_outside?: boolean;
}

export interface AddRoleRequest {
  name: string;
  capabilities: string[];
}

export interface AddBindingRequest {
  role: string;
  subjects: string[];
}
