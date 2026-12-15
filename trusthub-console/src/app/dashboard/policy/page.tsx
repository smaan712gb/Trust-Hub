"use client";

import { useState } from "react";
import Link from "next/link";
import { useRules, useAddRule, useDeleteRule } from "@/lib/hooks/use-policy";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Badge } from "@/components/ui/badge";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { TableSkeleton } from "@/components/shared/loading-skeleton";
import { EmptyState } from "@/components/shared/empty-state";
import { ALLOW_THE_REST, readOnlyRules } from "@/lib/policy-rules";

const EMPTY = { name: "", subject: "*", action: "*", resource: "*", effect: "allow", priority: 100, approvals: 1, over: 0, minutes: 60, after_outside: false };

export default function PolicyPage() {
  const { data, isLoading } = useRules();
  const addRule = useAddRule();
  const deleteRule = useDeleteRule();
  const [showForm, setShowForm] = useState(false);
  const [form, setForm] = useState(EMPTY);
  const [allowRest, setAllowRest] = useState(true);
  const [protect, setProtect] = useState({ resource: "", read: "read" });
  const isFirst = !isLoading && !data?.rules?.length;

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      // First, so that other work is not refused in between
      if (isFirst && form.effect !== "allow" && allowRest) await addRule.mutateAsync(ALLOW_THE_REST);
      const conditions = form.effect === "allow" ? { over: 0, after_outside: false } : {};
      await addRule.mutateAsync({ ...form, ...conditions, priority: Number(form.priority) });
    } catch {
      return; // the message is shown below the form
    }
    setShowForm(false);
    setForm(EMPTY);
  };

  const handleProtect = async (e: React.FormEvent) => {
    e.preventDefault();
    const [read, refuse, rest] = readOnlyRules(protect.resource.trim(), protect.read.trim());
    try {
      if (isFirst) await addRule.mutateAsync(rest);
      await addRule.mutateAsync(read);
      await addRule.mutateAsync(refuse);
    } catch {
      return;
    }
    setShowForm(false);
    setProtect({ resource: "", read: "read" });
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-3xl font-bold">Policy Engine</h1>
          <p className="text-muted-foreground mt-1">Which agent may do what, and on which resource. Every agent check follows these rules.</p>
        </div>
        <div className="flex gap-2">
          <Link href="/dashboard/policy/roles"><Button variant="outline">Roles</Button></Link>
          <Link href="/dashboard/policy/bindings"><Button variant="outline">Bindings</Button></Link>
          <Link href="/dashboard/policy/test"><Button variant="outline">Test</Button></Link>
          <Button onClick={() => { addRule.reset(); setShowForm(!showForm); }}>{showForm ? "Cancel" : "Add Rule"}</Button>
        </div>
      </div>

      {showForm && (
        <>
          <Card>
            <CardHeader><CardTitle className="text-lg">Make something read-only</CardTitle></CardHeader>
            <CardContent>
              <form onSubmit={handleProtect} className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
                <label className="text-sm">Resource to protect
                  <Input className="mt-1" placeholder="db:production*" value={protect.resource} onChange={(e) => setProtect({ ...protect, resource: e.target.value })} required />
                </label>
                <label className="text-sm">The action that stays allowed
                  <Input className="mt-1" value={protect.read} onChange={(e) => setProtect({ ...protect, read: e.target.value })} required />
                </label>
                <Button type="submit" disabled={addRule.isPending}>Make read-only</Button>
              </form>
              <p className="text-sm text-muted-foreground mt-3">
                Use the same names your software sends in its checks. A * stands for any text.
                {isFirst && " All other work stays allowed."}
              </p>
            </CardContent>
          </Card>
          <Card>
            <CardHeader><CardTitle className="text-lg">Add one rule</CardTitle></CardHeader>
            <CardContent>
              <form onSubmit={handleAdd} className="grid grid-cols-1 md:grid-cols-3 gap-3 items-end">
                <label className="text-sm">Name
                  <Input className="mt-1" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} required />
                </label>
                <label className="text-sm">Who (agent ID, role:name or *)
                  <Input className="mt-1" value={form.subject} onChange={(e) => setForm({ ...form, subject: e.target.value })} required />
                </label>
                <label className="text-sm">Action
                  <Input className="mt-1" value={form.action} onChange={(e) => setForm({ ...form, action: e.target.value })} required />
                </label>
                <label className="text-sm">Resource
                  <Input className="mt-1" value={form.resource} onChange={(e) => setForm({ ...form, resource: e.target.value })} required />
                </label>
                <label className="text-sm">Answer
                  <Select className="mt-1" value={form.effect} onChange={(e) => setForm({ ...form, effect: e.target.value })}>
                    <option value="allow">Allow</option>
                    <option value="deny">Refuse</option>
                    <option value="ask">Ask a person</option>
                  </Select>
                </label>
                {form.effect === "ask" && (
                  <label className="text-sm">How many people
                    <Select className="mt-1" value={form.approvals} onChange={(e) => setForm({ ...form, approvals: Number(e.target.value) })}>
                      <option value={1}>One</option>
                      <option value={2}>Two, each with their own key</option>
                    </Select>
                  </label>
                )}
                {form.effect !== "allow" && (
                  <>
                    <label className="text-sm">Only after this many times (0: always)
                      <Input className="mt-1" type="number" min={0} max={10000} value={form.over} onChange={(e) => setForm({ ...form, over: Number(e.target.value) })} />
                    </label>
                    {form.over > 0 && (
                      <label className="text-sm">Counted over the last minutes
                        <Input className="mt-1" type="number" min={1} max={1440} value={form.minutes} onChange={(e) => setForm({ ...form, minutes: Number(e.target.value) })} />
                      </label>
                    )}
                    <label className="flex items-center gap-2 text-sm">
                      <input type="checkbox" checked={form.after_outside} onChange={(e) => setForm({ ...form, after_outside: e.target.checked })} />
                      Only after the agent read text from outside, or if your software does not say
                    </label>
                  </>
                )}
                <label className="text-sm">Priority (the highest decides)
                  <Input className="mt-1" type="number" value={form.priority} onChange={(e) => setForm({ ...form, priority: Number(e.target.value) })} required />
                </label>
                <Button type="submit" disabled={addRule.isPending}>Add</Button>
              </form>
              {isFirst && form.effect !== "allow" && (
                <label className="flex items-center gap-2 text-sm mt-3">
                  <input type="checkbox" checked={allowRest} onChange={(e) => setAllowRest(e.target.checked)} />
                  Keep allowing everything else
                </label>
              )}
              {form.effect === "ask" && (
                <p className="text-sm text-muted-foreground mt-3">
                  Requests wait under Approvals. Give each agent a key of its own that can only check: a key that
                  asked cannot approve.
                </p>
              )}
              <p className="text-sm text-muted-foreground mt-3">
                {isFirst
                  ? "This is your first rule. Once you have rules, anything that no rule allows is refused, for every agent."
                  : "Anything that no rule allows is refused."}
              </p>
            </CardContent>
          </Card>
          {addRule.error && <p role="alert" className="text-destructive text-sm">{addRule.error.message}</p>}
        </>
      )}

      <Card>
        <CardHeader><CardTitle className="text-lg">Rules</CardTitle></CardHeader>
        <CardContent>
          {isLoading ? <TableSkeleton /> : !data?.rules?.length ? (
            <EmptyState title="No rules" description={
                data?.default_effect === "deny"
                  ? "All rules were deleted, so every agent check is refused. Add a rule that allows work."
                  : "Agents are not limited by rules yet. Add one to limit what they may do."
              } />
          ) : (
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border">
                  <th className="text-left py-3 px-2 font-medium text-muted-foreground">Name</th>
                  <th className="text-left py-3 px-2 font-medium text-muted-foreground">Subject</th>
                  <th className="text-left py-3 px-2 font-medium text-muted-foreground">Action</th>
                  <th className="text-left py-3 px-2 font-medium text-muted-foreground">Resource</th>
                  <th className="text-left py-3 px-2 font-medium text-muted-foreground">Effect</th>
                  <th className="text-left py-3 px-2 font-medium text-muted-foreground">Priority</th>
                  <th className="text-left py-3 px-2 font-medium text-muted-foreground">Actions</th>
                </tr>
              </thead>
              <tbody>
                {data.rules.map((rule) => (
                  <tr key={rule.name} className="border-b border-border hover:bg-muted/50">
                    <td className="py-3 px-2 font-medium">{rule.name}</td>
                    <td className="py-3 px-2 font-mono text-xs">{rule.subject}</td>
                    <td className="py-3 px-2">{rule.action}</td>
                    <td className="py-3 px-2">{rule.resource}</td>
                    <td className="py-3 px-2">
                      <Badge variant={rule.effect === "allow" ? "success" : rule.effect === "deny" ? "destructive" : "warning"}>
                        {rule.effect === "ask" ? `ASK ${rule.approvals === 2 ? "TWO PEOPLE" : "A PERSON"}` : rule.effect.toUpperCase()}
                      </Badge>
                      {(!!rule.over || rule.after_outside) && (
                        <p className="text-xs text-muted-foreground mt-1">
                          {!!rule.over && `after ${rule.over} in ${rule.minutes} minutes `}
                          {rule.after_outside && "after text from outside"}
                        </p>
                      )}
                    </td>
                    <td className="py-3 px-2">{rule.priority}</td>
                    <td className="py-3 px-2">
                      <Button variant="ghost" size="sm" onClick={() => deleteRule.mutate(rule.name)}>Delete</Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
