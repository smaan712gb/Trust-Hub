"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useAgree, useAnswer, useApprovals, useDecisions, useGuards } from "@/lib/hooks/use-approvals";
import { approvalsApi, DECISIONS_EXPORT } from "@/lib/api/approvals";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { TableSkeleton } from "@/components/shared/loading-skeleton";
import { EmptyState } from "@/components/shared/empty-state";
import { formatDate, visible } from "@/lib/utils/format";
import type { Approval, DecisionEntry } from "@/lib/types/approvals";

const NAME = "trusthub:person";
const time = (seconds: number) => formatDate(new Date(seconds * 1000).toISOString());

/** The gateway's own words, without "API 409: {...}" around them. */
const plain = (message: string) => {
  try {
    return String(JSON.parse(message.slice(message.indexOf("{"))).detail);
  } catch {
    return message;
  }
};

const describe = ({ facts }: DecisionEntry) =>
  facts.resource
    ? `${facts.agent}: ${facts.action} on ${facts.resource}`
    : String(facts.agent ?? facts.name ?? (facts.rule as { name?: string })?.name ?? facts.mode ?? "");

/** What a person should see before the details: a reader in a hurry stops early. */
function Facts({ a }: { a: Approval }) {
  const facts = Object.entries(a.facts ?? {});
  const warnings = facts.filter(([name]) => name.startsWith("WARNING"));
  const rest = facts.filter(([name]) => !name.startsWith("WARNING"));
  return (
    <div className="text-sm space-y-1">
      {warnings.map(([name, what]) => (
        <p key={name} className="text-destructive font-medium break-all">{visible(what)}</p>
      ))}
      {!!a.outside?.length && (
        <p className="text-warning break-all">
          Before this, the agent read text that somebody outside could have written: {visible(a.outside.join(", "))}
        </p>
      )}
      {a.first_time && <p className="text-warning">This agent was never allowed exactly this before.</p>}
      {rest.map(([name, what]) => (
        <p key={name} className="text-muted-foreground break-all">{visible(name)}: {visible(what)}</p>
      ))}
      {a.tool_text && (
        <div>
          <p className="text-warning">This tool is not the one that was used before. All that it says about itself:</p>
          <pre className="text-xs bg-muted rounded p-3 whitespace-pre-wrap break-all max-h-64 overflow-y-auto">{visible(a.tool_text)}</pre>
        </div>
      )}
    </div>
  );
}

export default function ApprovalsPage() {
  const guards = useGuards();
  const agree = useAgree();
  const approvals = useApprovals();
  const answer = useAnswer();
  const [before, setBefore] = useState<number>();
  const decisions = useDecisions(before);
  const [person, setPerson] = useState("");
  const [problem, setProblem] = useState("");

  useEffect(() => setPerson(localStorage.getItem(NAME) ?? ""), []);

  const reply = (id: string, approve: boolean) => {
    localStorage.setItem(NAME, person.trim());
    answer.mutate({ id, person, approve });
  };

  const saveReceipt = async () => {
    setProblem("");
    try {
      const receipt = await approvalsApi.receipt();
      const url = URL.createObjectURL(new Blob([JSON.stringify(receipt)], { type: "application/json" }));
      Object.assign(document.createElement("a"), { href: url, download: `trusthub-receipt-${receipt.n}.json` }).click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setProblem(plain((e as Error).message));
    }
  };

  const computers = guards.data?.guards ?? [];
  const waiting = approvals.data?.waiting ?? [];
  const entries = decisions.data?.entries ?? [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold">Approvals</h1>
        <p className="text-muted-foreground mt-1">
          Actions that wait for a person. Choose which ones under{" "}
          <Link className="underline" href="/dashboard/policy">Policy</Link>, with the answer &quot;Ask a person&quot;.
        </p>
      </div>

      <Card>
        <CardHeader><CardTitle className="text-lg">Waiting for you ({waiting.length})</CardTitle></CardHeader>
        <CardContent>
          {approvals.isLoading ? <TableSkeleton /> : approvals.error ? (
            <p role="alert" className="text-destructive text-sm">{plain(approvals.error.message)}</p>
          ) : !waiting.length ? (
            <EmptyState title="Nothing is waiting" description="Requests appear here as soon as an agent asks." />
          ) : (
            <div className="space-y-4">
              <label className="text-sm block max-w-xs">Your name, kept in the record
                <Input className="mt-1" value={person} maxLength={100} onChange={(e) => setPerson(e.target.value)} />
              </label>
              {waiting.map((a) => (
                <div key={a.approval_id} className="border border-border rounded-md p-4 space-y-3">
                  <p>
                    <span className="font-semibold">{visible(a.action)}</span> on{" "}
                    <span className="font-semibold break-all">{visible(a.resource)}</span>
                  </p>
                  <Facts a={a} />
                  {a.details
                    ? <pre className="text-xs bg-muted rounded p-3 whitespace-pre-wrap break-all max-h-64 overflow-y-auto">{visible(a.details)}</pre>
                    : <p className="text-sm text-warning">The agent gave no details. You only see what is written above.</p>}
                  <p className="text-xs text-muted-foreground break-all">
                    Asked by {a.agent} at {time(a.asked_at)}. Rule: {a.rule}. Expires {time(a.expires_at)}.
                    {a.needed === 2 && ` Needs two people. ${a.votes.length ? `Approved so far by ${a.votes[0].person}.` : ""}`}
                  </p>
                  <div className="flex gap-2">
                    <Button size="sm" disabled={answer.isPending || !person.trim() || a.votes.some((v) => v.this_key)} onClick={() => reply(a.approval_id, true)}>
                      Approve once
                    </Button>
                    <Button size="sm" variant="outline" disabled={answer.isPending || !person.trim()} onClick={() => reply(a.approval_id, false)}>
                      Refuse
                    </Button>
                  </div>
                </div>
              ))}
            </div>
          )}
          {answer.error && <p role="alert" className="text-destructive text-sm mt-3">{plain(answer.error.message)}</p>}
        </CardContent>
      </Card>

      {!!computers.length && (
        <Card>
          <CardHeader><CardTitle className="text-lg">Guarded computers</CardTitle></CardHeader>
          <CardContent className="space-y-4">
            {computers.map((c) => (
              <div key={c.agent} className="border border-border rounded-md p-4 space-y-2 text-sm">
                <div className="break-all">
                  <span className="font-semibold">{visible(c.agent)}</span>{" "}
                  <Badge variant={c.silent || c.changes.length ? "destructive" : "success"}>
                    {c.silent ? "stopped reporting" : c.changes.length ? "changed" : "as agreed"}
                  </Badge>
                </div>
                {!!c.changes.length && (
                  <>
                    <ul className="list-disc pl-5 break-all">{c.changes.map((x) => <li key={x}>{visible(x)}</li>)}</ul>
                    <Button size="sm" variant="outline" disabled={agree.isPending || !person.trim()}
                      onClick={() => agree.mutate({ agent: c.agent, person, seen: c.code })}>
                      I checked this, it is fine
                    </Button>
                    {!person.trim() && (
                      <Input className="max-w-xs" placeholder="Your name, kept in the record" maxLength={100}
                        onBlur={(e) => setPerson(e.target.value)} />
                    )}
                  </>
                )}
                <p className="text-xs text-muted-foreground">Last report {time(c.reported_at)}.</p>
              </div>
            ))}
            {agree.error && <p role="alert" className="text-destructive text-sm">{plain(agree.error.message)}</p>}
          </CardContent>
        </Card>
      )}

      {!!approvals.data?.answered.length && (
        <Card>
          <CardHeader><CardTitle className="text-lg">Latest answers</CardTitle></CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-border text-left text-muted-foreground">
                  <th className="py-3 px-2 font-medium">Asked</th>
                  <th className="py-3 px-2 font-medium">Request</th>
                  <th className="py-3 px-2 font-medium">Result</th>
                  <th className="py-3 px-2 font-medium">By</th>
                </tr>
              </thead>
              <tbody>
                {approvals.data.answered.map((a) => (
                  <tr key={a.approval_id} className="border-b border-border">
                    <td className="py-3 px-2 text-xs text-muted-foreground whitespace-nowrap">{time(a.asked_at)}</td>
                    <td className="py-3 px-2 break-all">{a.action} on {a.resource}</td>
                    <td className="py-3 px-2">
                      <Badge variant={a.state === "refused" ? "destructive" : a.state === "expired" ? "secondary" : "success"}>
                        {a.state === "used" ? "approved and used" : a.state}
                      </Badge>
                    </td>
                    <td className="py-3 px-2">{a.votes.map((v) => v.person).join(", ") || "nobody"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <CardTitle className="text-lg">Decision record</CardTitle>
            <div className="flex gap-2">
              <Button size="sm" variant="outline" onClick={saveReceipt}>Save receipt</Button>
              <a href={DECISIONS_EXPORT} download="decisions.jsonl"><Button size="sm" variant="outline">Export</Button></a>
            </div>
          </div>
        </CardHeader>
        <CardContent>
          <p className="text-sm text-muted-foreground mb-3">
            Every agent check, approval and rule change, chained and signed. Keep a receipt outside Trust Hub: it
            shows if this record is ever rewritten. Check an export with <code>trusthub decisions decisions.jsonl</code>.
          </p>
          {problem && <p role="alert" className="text-destructive text-sm mb-3">{problem}</p>}
          {decisions.isLoading ? <TableSkeleton /> : decisions.error ? (
            <p role="alert" className="text-destructive text-sm">{plain(decisions.error.message)}</p>
          ) : !entries.length ? (
            <EmptyState title="Nothing recorded yet" description="The first agent check or rule change starts the record." />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-border text-left text-muted-foreground">
                    <th className="py-3 px-2 font-medium">No.</th>
                    <th className="py-3 px-2 font-medium">Time</th>
                    <th className="py-3 px-2 font-medium">What</th>
                    <th className="py-3 px-2 font-medium">Answer</th>
                    <th className="py-3 px-2 font-medium">Why or who</th>
                  </tr>
                </thead>
                <tbody>
                  {entries.map((e) => (
                    <tr key={e.n} className="border-b border-border align-top">
                      <td className="py-3 px-2">{e.n}</td>
                      <td className="py-3 px-2 text-xs text-muted-foreground whitespace-nowrap">{formatDate(e.at)}</td>
                      <td className="py-3 px-2 break-all">{describe(e)}</td>
                      <td className="py-3 px-2">
                        <Badge variant={["deny", "quarantine"].includes(String(e.facts.decision)) || e.kind === "refused" ? "destructive" : "outline"}>
                          {String(e.facts.decision ?? e.kind).replaceAll("_", " ")}
                        </Badge>
                      </td>
                      <td className="py-3 px-2 text-xs text-muted-foreground">{String(e.facts.reason ?? e.facts.person ?? "")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="flex gap-2 mt-3">
            {before !== undefined && <Button size="sm" variant="ghost" onClick={() => setBefore(undefined)}>Newest</Button>}
            {entries.length === 25 && <Button size="sm" variant="ghost" onClick={() => setBefore(entries[24].n)}>Older</Button>}
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
