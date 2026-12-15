"use client";

import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { approvalsApi } from "../api/approvals";

export function useApprovals() {
  return useQuery({
    queryKey: ["approvals"],
    queryFn: () => approvalsApi.list(),
    refetchInterval: 15_000,
  });
}

export function useAnswer() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ id, person, approve }: { id: string; person: string; approve: boolean }) =>
      approvalsApi.answer(id, person, approve),
    onSettled: () => {
      qc.invalidateQueries({ queryKey: ["approvals"] });
      qc.invalidateQueries({ queryKey: ["decisions"] });
    },
  });
}

export function useGuards() {
  return useQuery({ queryKey: ["guards"], queryFn: () => approvalsApi.guards(), refetchInterval: 60_000 });
}

export function useAgree() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ agent, person, seen }: { agent: string; person: string; seen: string }) =>
      approvalsApi.agree(agent, person, seen),
    onSettled: () => {
      qc.invalidateQueries({ queryKey: ["guards"] });
      qc.invalidateQueries({ queryKey: ["decisions"] });
    },
  });
}

export function useDecisions(before?: number) {
  return useQuery({ queryKey: ["decisions", before], queryFn: () => approvalsApi.decisions(before) });
}
