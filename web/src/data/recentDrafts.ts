import type { DraftSlot, HeroMeta, MatchPaceOption } from "../types/oracle";
import { createEmptyDraft, VALID_MATCH_PACES } from "./draftPresets";

const STORAGE_KEY = "d2oracle-recent-drafts-v1";
const MAX_RECENT_DRAFTS = 5;

export interface RecentDraftEntry {
  id: string;
  radiantIds: number[];
  direIds: number[];
  matchPace: MatchPaceOption;
  savedAt: number;
  radiantWinProb?: number;
}

function makeDraftSignature(radiantIds: readonly number[], direIds: readonly number[]): string {
  return `${radiantIds.join(",")}|${direIds.join(",")}`;
}

function isValidEntry(raw: unknown): raw is RecentDraftEntry {
  if (!raw || typeof raw !== "object") return false;
  const obj = raw as Record<string, unknown>;
  if (typeof obj.id !== "string" || typeof obj.savedAt !== "number") return false;
  if (!Array.isArray(obj.radiantIds) || obj.radiantIds.length !== 5) return false;
  if (!Array.isArray(obj.direIds) || obj.direIds.length !== 5) return false;
  if (!obj.radiantIds.every((n) => typeof n === "number" && Number.isInteger(n) && n > 0)) {
    return false;
  }
  if (!obj.direIds.every((n) => typeof n === "number" && Number.isInteger(n) && n > 0)) {
    return false;
  }
  const pace = obj.matchPace;
  if (typeof pace !== "number" || !VALID_MATCH_PACES.includes(pace as MatchPaceOption)) {
    return false;
  }
  if (
    obj.radiantWinProb !== undefined &&
    (typeof obj.radiantWinProb !== "number" ||
      !Number.isFinite(obj.radiantWinProb) ||
      obj.radiantWinProb < 0 ||
      obj.radiantWinProb > 1)
  ) {
    return false;
  }
  return true;
}

export function loadRecentDrafts(
  heroesById: Record<string, HeroMeta>,
): RecentDraftEntry[] {
  if (typeof window === "undefined" || !window.localStorage) {
    return [];
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const valid: RecentDraftEntry[] = [];
    for (const item of parsed) {
      if (!isValidEntry(item)) continue;
      const allIds = [...item.radiantIds, ...item.direIds];
      if (new Set(allIds).size !== 10) continue;
      if (allIds.every((id) => Boolean(heroesById[String(id)]))) {
        valid.push(item);
      }
      if (valid.length >= MAX_RECENT_DRAFTS) break;
    }
    return valid;
  } catch {
    return [];
  }
}

export function saveRecentDraft(
  slots: readonly DraftSlot[],
  matchPace: MatchPaceOption,
  heroesById: Record<string, HeroMeta>,
  radiantWinProb?: number,
): RecentDraftEntry[] {
  if (slots.length !== 10 || slots.some((s) => s.heroId === null)) {
    return loadRecentDrafts(heroesById);
  }
  const ordered = [...slots].sort((a, b) => a.slotIdx - b.slotIdx);
  const radiantIds = ordered.slice(0, 5).map((s) => s.heroId!);
  const direIds = ordered.slice(5, 10).map((s) => s.heroId!);
  const sig = makeDraftSignature(radiantIds, direIds);

  const existing = loadRecentDrafts(heroesById).filter((e) => e.id !== sig);
  const nextEntry: RecentDraftEntry = {
    id: sig,
    radiantIds,
    direIds,
    matchPace,
    savedAt: Date.now(),
    radiantWinProb:
      typeof radiantWinProb === "number" && Number.isFinite(radiantWinProb)
        ? radiantWinProb
        : undefined,
  };
  const updated = [nextEntry, ...existing].slice(0, MAX_RECENT_DRAFTS);

  if (typeof window !== "undefined" && window.localStorage) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
    } catch {
      return updated;
    }
  }
  return updated;
}

export function clearRecentDrafts(): void {
  if (typeof window === "undefined" || !window.localStorage) return;
  try {
    window.localStorage.removeItem(STORAGE_KEY);
  } catch {
    return;
  }
}

export function recentEntryToSlots(entry: RecentDraftEntry): DraftSlot[] {
  const base = createEmptyDraft();
  const ids = [...entry.radiantIds, ...entry.direIds];
  return base.map((slot, idx) => ({
    ...slot,
    heroId: ids[idx] ?? null,
  }));
}
