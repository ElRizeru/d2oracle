import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from "react";
import { Info } from "lucide-react";

import { BuildInspector } from "./components/BuildInspector";
import { DraftWorkspace } from "./components/DraftWorkspace";
import { HeroPickerModal } from "./components/HeroPickerModal";
import { LiveMatchesModal } from "./components/LiveMatchesModal";
import { LiveTickerBar } from "./components/LiveTickerBar";
import { MatchSummaryBar, PACE_OPTIONS } from "./components/MatchSummaryBar";
import { ModelInfoModal } from "./components/ModelInfoModal";
import {
  assignHeroToSlot,
  createEmptyDraft,
  createRandomDraft,
  parseDraftFromSearch,
  sanitizeModelUrlParam,
  serializeDraftToSearch,
  swapSides,
  swapSlotHeroes,
} from "./data/draftPresets";
import {
  fetchLiveTournamentMatches,
  liveMatchToDraftSlots,
  type LiveTournamentMatch,
} from "./data/liveMatches";
import {
  clearRecentDrafts,
  loadRecentDrafts,
  recentEntryToSlots,
  saveRecentDraft,
  type RecentDraftEntry,
} from "./data/recentDrafts";
import { formatWinOddsPair } from "./ml/decoder";
import {
  ForecastCancelledError,
  loadOracleMetadata,
  loadOracleSessions,
  predictDraft,
  suggestHeroesForSlot,
  type LoadedOracleBundle,
  type LoadedOracleMetadata,
} from "./ml/inference";
import type {
  DraftPrediction,
  DraftSlot,
  HeroMeta,
  HeroSuggestion,
  MatchPaceOption,
} from "./types/oracle";

const EMPTY_HEROES: Record<string, HeroMeta> = {};
const EMPTY_HEROES_LIST: readonly HeroMeta[] = [];
const LIVE_REFRESH_INTERVAL_MS = 90_000;

interface UndoSnapshot {
  slots: DraftSlot[];
  matchPace: MatchPaceOption;
  activeLiveMatch: LiveTournamentMatch | null;
}

function getInitialModelParam(): string | null {
  const params = new URLSearchParams(window.location.search);
  return sanitizeModelUrlParam(params.get("model"));
}

function buildCleanDraftUrl(modelParam: string | null): string {
  return modelParam
    ? `${window.location.pathname}?model=${encodeURIComponent(modelParam)}`
    : window.location.pathname;
}

export function App() {
  const [modelParam] = useState<string | null>(getInitialModelParam);
  const targetModelUrl = modelParam ?? "./models";

  const [metadata, setMetadata] = useState<LoadedOracleMetadata | null>(null);
  const [loadingVocab, setLoadingVocab] = useState<boolean>(true);
  const [bundle, setBundle] = useState<LoadedOracleBundle | null>(null);
  const [loadingEngine, setLoadingEngine] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [slots, setSlots] = useState<DraftSlot[]>(() => createEmptyDraft());
  const [matchPace, setMatchPace] = useState<MatchPaceOption>(0);
  const [pickerSlotIdx, setPickerSlotIdx] = useState<number | null>(null);
  const [modelInfoOpen, setModelInfoOpen] = useState<boolean>(false);
  const [liveModalOpen, setLiveModalOpen] = useState<boolean>(false);
  const [liveMatches, setLiveMatches] = useState<LiveTournamentMatch[]>([]);
  const [loadingLive, setLoadingLive] = useState<boolean>(false);
  const [liveError, setLiveError] = useState<string | null>(null);
  const [activeLiveMatch, setActiveLiveMatch] = useState<LiveTournamentMatch | null>(null);
  const [recentDrafts, setRecentDrafts] = useState<RecentDraftEntry[]>([]);
  const [undoSnapshot, setUndoSnapshot] = useState<UndoSnapshot | null>(null);
  const [summaryOutOfView, setSummaryOutOfView] = useState<boolean>(false);

  const [suggestions, setSuggestions] = useState<HeroSuggestion[]>([]);
  const [loadingSuggestions, setLoadingSuggestions] = useState<boolean>(false);

  const [prediction, setPrediction] = useState<DraftPrediction | null>(null);
  const [predicting, setPredicting] = useState<boolean>(false);

  const predictRunSeq = useRef(0);
  const bundleInitSeq = useRef(0);
  const suggestSeqRef = useRef(0);
  const liveFetchSeq = useRef(0);
  const liveAbortRef = useRef<AbortController | null>(null);
  const hasParsedInitialUrlRef = useRef(false);
  const summarySentinelRef = useRef<HTMLDivElement | null>(null);
  const slotsRef = useRef(slots);
  const matchPaceRef = useRef(matchPace);
  const activeLiveMatchRef = useRef(activeLiveMatch);

  slotsRef.current = slots;
  matchPaceRef.current = matchPace;
  activeLiveMatchRef.current = activeLiveMatch;

  const runForecast = useCallback(
    async (
      activeBundle: LoadedOracleBundle,
      draftSlots: readonly DraftSlot[],
      paceMinutes: MatchPaceOption,
    ) => {
      if (draftSlots.some((s) => s.heroId === null)) {
        predictRunSeq.current += 1;
        setPrediction(null);
        setPredicting(false);
        setLoadError(null);
        return;
      }
      const seq = ++predictRunSeq.current;
      setPredicting(true);
      setLoadError(null);
      try {
        const result = await predictDraft(
          activeBundle,
          draftSlots,
          paceMinutes,
          () => predictRunSeq.current !== seq,
        );
        if (predictRunSeq.current === seq) {
          setPrediction(result);
          const updatedRecent = saveRecentDraft(
            draftSlots,
            paceMinutes,
            activeBundle.vocab.heroes.by_id,
            result.radiantWinProb,
          );
          setRecentDrafts(updatedRecent);
        }
      } catch (err) {
        if (err instanceof ForecastCancelledError) {
          return;
        }
        console.error("d2oracle forecast error:", err);
        if (predictRunSeq.current === seq) {
          setLoadError("Unable to compute this match forecast right now. Please try again.");
        }
      } finally {
        if (predictRunSeq.current === seq) {
          setPredicting(false);
        }
      }
    },
    [],
  );

  const loadSessionsOnly = useCallback(
    async (loadedMeta: LoadedOracleMetadata, initSeq: number, forceReload: boolean) => {
      setLoadingEngine(true);
      setLoadError(null);
      try {
        const loadedBundle = await loadOracleSessions(loadedMeta, forceReload);
        if (bundleInitSeq.current !== initSeq) {
          return;
        }
        setBundle(loadedBundle);
        setLoadingEngine(false);

        const currentSlots = slotsRef.current;
        const currentPace = matchPaceRef.current;
        if (currentSlots.every((s) => s.heroId !== null)) {
          await runForecast(loadedBundle, currentSlots, currentPace);
        }
      } catch (err) {
        console.error("d2oracle engine load error:", err);
        if (bundleInitSeq.current === initSeq) {
          setLoadingEngine(false);
          setLoadError("Unable to load the match forecast right now. Please try again.");
        }
      }
    },
    [runForecast],
  );

  const initBundle = useCallback(
    async (targetUrl: string, forceReload: boolean = false) => {
      const initSeq = ++bundleInitSeq.current;
      predictRunSeq.current += 1;
      setLoadingVocab(true);
      setLoadingEngine(true);
      setPredicting(false);
      setLoadError(null);
      setPrediction(null);

      let loadedMeta: LoadedOracleMetadata;
      try {
        loadedMeta = await loadOracleMetadata(targetUrl, forceReload);
        if (bundleInitSeq.current !== initSeq) {
          return;
        }
        setMetadata(loadedMeta);
        setLoadingVocab(false);
        setRecentDrafts(loadRecentDrafts(loadedMeta.vocab.heroes.by_id));

        if (!hasParsedInitialUrlRef.current) {
          hasParsedInitialUrlRef.current = true;
          if (slotsRef.current.every((s) => s.heroId === null)) {
            const parsed = parseDraftFromSearch(
              window.location.search,
              loadedMeta.vocab.heroes.by_id,
            );
            if (parsed) {
              slotsRef.current = parsed.slots;
              matchPaceRef.current = parsed.matchPace;
              setSlots(parsed.slots);
              setMatchPace(parsed.matchPace);
            }
          }
        }
      } catch (err) {
        console.error("d2oracle metadata load error:", err);
        if (bundleInitSeq.current === initSeq) {
          setLoadingVocab(false);
          setLoadingEngine(false);
          setLoadError("Unable to load active patch data. Check your connection and try again.");
        }
        return;
      }

      await loadSessionsOnly(loadedMeta, initSeq, forceReload);
    },
    [loadSessionsOnly],
  );

  useEffect(() => {
    void initBundle(targetModelUrl);
  }, [initBundle, targetModelUrl]);

  const draftSearchQuery = useMemo(
    () => serializeDraftToSearch(slots, matchPace, modelParam),
    [slots, matchPace, modelParam],
  );

  useEffect(() => {
    if (!metadata) return;
    if (slots.every((s) => s.heroId === null)) {
      const params = new URLSearchParams(window.location.search);
      if (params.has("r") || params.has("d") || params.has("pace")) {
        window.history.replaceState(null, "", buildCleanDraftUrl(modelParam));
      }
      return;
    }
    window.history.replaceState(null, "", draftSearchQuery);
  }, [slots, metadata, draftSearchQuery, modelParam]);

  useEffect(() => {
    const seq = ++suggestSeqRef.current;
    if (pickerSlotIdx === null || !bundle) {
      setSuggestions([]);
      setLoadingSuggestions(false);
      return;
    }

    const otherSlotsFilled = slots.every(
      (s) => s.slotIdx === pickerSlotIdx || s.heroId !== null,
    );
    if (!otherSlotsFilled) {
      setSuggestions([]);
      setLoadingSuggestions(false);
      return;
    }

    setLoadingSuggestions(true);
    let cancelled = false;
    const rafId = window.requestAnimationFrame(() => {
      if (cancelled || suggestSeqRef.current !== seq) return;
      void suggestHeroesForSlot(bundle, slots, pickerSlotIdx, 6)
        .then((results) => {
          if (!cancelled && suggestSeqRef.current === seq) {
            setSuggestions(results);
          }
        })
        .catch((err) => {
          console.error("d2oracle suggestion error:", err);
          if (!cancelled && suggestSeqRef.current === seq) {
            setSuggestions([]);
          }
        })
        .finally(() => {
          if (!cancelled && suggestSeqRef.current === seq) {
            setLoadingSuggestions(false);
          }
        });
    });

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [pickerSlotIdx, bundle, slots]);

  const loadLiveFeed = useCallback(
    async (silent = false) => {
      if (!metadata) return;
      liveAbortRef.current?.abort();
      const controller = new AbortController();
      liveAbortRef.current = controller;
      const seq = ++liveFetchSeq.current;
      setLoadingLive(true);
      if (!silent) {
        setLiveError(null);
      }
      try {
        const list = await fetchLiveTournamentMatches(metadata.vocab.heroes.by_id, {
          signal: controller.signal,
        });
        if (controller.signal.aborted || liveFetchSeq.current !== seq) return;
        setLiveMatches(list);
        setLiveError(null);
        setActiveLiveMatch((prev) =>
          prev ? (list.find((m) => m.matchId === prev.matchId) ?? prev) : null,
        );
      } catch (err) {
        if (controller.signal.aborted || liveFetchSeq.current !== seq) return;
        console.warn("d2oracle live feed error:", err);
        if (!silent) {
          setLiveError("Live feed unavailable");
        }
      } finally {
        if (liveFetchSeq.current === seq) {
          setLoadingLive(false);
        }
      }
    },
    [metadata],
  );

  useEffect(() => {
    if (!metadata) return;
    void loadLiveFeed(true);
    const interval = window.setInterval(() => {
      if (document.visibilityState === "visible") {
        void loadLiveFeed(true);
      }
    }, LIVE_REFRESH_INTERVAL_MS);
    return () => {
      window.clearInterval(interval);
      liveAbortRef.current?.abort();
    };
  }, [metadata, loadLiveFeed]);

  useEffect(() => {
    const el = summarySentinelRef.current;
    if (!el || !prediction || typeof IntersectionObserver === "undefined") {
      setSummaryOutOfView(false);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (!entry) return;
        setSummaryOutOfView(!entry.isIntersecting && entry.boundingClientRect.bottom < 64);
      },
      { rootMargin: "-54px 0px 0px 0px", threshold: 0 },
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [prediction]);

  const filledCount = useMemo(
    () => slots.filter((s) => s.heroId !== null).length,
    [slots],
  );

  const patchName = metadata?.vocab.game_version_name ?? null;
  const heroesById = metadata?.vocab.heroes.by_id ?? EMPTY_HEROES;
  const heroesList = metadata?.heroesList ?? EMPTY_HEROES_LIST;

  const saveUndoPoint = useCallback(() => {
    const current = slotsRef.current;
    if (current.some((s) => s.heroId !== null)) {
      setUndoSnapshot({
        slots: current.map((s) => ({ ...s })),
        matchPace: matchPaceRef.current,
        activeLiveMatch: activeLiveMatchRef.current,
      });
    }
  }, []);

  const updateDraftAndMaybePredict = useCallback(
    (nextSlots: DraftSlot[], nextPace: MatchPaceOption) => {
      slotsRef.current = nextSlots;
      matchPaceRef.current = nextPace;
      setSlots(nextSlots);
      setMatchPace(nextPace);
      if (bundle && nextSlots.every((s) => s.heroId !== null)) {
        void runForecast(bundle, nextSlots, nextPace);
      } else {
        predictRunSeq.current += 1;
        setPredicting(false);
        setPrediction(null);
        if (bundle) {
          setLoadError(null);
        }
      }
    },
    [bundle, runForecast],
  );

  const handleOpenPicker = useCallback((slotIdx: number) => {
    setPickerSlotIdx(slotIdx);
  }, []);

  const handleSelectHero = useCallback(
    (heroId: number) => {
      if (pickerSlotIdx === null) return;
      const currentSlot = slotsRef.current.find((s) => s.slotIdx === pickerSlotIdx);
      setPickerSlotIdx(null);
      if (currentSlot?.heroId === heroId) {
        return;
      }
      setActiveLiveMatch(null);
      const nextSlots = assignHeroToSlot(slotsRef.current, pickerSlotIdx, heroId);
      updateDraftAndMaybePredict(nextSlots, matchPaceRef.current);
    },
    [pickerSlotIdx, updateDraftAndMaybePredict],
  );

  const handleDropSwap = useCallback(
    (fromSlotIdx: number, toSlotIdx: number) => {
      if (fromSlotIdx === toSlotIdx) {
        return;
      }
      const sameSide = (fromSlotIdx < 5 && toSlotIdx < 5) || (fromSlotIdx >= 5 && toSlotIdx >= 5);
      if (!sameSide) {
        setActiveLiveMatch(null);
      }
      const swapped = swapSlotHeroes(slotsRef.current, fromSlotIdx, toSlotIdx);
      updateDraftAndMaybePredict(swapped, matchPaceRef.current);
    },
    [updateDraftAndMaybePredict],
  );

  const handleSwapSides = useCallback(() => {
    if (slotsRef.current.every((s) => s.heroId === null)) return;
    saveUndoPoint();
    setActiveLiveMatch(null);
    const mirrored = swapSides(slotsRef.current);
    updateDraftAndMaybePredict(mirrored, matchPaceRef.current);
  }, [saveUndoPoint, updateDraftAndMaybePredict]);

  const handleClearSlot = useCallback(
    (slotIdx: number) => {
      setActiveLiveMatch(null);
      const nextSlots = assignHeroToSlot(slotsRef.current, slotIdx, null);
      const nextPace = nextSlots.every((s) => s.heroId === null) ? 0 : matchPaceRef.current;
      updateDraftAndMaybePredict(nextSlots, nextPace);
    },
    [updateDraftAndMaybePredict],
  );

  const handleRandomDraft = useCallback(() => {
    if (!metadata) return;
    saveUndoPoint();
    setActiveLiveMatch(null);
    const randomized = createRandomDraft(metadata.heroesList);
    updateDraftAndMaybePredict(randomized, matchPaceRef.current);
  }, [metadata, saveUndoPoint, updateDraftAndMaybePredict]);

  const handleSelectLiveMatch = useCallback(
    (match: LiveTournamentMatch) => {
      saveUndoPoint();
      setLiveModalOpen(false);
      setActiveLiveMatch(match);
      const nextSlots = liveMatchToDraftSlots(match);
      updateDraftAndMaybePredict(nextSlots, 0);
    },
    [saveUndoPoint, updateDraftAndMaybePredict],
  );

  const handleClearAll = useCallback(() => {
    saveUndoPoint();
    predictRunSeq.current += 1;
    setPredicting(false);
    setActiveLiveMatch(null);
    const empty = createEmptyDraft();
    slotsRef.current = empty;
    matchPaceRef.current = 0;
    setSlots(empty);
    setMatchPace(0);
    setPrediction(null);
    if (bundle) {
      setLoadError(null);
    }
    window.history.replaceState(null, "", buildCleanDraftUrl(modelParam));
  }, [bundle, modelParam, saveUndoPoint]);

  const handleUndo = useCallback(() => {
    if (!undoSnapshot) return;
    const snapshot = undoSnapshot;
    setUndoSnapshot(null);
    setActiveLiveMatch(snapshot.activeLiveMatch);
    updateDraftAndMaybePredict(snapshot.slots, snapshot.matchPace);
  }, [undoSnapshot, updateDraftAndMaybePredict]);

  useEffect(() => {
    const onGlobalKeyDown = (e: KeyboardEvent) => {
      if (pickerSlotIdx !== null || modelInfoOpen || liveModalOpen) return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && !e.shiftKey && undoSnapshot) {
        e.preventDefault();
        handleUndo();
        return;
      }
      if (e.key === "/" && !e.ctrlKey && !e.metaKey && !e.altKey && metadata && !loadingVocab) {
        e.preventDefault();
        const firstEmpty = slotsRef.current.find((s) => s.heroId === null);
        setPickerSlotIdx(firstEmpty ? firstEmpty.slotIdx : 0);
      }
    };
    window.addEventListener("keydown", onGlobalKeyDown);
    return () => window.removeEventListener("keydown", onGlobalKeyDown);
  }, [pickerSlotIdx, modelInfoOpen, liveModalOpen, undoSnapshot, handleUndo, metadata, loadingVocab]);

  const handleWordmarkClick = (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) {
      return;
    }
    e.preventDefault();
    if (filledCount > 0 || matchPace !== 0) {
      handleClearAll();
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleChangeMatchPace = useCallback(
    (nextPace: MatchPaceOption) => {
      if (nextPace === matchPaceRef.current) {
        return;
      }
      updateDraftAndMaybePredict(slotsRef.current, nextPace);
    },
    [updateDraftAndMaybePredict],
  );

  const handleLoadRecentDraft = useCallback(
    (entry: RecentDraftEntry) => {
      saveUndoPoint();
      setActiveLiveMatch(null);
      const restored = recentEntryToSlots(entry);
      updateDraftAndMaybePredict(restored, entry.matchPace);
    },
    [saveUndoPoint, updateDraftAndMaybePredict],
  );

  const handleClearRecentDrafts = useCallback(() => {
    clearRecentDrafts();
    setRecentDrafts([]);
  }, []);

  const handleRetry = useCallback(() => {
    if (!metadata) {
      void initBundle(targetModelUrl, true);
      return;
    }
    if (!bundle) {
      const initSeq = ++bundleInitSeq.current;
      void loadSessionsOnly(metadata, initSeq, true);
      return;
    }
    if (slotsRef.current.every((s) => s.heroId !== null)) {
      void runForecast(bundle, slotsRef.current, matchPaceRef.current);
    } else {
      setLoadError(null);
    }
  }, [metadata, bundle, initBundle, targetModelUrl, loadSessionsOnly, runForecast]);

  const activePickerSlot =
    pickerSlotIdx !== null
      ? (slots.find((s) => s.slotIdx === pickerSlotIdx) ?? null)
      : null;

  const stickyOdds = useMemo(
    () => (prediction ? formatWinOddsPair(prediction.radiantWinProb) : null),
    [prediction],
  );

  return (
    <div className="app-shell">
      {metadata !== null && liveMatches.length > 0 ? (
        <LiveTickerBar
          matches={liveMatches}
          loading={loadingLive}
          error={liveError}
          activeMatchId={activeLiveMatch?.matchId ?? null}
          heroesById={heroesById}
          onSelectMatch={handleSelectLiveMatch}
          onOpenModal={() => setLiveModalOpen(true)}
          onRefresh={() => void loadLiveFeed(false)}
        />
      ) : null}

      <header className="mast">
        <div className="container mast__inner">
          <div className="mast__brand">
            <a
              href="./"
              className="wordmark"
              aria-label="d2oracle home"
              onClick={handleWordmarkClick}
            >
              <img
                src="./logo.png"
                alt=""
                width={28}
                height={28}
                className="wordmark__logo"
                aria-hidden="true"
              />
              <span>d2oracle</span>
            </a>
            {patchName ? (
              <button
                type="button"
                className="mast__patch measured"
                onClick={() => setModelInfoOpen(true)}
                aria-haspopup="dialog"
                aria-expanded={modelInfoOpen}
                aria-label={`Patch ${patchName} — view model details`}
                title="Model & patch details"
              >
                {patchName}
              </button>
            ) : null}
          </div>

          {summaryOutOfView && prediction && stickyOdds ? (
            <div className="mast__telemetry" aria-label="Pinned match summary">
              <div className="mast-odds measured">
                <span className="mast-odds__rad">{stickyOdds.radPctText}%</span>
                <span className="mast-odds__bar" aria-hidden="true">
                  <span
                    className="mast-odds__fill mast-odds__fill--rad"
                    style={{ width: `${stickyOdds.radProb * 100}%` }}
                  />
                  <span
                    className="mast-odds__fill mast-odds__fill--dire"
                    style={{ width: `${stickyOdds.direProb * 100}%` }}
                  />
                </span>
                <span className="mast-odds__dire">{stickyOdds.direPctText}%</span>
              </div>
              <span className="mast__dur measured">
                ~{Math.round(prediction.durationP50)}m
              </span>
              <div className="segmented mast__pace" role="group" aria-label="Quick match pace">
                {PACE_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    className={`segmented__btn ${matchPace === opt.value ? "is-active" : ""}`}
                    aria-pressed={matchPace === opt.value}
                    onClick={() => handleChangeMatchPace(opt.value)}
                  >
                    {opt.shortLabel}
                  </button>
                ))}
              </div>
            </div>
          ) : null}
        </div>
      </header>

      <main className="container main-content">
        <DraftWorkspace
          slots={slots}
          heroesById={heroesById}
          vocabReady={metadata !== null && !loadingVocab}
          loadingVocab={loadingVocab}
          predicting={predicting}
          filledCount={filledCount}
          draftQuery={draftSearchQuery}
          recentDrafts={recentDrafts}
          activeLiveMatch={activeLiveMatch}
          canUndo={undoSnapshot !== null}
          onOpenPicker={handleOpenPicker}
          onDropSwap={handleDropSwap}
          onClearSlot={handleClearSlot}
          onSwapSides={handleSwapSides}
          onRandomDraft={handleRandomDraft}
          onClearAll={handleClearAll}
          onUndo={handleUndo}
          onLoadRecentDraft={handleLoadRecentDraft}
          onClearRecentDrafts={handleClearRecentDrafts}
        />

        <div ref={summarySentinelRef}>
          <MatchSummaryBar
            prediction={prediction}
            loadingEngine={loadingEngine}
            predicting={predicting}
            filledCount={filledCount}
            error={loadError}
            matchPace={matchPace}
            minDurationMin={metadata?.modelConfig.target_scales.min_match_duration_min}
            activeLiveMatch={activeLiveMatch}
            onSelectMatchPace={handleChangeMatchPace}
            onRetry={handleRetry}
          />
        </div>

        <BuildInspector
          prediction={prediction}
          vocab={metadata?.vocab ?? null}
        />
      </main>

      <footer className="site-footer">
        <div className="container site-footer__inner">
          <p className="muted-note">
            Hero, ability, and item data from Valve and OpenDota.
          </p>
          <div className="site-footer__links">
            <button
              type="button"
              className={`site-footer__icon-link site-footer__icon-btn${modelInfoOpen ? " is-active" : ""}`}
              onClick={() => setModelInfoOpen(true)}
              disabled={metadata === null}
              aria-haspopup="dialog"
              aria-expanded={modelInfoOpen}
              aria-label="Model & patch details"
              title="Model & patch details"
            >
              <Info size={18} aria-hidden="true" />
            </button>
            <a
              href="https://huggingface.co/datasets/rizeru/d2oracle-data"
              target="_blank"
              rel="noreferrer"
              className="site-footer__icon-link"
              aria-label="Hugging Face dataset"
              title="Hugging Face dataset"
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.65"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M5.5 11.5a6.5 6.5 0 1 1 13 0" />
                <circle cx="9.5" cy="9.6" r="0.85" fill="currentColor" stroke="none" />
                <circle cx="14.5" cy="9.6" r="0.85" fill="currentColor" stroke="none" />
                <path d="M9 12.2a3.2 3.2 0 0 0 6 0" />
                <path d="M4.2 13.6c-.8.4-1.2 1.4-.7 2.4.5 1.1 1.7 2.2 3.2 2.9 1 .5 1.9.4 2.4-.3.4-.6.1-1.5-.7-2l-1.5-.9c-.4-.3-.3-1.1.1-1.4" />
                <path d="M19.8 13.6c.8.4 1.2 1.4.7 2.4-.5 1.1-1.7 2.2-3.2 2.9-1 .5-1.9.4-2.4-.3-.4-.6-.1-1.5.7-2l1.5-.9c.4-.3.3-1.1-.1-1.4" />
              </svg>
            </a>
            <a
              href="https://github.com/ElRizeru/d2oracle"
              target="_blank"
              rel="noreferrer"
              className="site-footer__icon-link"
              aria-label="GitHub repository"
              title="GitHub repository"
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="currentColor"
                aria-hidden="true"
              >
                <path d="M12 .5C5.65.5.5 5.65.5 12c0 5.08 3.29 9.39 7.86 10.91.58.11.79-.25.79-.55v-2.16c-3.2.69-3.87-1.36-3.87-1.36-.52-1.33-1.28-1.68-1.28-1.68-1.05-.72.08-.71.08-.71 1.16.08 1.77 1.19 1.77 1.19 1.03 1.76 2.7 1.25 3.36.96.1-.75.4-1.25.73-1.54-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.18 1.18a11.04 11.04 0 0 1 5.8 0c2.21-1.49 3.18-1.18 3.18-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.41-2.69 5.39-5.25 5.67.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.51 11.51 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
              </svg>
            </a>
          </div>
        </div>
      </footer>

      <HeroPickerModal
        isOpen={pickerSlotIdx !== null}
        targetSlot={activePickerSlot}
        heroes={heroesList}
        allSlots={slots}
        suggestions={suggestions}
        loadingSuggestions={loadingSuggestions}
        onSelectHero={handleSelectHero}
        onClose={() => setPickerSlotIdx(null)}
      />

      <ModelInfoModal
        isOpen={modelInfoOpen}
        vocab={metadata?.vocab ?? null}
        modelConfig={metadata?.modelConfig ?? null}
        onClose={() => setModelInfoOpen(false)}
      />

      <LiveMatchesModal
        isOpen={liveModalOpen}
        matches={liveMatches}
        loading={loadingLive}
        error={liveError}
        activeMatchId={activeLiveMatch?.matchId ?? null}
        heroesById={heroesById}
        onSelectMatch={handleSelectLiveMatch}
        onRefresh={() => void loadLiveFeed(false)}
        onClose={() => setLiveModalOpen(false)}
      />
    </div>
  );
}
