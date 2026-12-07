import { useEffect, useRef, useState } from "react";
import {
  ArrowLeftRight,
  Check,
  ChevronDown,
  ChevronUp,
  GripVertical,
  History,
  Link2,
  Loader2,
  Plus,
  RotateCcw,
  Shuffle,
  Trash2,
  X,
} from "lucide-react";

import { ROLE_NAMES } from "../data/draftPresets";
import {
  getLivePlayerNameForSlot,
  type LiveTournamentMatch,
} from "../data/liveMatches";
import type { RecentDraftEntry } from "../data/recentDrafts";
import type { DraftSlot, HeroMeta } from "../types/oracle";
import { AttributeIcon, FactionEmblem, RoleIcon } from "./DotaIcons";
import { HeroPortraitImg } from "./HeroPortraitImg";
import { TeamLogoImg } from "./TeamLogoImg";

export { ROLE_NAMES };

const DND_SLOT_MIME = "application/x-d2oracle-slot";

interface DraftWorkspaceProps {
  slots: readonly DraftSlot[];
  heroesById: Record<string, HeroMeta>;
  vocabReady: boolean;
  loadingVocab: boolean;
  predicting: boolean;
  filledCount: number;
  draftQuery: string;
  recentDrafts: readonly RecentDraftEntry[];
  activeLiveMatch: LiveTournamentMatch | null;
  onOpenPicker: (slotIdx: number) => void;
  onDropSwap: (fromSlotIdx: number, toSlotIdx: number) => void;
  onClearSlot: (slotIdx: number) => void;
  onSwapSides: () => void;
  onRandomDraft: () => void;
  onClearAll: () => void;
  onLoadRecentDraft: (entry: RecentDraftEntry) => void;
  onClearRecentDrafts: () => void;
}

export function DraftWorkspace({
  slots,
  heroesById,
  vocabReady,
  loadingVocab,
  predicting,
  filledCount,
  draftQuery,
  recentDrafts,
  activeLiveMatch,
  onOpenPicker,
  onDropSwap,
  onClearSlot,
  onSwapSides,
  onRandomDraft,
  onClearAll,
  onLoadRecentDraft,
  onClearRecentDrafts,
}: DraftWorkspaceProps) {
  const radiantSlots = slots.slice(0, 5);
  const direSlots = slots.slice(5, 10);

  const [dragSourceSlotIdx, setDragSourceSlotIdx] = useState<number | null>(null);
  const [dragOverSlotIdx, setDragOverSlotIdx] = useState<number | null>(null);
  const [copiedLink, setCopiedLink] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [recentOpen, setRecentOpen] = useState(false);
  const copyTimerRef = useRef<number | null>(null);
  const recentWrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (filledCount < 10 && collapsed) {
      setCollapsed(false);
    }
  }, [filledCount, collapsed]);

  useEffect(() => {
    if (recentDrafts.length === 0 && recentOpen) {
      setRecentOpen(false);
    }
  }, [recentDrafts.length, recentOpen]);

  useEffect(() => {
    if (!recentOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (recentWrapRef.current && !recentWrapRef.current.contains(e.target as Node)) {
        setRecentOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setRecentOpen(false);
      }
    };
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [recentOpen]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const handleCopyDraftLink = async () => {
    if (typeof window === "undefined") return;
    const shareUrl = `${window.location.origin}${window.location.pathname}${draftQuery}`;
    let copied = false;
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(shareUrl);
        copied = true;
      } catch {
        copied = false;
      }
    }
    if (!copied) {
      try {
        const ta = document.createElement("textarea");
        ta.value = shareUrl;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        copied = document.execCommand("copy");
        document.body.removeChild(ta);
      } catch {
        copied = false;
      }
    }
    if (copied) {
      setCopiedLink(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        setCopiedLink(false);
      }, 1800);
    }
  };

  const renderSlotRow = (slot: DraftSlot) => {
    const hero = slot.heroId !== null ? heroesById[String(slot.heroId)] : undefined;
    const proPlayerName = getLivePlayerNameForSlot(activeLiveMatch, slot);
    const isDragging = dragSourceSlotIdx === slot.slotIdx;
    const isDropTarget =
      dragOverSlotIdx === slot.slotIdx && dragSourceSlotIdx !== slot.slotIdx;
    const teamLabel = slot.side === "radiant" ? "Radiant" : "Dire";
    const role = ROLE_NAMES[slot.position];
    const canDrag = vocabReady && Boolean(hero);

    return (
      <div
        key={slot.slotIdx}
        data-slot-idx={slot.slotIdx}
        draggable={canDrag}
        onDragStart={(e) => {
          if (!canDrag) {
            e.preventDefault();
            return;
          }
          setDragSourceSlotIdx(slot.slotIdx);
          e.dataTransfer.effectAllowed = "move";
          e.dataTransfer.setData(DND_SLOT_MIME, String(slot.slotIdx));
        }}
        onDragOver={(e) => {
          if (!vocabReady) return;
          const isInternalSlotDrag =
            dragSourceSlotIdx !== null ||
            Array.from(e.dataTransfer.types).includes(DND_SLOT_MIME);
          if (!isInternalSlotDrag) return;
          e.preventDefault();
          e.dataTransfer.dropEffect = "move";
          if (dragOverSlotIdx !== slot.slotIdx) {
            setDragOverSlotIdx(slot.slotIdx);
          }
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
            if (dragOverSlotIdx === slot.slotIdx) {
              setDragOverSlotIdx(null);
            }
          }
        }}
        onDrop={(e) => {
          const raw = e.dataTransfer.getData(DND_SLOT_MIME);
          const isInternal = raw !== "" || dragSourceSlotIdx !== null;
          setDragOverSlotIdx(null);
          const fallbackIdx = dragSourceSlotIdx;
          setDragSourceSlotIdx(null);
          if (!isInternal) {
            return;
          }
          e.preventDefault();
          const parsed = raw !== "" ? Number.parseInt(raw, 10) : fallbackIdx;
          if (
            typeof parsed === "number" &&
            Number.isInteger(parsed) &&
            parsed >= 0 &&
            parsed < 10 &&
            parsed !== slot.slotIdx
          ) {
            onDropSwap(parsed, slot.slotIdx);
          }
        }}
        onDragEnd={() => {
          setDragSourceSlotIdx(null);
          setDragOverSlotIdx(null);
        }}
        className={`draft-slot draft-slot--${slot.side} ${hero ? "is-filled" : "is-empty"} ${isDragging ? "is-dragging" : ""} ${isDropTarget ? "is-drop-target" : ""}`}
      >
        <div className="draft-slot__pos">
          {canDrag ? (
            <GripVertical size={13} className="draft-slot__grip" aria-hidden="true" />
          ) : null}
          <span className="draft-slot__role-icon" aria-hidden="true">
            <RoleIcon position={slot.position} size={14} />
          </span>
          <span className="draft-slot__role">
            <span className="role-label--full">{role.full}</span>
            <span className="role-label--short" aria-hidden="true">
              {role.short}
            </span>
          </span>
        </div>

        <button
          type="button"
          className="draft-slot__select"
          disabled={!vocabReady}
          onClick={() => onOpenPicker(slot.slotIdx)}
          aria-label={
            loadingVocab
              ? `Loading ${teamLabel} ${role.full}`
              : hero
                ? `Change hero for ${teamLabel} ${role.full}: ${hero.display_name}`
                : `Pick hero for ${teamLabel} ${role.full}`
          }
        >
          {loadingVocab && !hero ? (
            <span className="draft-slot__skeleton" aria-hidden="true">
              <span className="skeleton-box skeleton-box--thumb" />
              <span className="skeleton-box skeleton-box--name" />
            </span>
          ) : hero ? (
            <>
              <span className="draft-slot__thumb">
                <HeroPortraitImg
                  src={hero.img}
                  alt={hero.display_name}
                  fallbackText={hero.display_name.slice(0, 2)}
                  width={54}
                  height={30}
                  decorative
                />
              </span>
              <span className="draft-slot__hero-info">
                <span className="draft-slot__hero-name">{hero.display_name}</span>
                {proPlayerName ? (
                  <span className="draft-slot__pro-player">{proPlayerName}</span>
                ) : null}
              </span>
              <span className="draft-slot__attr">
                <AttributeIcon attr={hero.primary_attr} size={15} />
              </span>
            </>
          ) : (
            <>
              <span className="draft-slot__thumb draft-slot__thumb--empty" aria-hidden="true">
                <Plus size={14} />
              </span>
              <span className="draft-slot__placeholder">Pick hero</span>
            </>
          )}
        </button>

        {hero ? (
          <div className="draft-slot__actions">
            <button
              type="button"
              className="btn btn--icon"
              aria-label={`Clear ${teamLabel} ${role.full}`}
              title="Clear slot"
              disabled={!vocabReady}
              onClick={() => onClearSlot(slot.slotIdx)}
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
        ) : null}
      </div>
    );
  };

  const renderCollapsedStrip = () => (
    <div className="draft-mini-bar">
      <div className="draft-mini-team draft-mini-team--radiant">
        <span className="draft-mini-team__label">
          <FactionEmblem side="radiant" size={16} />
          <span>Radiant</span>
        </span>
        <div className="draft-mini-team__portraits">
          {radiantSlots.map((slot) => {
            const hero = slot.heroId !== null ? heroesById[String(slot.heroId)] : undefined;
            return (
              <button
                key={slot.slotIdx}
                type="button"
                className="draft-mini-chip draft-mini-chip--radiant"
                onClick={() => onOpenPicker(slot.slotIdx)}
                title={hero ? `${hero.display_name} (${ROLE_NAMES[slot.position].full})` : "Pick hero"}
                aria-label={hero ? `Change Radiant ${ROLE_NAMES[slot.position].full}: ${hero.display_name}` : "Pick hero"}
              >
                <span className="draft-mini-chip__thumb">
                  <HeroPortraitImg
                    src={hero?.img}
                    alt={hero?.display_name ?? ""}
                    fallbackText={hero?.display_name.slice(0, 2) ?? "?"}
                    width={68}
                    height={32}
                    decorative
                  />
                </span>
                <span className="draft-mini-chip__role">
                  <RoleIcon position={slot.position} size={12} />
                  <span className="draft-mini-chip__role-label">{ROLE_NAMES[slot.position].short}</span>
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <span className="draft-mini-bar__vs" aria-hidden="true">
        vs
      </span>

      <div className="draft-mini-team draft-mini-team--dire">
        <div className="draft-mini-team__portraits">
          {direSlots.map((slot) => {
            const hero = slot.heroId !== null ? heroesById[String(slot.heroId)] : undefined;
            return (
              <button
                key={slot.slotIdx}
                type="button"
                className="draft-mini-chip draft-mini-chip--dire"
                onClick={() => onOpenPicker(slot.slotIdx)}
                title={hero ? `${hero.display_name} (${ROLE_NAMES[slot.position].full})` : "Pick hero"}
                aria-label={hero ? `Change Dire ${ROLE_NAMES[slot.position].full}: ${hero.display_name}` : "Pick hero"}
              >
                <span className="draft-mini-chip__thumb">
                  <HeroPortraitImg
                    src={hero?.img}
                    alt={hero?.display_name ?? ""}
                    fallbackText={hero?.display_name.slice(0, 2) ?? "?"}
                    width={68}
                    height={32}
                    decorative
                  />
                </span>
                <span className="draft-mini-chip__role">
                  <RoleIcon position={slot.position} size={12} />
                  <span className="draft-mini-chip__role-label">{ROLE_NAMES[slot.position].short}</span>
                </span>
              </button>
            );
          })}
        </div>
        <span className="draft-mini-team__label">
          <span>Dire</span>
          <FactionEmblem side="dire" size={16} />
        </span>
      </div>
    </div>
  );

  return (
    <section className="draft-panel" aria-labelledby="draft-heading">
      <div className="draft-toolbar">
        <div className="draft-toolbar__title-group">
          <div className="draft-toolbar__heading-row">
            <h1 id="draft-heading">Draft</h1>
            <span
              className={`draft-count-pill measured ${filledCount === 10 ? "is-complete" : ""}`}
            >
              {filledCount}/10
            </span>
            {predicting ? (
              <span className="draft-predicting" role="status" aria-live="polite">
                <Loader2 size={13} className="spin-icon" aria-hidden="true" />
                <span>Updating…</span>
              </span>
            ) : null}
          </div>
          {!collapsed ? (
            <p className="draft-toolbar__sub">
              Pick 10 heroes across roles.
            </p>
          ) : null}
        </div>

        <div className="draft-toolbar__controls">
          <button
            type="button"
            className={`btn ${filledCount === 0 ? "btn--tinted" : ""}`}
            disabled={!vocabReady || predicting}
            onClick={onRandomDraft}
          >
            <Shuffle size={14} aria-hidden="true" />
            <span>Random draft</span>
          </button>

          {recentDrafts.length > 0 && vocabReady ? (
            <div className="recent-drafts-wrap" ref={recentWrapRef}>
              <button
                type="button"
                className={`btn btn--quiet ${recentOpen ? "is-open" : ""}`}
                aria-haspopup="menu"
                aria-expanded={recentOpen}
                onClick={() => setRecentOpen((prev) => !prev)}
              >
                <History size={14} aria-hidden="true" />
                <span>Recent</span>
              </button>
              {recentOpen ? (
                <div className="recent-drafts-popover" role="menu" aria-label="Recent drafts">
                  <div className="recent-drafts-popover__head">
                    <span>Recent drafts</span>
                    <button
                      type="button"
                      className="recent-drafts-clear"
                      onClick={() => {
                        onClearRecentDrafts();
                        setRecentOpen(false);
                      }}
                    >
                      <Trash2 size={12} aria-hidden="true" />
                      <span>Clear</span>
                    </button>
                  </div>
                  <div className="recent-drafts-list">
                    {recentDrafts.map((entry) => {
                      const radPct =
                        entry.radiantWinProb !== undefined
                          ? Math.round(entry.radiantWinProb * 100)
                          : null;
                      return (
                        <button
                          key={entry.id}
                          type="button"
                          role="menuitem"
                          className="recent-draft-item"
                          onClick={() => {
                            onLoadRecentDraft(entry);
                            setRecentOpen(false);
                          }}
                        >
                          <span className="recent-draft-item__side">
                            {entry.radiantIds.map((hid) => {
                              const h = heroesById[String(hid)];
                              return (
                                <span key={hid} className="recent-draft-item__thumb">
                                  <HeroPortraitImg
                                    src={h?.img}
                                    alt={h?.display_name ?? ""}
                                    fallbackText={h?.display_name.slice(0, 2) ?? "?"}
                                    width={26}
                                    height={15}
                                    decorative
                                  />
                                </span>
                              );
                            })}
                          </span>
                          <span className="recent-draft-item__mid measured">
                            {radPct !== null ? `${radPct}%` : "vs"}
                          </span>
                          <span className="recent-draft-item__side">
                            {entry.direIds.map((hid) => {
                              const h = heroesById[String(hid)];
                              return (
                                <span key={hid} className="recent-draft-item__thumb">
                                  <HeroPortraitImg
                                    src={h?.img}
                                    alt={h?.display_name ?? ""}
                                    fallbackText={h?.display_name.slice(0, 2) ?? "?"}
                                    width={26}
                                    height={15}
                                    decorative
                                  />
                                </span>
                              );
                            })}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              ) : null}
            </div>
          ) : null}

          {filledCount > 0 ? (
            <button
              type="button"
              className="btn"
              disabled={!vocabReady || predicting}
              onClick={onSwapSides}
              title="Swap Radiant and Dire rosters"
            >
              <ArrowLeftRight size={14} aria-hidden="true" />
              <span>Swap sides</span>
            </button>
          ) : null}

          <button
            type="button"
            className={`btn ${copiedLink ? "is-copied" : ""}`}
            disabled={!vocabReady || filledCount === 0}
            onClick={() => void handleCopyDraftLink()}
          >
            {copiedLink ? (
              <Check size={14} aria-hidden="true" />
            ) : (
              <Link2 size={14} aria-hidden="true" />
            )}
            <span>{copiedLink ? "Copied!" : "Copy draft link"}</span>
          </button>

          <button
            type="button"
            className="btn btn--quiet"
            disabled={!vocabReady || filledCount === 0 || predicting}
            onClick={onClearAll}
          >
            <RotateCcw size={14} aria-hidden="true" />
            <span>Reset</span>
          </button>

          {filledCount === 10 ? (
            <button
              type="button"
              className="btn btn--quiet draft-collapse-btn"
              aria-expanded={!collapsed}
              onClick={() => setCollapsed((prev) => !prev)}
            >
              {collapsed ? (
                <>
                  <ChevronDown size={14} aria-hidden="true" />
                  <span>Expand</span>
                </>
              ) : (
                <>
                  <ChevronUp size={14} aria-hidden="true" />
                  <span>Compact</span>
                </>
              )}
            </button>
          ) : null}
        </div>
      </div>

      {collapsed && filledCount === 10 ? (
        renderCollapsedStrip()
      ) : (
        <div className="teams-grid">
          <div className="team-column" aria-label="Radiant roster">
            <div className="team-column__head team-column__head--radiant">
              <div className="team-column__brand">
                <TeamLogoImg
                  src={activeLiveMatch?.radiantLogoUrl}
                  side="radiant"
                  size={18}
                />
                <h2 className="team-column__title">Radiant</h2>
                {activeLiveMatch && activeLiveMatch.radiantName !== "Radiant" ? (
                  <span className="team-column__pro-name">{activeLiveMatch.radiantName}</span>
                ) : null}
              </div>
              <span className="measured team-column__tag">
                {radiantSlots.filter((s) => s.heroId !== null).length}/5
              </span>
            </div>
            <div className="team-column__rows">{radiantSlots.map(renderSlotRow)}</div>
          </div>

          <div className="team-column" aria-label="Dire roster">
            <div className="team-column__head team-column__head--dire">
              <div className="team-column__brand">
                <TeamLogoImg
                  src={activeLiveMatch?.direLogoUrl}
                  side="dire"
                  size={18}
                />
                <h2 className="team-column__title">Dire</h2>
                {activeLiveMatch && activeLiveMatch.direName !== "Dire" ? (
                  <span className="team-column__pro-name">{activeLiveMatch.direName}</span>
                ) : null}
              </div>
              <span className="measured team-column__tag">
                {direSlots.filter((s) => s.heroId !== null).length}/5
              </span>
            </div>
            <div className="team-column__rows">{direSlots.map(renderSlotRow)}</div>
          </div>
        </div>
      )}
    </section>
  );
}
