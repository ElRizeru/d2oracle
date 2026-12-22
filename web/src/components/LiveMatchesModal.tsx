import { useEffect, useRef } from "react";
import { Eye, RefreshCw, Radio, Trophy, X } from "lucide-react";

import { ROLE_NAMES } from "../data/draftPresets";
import {
  formatGameClock,
  formatGoldLead,
  isLiveMatchInProgress,
  type LiveTournamentMatch,
} from "../data/liveMatches";
import type { HeroMeta, RolePosition } from "../types/oracle";
import { RoleIcon } from "./DotaIcons";
import { HeroPortraitImg } from "./HeroPortraitImg";
import { TeamLogoImg } from "./TeamLogoImg";

interface LiveMatchesModalProps {
  isOpen: boolean;
  matches: readonly LiveTournamentMatch[];
  loading: boolean;
  error: string | null;
  activeMatchId: string | null;
  heroesById: Record<string, HeroMeta>;
  onSelectMatch: (match: LiveTournamentMatch) => void;
  onRefresh: () => void;
  onClose: () => void;
}

export function LiveMatchesModal({
  isOpen,
  matches,
  loading,
  error,
  activeMatchId,
  heroesById,
  onSelectMatch,
  onRefresh,
  onClose,
}: LiveMatchesModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (isOpen && !dialog.open) {
      dialog.showModal();
    } else if (!isOpen && dialog.open) {
      dialog.close();
    }
  }, [isOpen]);

  return (
    <dialog
      ref={dialogRef}
      className="picker-dialog live-dialog"
      aria-labelledby="live-matches-title"
      onClose={onClose}
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === dialogRef.current) {
          onClose();
        }
      }}
    >
      <div className="live-dialog__shell">
        <div className="picker-dialog__header">
          <div className="live-dialog__title-wrap">
            <span className="live-dialog__kicker">
              <span className="live-dot" aria-hidden="true" />
              <span>Live Tournaments</span>
            </span>
            <h3 id="live-matches-title" className="live-dialog__title">
              Pro Matches
              {matches.length > 0 ? (
                <span className="live-dialog__count measured">{matches.length}</span>
              ) : null}
            </h3>
          </div>
          <div className="live-dialog__head-actions">
            <button
              type="button"
              className="btn btn--quiet btn--sm"
              onClick={onRefresh}
              disabled={loading}
              aria-label="Refresh live tournament matches"
            >
              <RefreshCw size={13} className={loading ? "spin-icon" : ""} aria-hidden="true" />
              <span>Refresh</span>
            </button>
            <button
              type="button"
              className="btn btn--icon"
              onClick={onClose}
              aria-label="Close live tournament matches"
            >
              <X size={16} aria-hidden="true" />
            </button>
          </div>
        </div>

        <div className="live-dialog__body">
          {loading && matches.length === 0 ? (
            <div className="live-skeleton-list" aria-busy="true">
              {Array.from({ length: 3 }).map((_, i) => (
                <div key={i} className="live-card live-card--skeleton" />
              ))}
            </div>
          ) : error && matches.length === 0 ? (
            <div className="live-empty-state" role="alert">
              <Radio size={20} aria-hidden="true" />
              <p className="live-empty-state__title">Live feed unavailable</p>
              <button type="button" className="btn btn--tinted" onClick={onRefresh}>
                <RefreshCw size={13} aria-hidden="true" />
                <span>Try again</span>
              </button>
            </div>
          ) : matches.length === 0 ? (
            <div className="live-empty-state">
              <Trophy size={20} aria-hidden="true" />
              <p className="live-empty-state__title">No live tournament matches right now</p>
              <button type="button" className="btn btn--quiet" onClick={onRefresh}>
                <RefreshCw size={13} aria-hidden="true" />
                <span>Refresh</span>
              </button>
            </div>
          ) : (
            <div className="live-matches-list">
              {matches.map((match) => {
                const lead = formatGoldLead(match.radiantLead);
                const isActive = activeMatchId === match.matchId;
                const inProgress = isLiveMatchInProgress(match);
                return (
                  <button
                    key={match.matchId}
                    type="button"
                    className={`live-card live-card--pro ${isActive ? "is-active" : ""}`}
                    onClick={() => onSelectMatch(match)}
                  >
                    <div className="live-card__meta">
                      <span className="live-card__league">
                        <Trophy size={12} aria-hidden="true" />
                        <span>{match.leagueName}</span>
                      </span>
                      <div className="live-card__badges">
                        {match.isDraftComplete ? (
                          <span className="live-card__clock measured">
                            {formatGameClock(match.gameTimeSec)}
                          </span>
                        ) : inProgress ? (
                          <span className="live-card__clock measured">
                            {formatGameClock(match.gameTimeSec)} · {match.pickedCount}/10
                          </span>
                        ) : (
                          <span className="live-card__drafting measured">
                            Drafting {match.pickedCount}/10
                          </span>
                        )}
                        {match.spectators > 0 ? (
                          <span className="live-card__spec measured" title="Spectators">
                            <Eye size={12} aria-hidden="true" />
                            <span>{match.spectators.toLocaleString("en-US")}</span>
                          </span>
                        ) : null}
                      </div>
                    </div>

                    <div className="live-card__scorebar">
                      <div className="live-card__side-title live-card__side-title--rad">
                        <TeamLogoImg src={match.radiantLogoUrl} side="radiant" size={18} />
                        <span className="live-card__team-name">{match.radiantName}</span>
                      </div>
                      <div className="live-card__center live-card__center--inline">
                        <div className="live-card__score measured">
                          <span className="live-card__score-rad">{match.radiantScore}</span>
                          <span className="live-card__score-sep">:</span>
                          <span className="live-card__score-dire">{match.direScore}</span>
                        </div>
                        <span className={`live-card__lead live-card__lead--${lead.side} measured`}>
                          {lead.label}
                        </span>
                      </div>
                      <div className="live-card__side-title live-card__side-title--dire">
                        <span className="live-card__team-name">{match.direName}</span>
                        <TeamLogoImg src={match.direLogoUrl} side="dire" size={18} />
                      </div>
                    </div>

                    <div className="live-card__rosters">
                      {(
                        [
                          { side: "radiant", players: match.radiantPlayers },
                          { side: "dire", players: match.direPlayers },
                        ] as const
                      ).map(({ side, players }) => (
                        <div key={side} className={`live-card__roster live-card__roster--${side}`}>
                          {([1, 2, 3, 4, 5] as RolePosition[]).map((pos, idx) => {
                            const p = players[idx];
                            const hero = p?.heroId ? heroesById[String(p.heroId)] : undefined;
                            const roleName = ROLE_NAMES[pos].full;
                            const title = hero
                              ? `${roleName}: ${hero.display_name}${p?.name ? ` (${p.name})` : ""}`
                              : `${roleName}: ${p?.name || (inProgress ? "Unavailable" : "Draft")}`;
                            return (
                              <div key={pos} className="live-roster-slot" title={title}>
                                <span
                                  className={`live-roster-slot__portrait ${hero ? "is-picked" : "is-empty"}`}
                                >
                                  {hero ? (
                                    <HeroPortraitImg
                                      src={hero.img}
                                      alt={hero.display_name}
                                      fallbackText={hero.display_name.slice(0, 2)}
                                      width={60}
                                      height={34}
                                      decorative
                                    />
                                  ) : (
                                    <span className="live-roster-slot__draft">
                                      {inProgress ? "—" : "DRAFT"}
                                    </span>
                                  )}
                                  <span className="live-roster-slot__role" aria-hidden="true">
                                    <RoleIcon position={pos} size={11} />
                                  </span>
                                </span>
                                <span className="live-roster-slot__player">
                                  {p?.name || hero?.display_name || ROLE_NAMES[pos].short}
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      ))}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </dialog>
  );
}
