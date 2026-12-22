import type { CSSProperties } from "react";
import { ChevronRight, RefreshCw, Trophy } from "lucide-react";

import {
  formatGameClock,
  isLiveMatchInProgress,
  type LiveTournamentMatch,
} from "../data/liveMatches";
import type { HeroMeta } from "../types/oracle";
import { HeroPortraitImg } from "./HeroPortraitImg";
import { TeamLogoImg } from "./TeamLogoImg";

interface LiveTickerBarProps {
  matches: readonly LiveTournamentMatch[];
  loading: boolean;
  error: string | null;
  activeMatchId: string | null;
  heroesById: Record<string, HeroMeta>;
  onSelectMatch: (match: LiveTournamentMatch) => void;
  onOpenModal: () => void;
  onRefresh: () => void;
}

export function LiveTickerBar({
  matches,
  loading,
  error,
  activeMatchId,
  heroesById,
  onSelectMatch,
  onOpenModal,
  onRefresh,
}: LiveTickerBarProps) {
  const hasMatches = matches.length > 0;
  const repeatCount = hasMatches && matches.length < 3 ? Math.ceil(3 / matches.length) : 1;
  const segment: LiveTournamentMatch[] = [];
  if (hasMatches) {
    for (let r = 0; r < repeatCount; r++) {
      segment.push(...matches);
    }
  }
  const durationSec = Math.max(28, segment.length * 11);

  const renderCard = (match: LiveTournamentMatch, key: string, hiddenCopy: boolean) => {
    const isActive = activeMatchId === match.matchId;
    const inProgress = isLiveMatchInProgress(match);
    return (
      <button
        key={key}
        type="button"
        tabIndex={hiddenCopy ? -1 : 0}
        aria-hidden={hiddenCopy || undefined}
        className={`live-ticker-card${isActive ? " is-active" : ""}`}
        onClick={() => onSelectMatch(match)}
        title={`${match.radiantName} vs ${match.direName} — ${match.leagueName}`}
      >
        <div className="live-ticker-card__meta">
          <span className="live-ticker-card__tag">
            <Trophy size={10} aria-hidden="true" />
            <span>PRO MATCH</span>
          </span>
          <span className="live-ticker-card__league">{match.leagueName}</span>
        </div>

        <div className="live-ticker-card__center">
          <span className="live-ticker-card__team-wrap">
            <TeamLogoImg src={match.radiantLogoUrl} side="radiant" size={16} />
            <span className="live-ticker-card__team live-ticker-card__team--rad">
              {match.radiantName}
            </span>
          </span>

          {match.pickedCount > 0 ? (
            <span className="live-ticker-card__icons" aria-hidden="true">
              {match.radiantPlayers.map((p, idx) => {
                const hero = p?.heroId ? heroesById[String(p.heroId)] : undefined;
                if (!hero) return null;
                return (
                  <span key={idx} className="live-ticker-card__icon">
                    <HeroPortraitImg
                      src={hero.img}
                      alt={hero.display_name}
                      fallbackText={hero.display_name.slice(0, 2)}
                      width={22}
                      height={22}
                      decorative
                    />
                  </span>
                );
              })}
            </span>
          ) : null}

          <span className="live-ticker-card__score measured">
            <span className="is-rad">{match.radiantScore}</span>
            <span className="is-sep">:</span>
            <span className="is-dire">{match.direScore}</span>
          </span>

          {match.pickedCount > 0 ? (
            <span className="live-ticker-card__icons" aria-hidden="true">
              {match.direPlayers.map((p, idx) => {
                const hero = p?.heroId ? heroesById[String(p.heroId)] : undefined;
                if (!hero) return null;
                return (
                  <span key={idx} className="live-ticker-card__icon">
                    <HeroPortraitImg
                      src={hero.img}
                      alt={hero.display_name}
                      fallbackText={hero.display_name.slice(0, 2)}
                      width={22}
                      height={22}
                      decorative
                    />
                  </span>
                );
              })}
            </span>
          ) : null}

          <span className="live-ticker-card__team-wrap">
            <span className="live-ticker-card__team live-ticker-card__team--dire">
              {match.direName}
            </span>
            <TeamLogoImg src={match.direLogoUrl} side="dire" size={16} />
          </span>
        </div>

        <div className="live-ticker-card__status">
          <span className="live-ticker-card__clock measured">
            {match.isDraftComplete || inProgress ? formatGameClock(match.gameTimeSec) : "Draft"}
          </span>
          <span className="live-ticker-card__sub">
            {match.isDraftComplete ? "LIVE" : `${match.pickedCount}/10`}
          </span>
        </div>

        <div className="live-ticker-card__mobile-sub">
          <span className="live-ticker-card__mobile-league">{match.leagueName}</span>
          <span className="measured">
            {match.isDraftComplete
              ? `${formatGameClock(match.gameTimeSec)} · LIVE`
              : inProgress
                ? `${formatGameClock(match.gameTimeSec)} · ${match.pickedCount}/10`
                : `Draft ${match.pickedCount}/10`}
          </span>
        </div>
      </button>
    );
  };

  return (
    <div className="live-ticker" role="region" aria-label="Live tournament matches">
      <button
        type="button"
        className="live-ticker__lead"
        onClick={onOpenModal}
        title="Tournament matches"
      >
        <span className={`live-dot${hasMatches ? " is-active" : ""}`} aria-hidden="true" />
        <span className="live-ticker__live-label">LIVE</span>
        <span className="live-ticker__trophy-pill measured">
          <Trophy size={11} aria-hidden="true" />
          <span>{matches.length}</span>
        </span>
        <ChevronRight size={13} className="live-ticker__chev" aria-hidden="true" />
      </button>

      <div className="live-ticker__viewport">
        {hasMatches ? (
          <>
            <span className="live-ticker__fade live-ticker__fade--left" aria-hidden="true" />
            <div
              className="live-ticker__track live-ticker__track--marquee"
              style={{ "--ticker-duration": `${durationSec}s` } as CSSProperties}
            >
              <div className="live-ticker__group">
                {segment.map((match, idx) => renderCard(match, `a-${match.matchId}-${idx}`, false))}
              </div>
              <div className="live-ticker__group" aria-hidden="true">
                {segment.map((match, idx) => renderCard(match, `b-${match.matchId}-${idx}`, true))}
              </div>
            </div>
            <span className="live-ticker__fade live-ticker__fade--right" aria-hidden="true" />
          </>
        ) : (
          <div className="live-ticker__empty">
            {loading
              ? "Loading live tournaments…"
              : error
                ? error
                : "No live tournament matches right now"}
          </div>
        )}
      </div>

      <button
        type="button"
        className="live-ticker__refresh"
        onClick={onRefresh}
        disabled={loading}
        aria-label="Refresh live tournament matches"
        title="Refresh"
      >
        <RefreshCw size={14} className={loading ? "spin-icon" : ""} aria-hidden="true" />
      </button>
    </div>
  );
}
