import {
  Fragment,
  forwardRef,
  useEffect,
  useImperativeHandle,
  useState,
  type ReactNode,
} from "react";

import type { AbilitySlotColorKey } from "../data/abilityDisplay";
import type { TalentChoice } from "../types/oracle";
import { TalentTreeGlyph } from "./DotaIcons";

export interface TooltipPayload {
  kicker?: string;
  title?: string;
  detail?: string;
  skillBadge?: string;
  skillColorKey?: AbilitySlotColorKey;
  skillLevels?: readonly number[];
  talents?: readonly TalentChoice[];
}

interface TooltipData extends TooltipPayload {
  x: number;
  yTop: number;
  yBottom: number;
}

export interface FloatingTooltipHandle {
  showFromElement: (el: HTMLElement, data: TooltipPayload) => void;
  hide: () => void;
}

export function renderSlashBreakText(text: string): ReactNode {
  if (!text.includes("/")) {
    return text;
  }
  const parts = text.split("/");
  return parts.map((part, idx) => (
    <Fragment key={`${idx}-${part}`}>
      {part}
      {idx < parts.length - 1 ? (
        <>
          /<wbr />
        </>
      ) : null}
    </Fragment>
  ));
}

export const FloatingTooltipOverlay = forwardRef<FloatingTooltipHandle>(
  function FloatingTooltipOverlay(_props, ref) {
    const [tooltip, setTooltip] = useState<TooltipData | null>(null);

    useImperativeHandle(
      ref,
      () => ({
        showFromElement(el: HTMLElement, data: TooltipPayload) {
          const rect = el.getBoundingClientRect();
          setTooltip({
            ...data,
            x: rect.left + rect.width / 2,
            yTop: rect.top,
            yBottom: rect.bottom,
          });
        },
        hide() {
          setTooltip(null);
        },
      }),
      [],
    );

    useEffect(() => {
      if (!tooltip) return;
      const clear = () => setTooltip(null);
      const onKeyDown = (e: KeyboardEvent) => {
        if (e.key === "Escape") {
          setTooltip(null);
        }
      };
      window.addEventListener("scroll", clear, { passive: true, capture: true });
      window.addEventListener("resize", clear, { passive: true });
      window.addEventListener("keydown", onKeyDown);
      return () => {
        window.removeEventListener("scroll", clear, true);
        window.removeEventListener("resize", clear);
        window.removeEventListener("keydown", onKeyDown);
      };
    }, [tooltip]);

    if (!tooltip || typeof window === "undefined") {
      return null;
    }

    const hasTalents = Boolean(tooltip.talents && tooltip.talents.length > 0);
    const placeBelow = tooltip.yTop < (hasTalents ? 150 : 90);
    const desiredPad = hasTalents ? 260 : 135;
    const halfPad = Math.min(desiredPad, window.innerWidth / 2);
    const clampedX = Math.max(halfPad, Math.min(window.innerWidth - halfPad, tooltip.x));
    const anchorY = placeBelow ? tooltip.yBottom + 8 : tooltip.yTop - 8;

    return (
      <div
        className={`floating-tip ${placeBelow ? "is-below" : "is-above"} ${hasTalents ? "floating-tip--talents" : ""}`}
        role="tooltip"
        style={{ left: `${clampedX}px`, top: `${anchorY}px` }}
      >
        {tooltip.kicker ? (
          <span className="floating-tip__kicker measured">{tooltip.kicker}</span>
        ) : null}
        {tooltip.title ? (
          <div className="floating-tip__head">
            {tooltip.skillBadge ? (
              <span
                className={`ability-matrix__key ability-matrix__key--${tooltip.skillColorKey ?? "q"} measured`}
              >
                {tooltip.skillBadge}
              </span>
            ) : null}
            <span className="floating-tip__title">{tooltip.title}</span>
          </div>
        ) : null}
        {tooltip.detail ? (
          <span className="floating-tip__detail measured">{tooltip.detail}</span>
        ) : null}
        {tooltip.skillLevels !== undefined ? (
          tooltip.skillLevels.length > 0 ? (
            <div className="floating-skill-levels">
              <span className="floating-skill-levels__label">Leveled at</span>
              <div className="floating-skill-levels__pills">
                {tooltip.skillLevels.map((lvl) => (
                  <span
                    key={lvl}
                    className={`floating-lvl-pill measured ${lvl <= 6 ? "is-early" : ""}`}
                  >
                    {lvl}
                  </span>
                ))}
              </div>
            </div>
          ) : (
            <span className="floating-tip__muted">Not leveled</span>
          )
        ) : null}
        {hasTalents && tooltip.talents ? (
          <div className="floating-talent-grid">
            {tooltip.talents.map((tal, idx) => {
              const leftOpt = tal.options[0];
              const rightOpt = tal.options[1];
              const rowStyle = { gridRow: idx + 1 };
              return (
                <Fragment key={tal.tier}>
                  <span
                    style={{ ...rowStyle, gridColumn: 1 }}
                    className={`floating-talent-text is-left ${leftOpt?.chosen ? "is-chosen" : "is-unchosen"}`}
                  >
                    {leftOpt ? renderSlashBreakText(leftOpt.displayName) : "—"}
                  </span>
                  <span
                    style={{ ...rowStyle, gridColumn: 3 }}
                    className={`floating-talent-text is-right ${rightOpt?.chosen ? "is-chosen" : "is-unchosen"}`}
                  >
                    {rightOpt ? renderSlashBreakText(rightOpt.displayName) : "—"}
                  </span>
                </Fragment>
              );
            })}
            <div className="floating-talent-center">
              <TalentTreeGlyph talents={tooltip.talents} size={74} />
            </div>
          </div>
        ) : null}
      </div>
    );
  },
);
