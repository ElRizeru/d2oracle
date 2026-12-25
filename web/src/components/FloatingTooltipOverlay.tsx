import {
  Fragment,
  forwardRef,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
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
  anchorEl: HTMLElement;
  x: number;
  yTop: number;
  yBottom: number;
  pinnedByTouch: boolean;
}

export interface FloatingTooltipHandle {
  showFromElement: (el: HTMLElement, data: TooltipPayload) => void;
  toggleFromTouch: (el: HTMLElement, data: TooltipPayload) => void;
  hide: () => void;
}

const VIEWPORT_MARGIN = 10;
const STICKY_HEADER_CLEARANCE = 62;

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
    const tipRef = useRef<HTMLDivElement | null>(null);
    const [coords, setCoords] = useState<{ left: number; top: number; below: boolean } | null>(
      null,
    );

    useImperativeHandle(
      ref,
      () => ({
        showFromElement(el: HTMLElement, data: TooltipPayload) {
          const rect = el.getBoundingClientRect();
          setTooltip({
            ...data,
            anchorEl: el,
            x: rect.left + rect.width / 2,
            yTop: rect.top,
            yBottom: rect.bottom,
            pinnedByTouch: false,
          });
        },
        toggleFromTouch(el: HTMLElement, data: TooltipPayload) {
          setTooltip((prev) => {
            if (prev && prev.pinnedByTouch && prev.anchorEl === el) {
              return null;
            }
            const rect = el.getBoundingClientRect();
            return {
              ...data,
              anchorEl: el,
              x: rect.left + rect.width / 2,
              yTop: rect.top,
              yBottom: rect.bottom,
              pinnedByTouch: true,
            };
          });
        },
        hide() {
          setTooltip((prev) => (prev?.pinnedByTouch ? prev : null));
        },
      }),
      [],
    );

    useLayoutEffect(() => {
      if (!tooltip || typeof window === "undefined") {
        setCoords(null);
        return;
      }
      const el = tipRef.current;
      const tipWidth = el ? el.offsetWidth : tooltip.talents?.length ? 520 : 280;
      const tipHeight = el ? el.offsetHeight : tooltip.talents?.length ? 190 : 84;

      const halfWidth = Math.min(tipWidth / 2 + VIEWPORT_MARGIN, window.innerWidth / 2);
      const clampedX = Math.max(halfWidth, Math.min(window.innerWidth - halfWidth, tooltip.x));

      const spaceAbove = tooltip.yTop - STICKY_HEADER_CLEARANCE;
      const spaceBelow = window.innerHeight - tooltip.yBottom - VIEWPORT_MARGIN;
      const below = spaceAbove < tipHeight + 8 && spaceBelow >= spaceAbove;
      const rawTop = below ? tooltip.yBottom + 8 : tooltip.yTop - 8;
      const clampedTop = below
        ? Math.min(rawTop, Math.max(STICKY_HEADER_CLEARANCE, window.innerHeight - tipHeight - VIEWPORT_MARGIN))
        : Math.max(STICKY_HEADER_CLEARANCE + tipHeight, rawTop);

      setCoords({ left: clampedX, top: clampedTop, below });
    }, [tooltip]);

    useEffect(() => {
      if (!tooltip) return;
      const clear = () => setTooltip(null);
      const onKeyDown = (e: KeyboardEvent) => {
        if (e.key === "Escape") {
          setTooltip(null);
        }
      };
      const onPointerDown = (e: PointerEvent) => {
        const target = e.target as Node | null;
        if (target && tooltip.anchorEl.contains(target)) {
          return;
        }
        setTooltip(null);
      };
      window.addEventListener("scroll", clear, { passive: true, capture: true });
      window.addEventListener("resize", clear, { passive: true });
      window.addEventListener("keydown", onKeyDown);
      document.addEventListener("pointerdown", onPointerDown);
      return () => {
        window.removeEventListener("scroll", clear, true);
        window.removeEventListener("resize", clear);
        window.removeEventListener("keydown", onKeyDown);
        document.removeEventListener("pointerdown", onPointerDown);
      };
    }, [tooltip]);

    if (!tooltip || typeof window === "undefined") {
      return null;
    }

    const hasTalents = Boolean(tooltip.talents && tooltip.talents.length > 0);
    const placeBelow = coords ? coords.below : tooltip.yTop < (hasTalents ? 230 : 140);
    const fallbackHalf = Math.min(hasTalents ? 270 : 150, window.innerWidth / 2);
    const left = coords
      ? coords.left
      : Math.max(fallbackHalf, Math.min(window.innerWidth - fallbackHalf, tooltip.x));
    const top = coords ? coords.top : placeBelow ? tooltip.yBottom + 8 : tooltip.yTop - 8;

    return (
      <div
        ref={tipRef}
        className={`floating-tip ${placeBelow ? "is-below" : "is-above"} ${hasTalents ? "floating-tip--talents" : ""}`}
        role="tooltip"
        style={{ left: `${left}px`, top: `${top}px` }}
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
