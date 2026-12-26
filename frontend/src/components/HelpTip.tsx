import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { HelpCircle } from 'lucide-react';

interface HelpTipProps {
  title: string;
  children: ReactNode;
  align?: 'left' | 'right';
  label?: string;
}

/**
 * Compact '?' hover/click popover rendered via Portal with viewport clamping
 * so it is never clipped by overflow:hidden panels or scroll sidebars.
 */
export function HelpTip({ title, children, align = 'right', label }: HelpTipProps) {
  const [hovered, setHovered] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number }>({ top: 0, left: 0 });
  const btnRef = useRef<HTMLButtonElement | null>(null);
  const popRef = useRef<HTMLDivElement | null>(null);

  const updatePosition = useCallback(() => {
    const el = btnRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const popW = 290;
    let left = align === 'left' ? rect.left : rect.right - popW;
    left = Math.max(10, Math.min(left, window.innerWidth - popW - 10));
    const spaceBelow = window.innerHeight - rect.bottom;
    const top = spaceBelow < 150 ? Math.max(10, rect.top - 135) : rect.bottom + 6;
    setPos({ top, left });
  }, [align]);

  useEffect(() => {
    if (!pinned) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (btnRef.current?.contains(target) || popRef.current?.contains(target)) return;
      setPinned(false);
    };
    window.addEventListener('mousedown', onDown);
    return () => window.removeEventListener('mousedown', onDown);
  }, [pinned]);

  const open = hovered || pinned;

  useEffect(() => {
    if (!open) return;
    updatePosition();
    window.addEventListener('scroll', updatePosition, true);
    window.addEventListener('resize', updatePosition);
    return () => {
      window.removeEventListener('scroll', updatePosition, true);
      window.removeEventListener('resize', updatePosition);
    };
  }, [open, updatePosition]);

  return (
    <span
      className="help-tip-wrap"
      onMouseEnter={() => {
        updatePosition();
        setHovered(true);
      }}
      onMouseLeave={() => setHovered(false)}
    >
      <button
        ref={btnRef}
        type="button"
        className={`help-tip-btn ${pinned ? 'pinned' : ''}`}
        aria-label={title}
        onClick={(e) => {
          e.stopPropagation();
          updatePosition();
          setPinned((p) => !p);
        }}
      >
        <HelpCircle size={12} />
        {label && <span>{label}</span>}
      </button>
      {open &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={popRef}
            className="help-tip-popover"
            role="tooltip"
            style={{ top: pos.top, left: pos.left }}
            onMouseEnter={() => setHovered(true)}
            onMouseLeave={() => setHovered(false)}
          >
            <div className="help-tip-title">{title}</div>
            <div className="help-tip-body">{children}</div>
          </div>,
          document.body
        )}
    </span>
  );
}

interface TermTipProps {
  title?: string;
  tip: ReactNode;
  children: ReactNode;
  align?: 'left' | 'right';
  underline?: boolean;
  className?: string;
}

/**
 * Unobtrusive hover tooltip that wraps a label, metric, or control directly
 * with a subtle dotted underline (no extra '?' button clutter) and renders
 * via Portal with viewport clamping and smart above/below placement.
 */
export function TermTip({
  title,
  tip,
  children,
  align = 'left',
  underline = true,
  className,
}: TermTipProps) {
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ left: number; top?: number; bottom?: number }>({ left: 0, top: 0 });
  const wrapRef = useRef<HTMLSpanElement | null>(null);

  const updatePos = useCallback(() => {
    const el = wrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const popW = 280;
    let left = align === 'left' ? rect.left : rect.right - popW;
    left = Math.max(10, Math.min(left, window.innerWidth - popW - 10));
    const spaceBelow = window.innerHeight - rect.bottom;
    if (spaceBelow < 140 && rect.top > 120) {
      setPos({ left, bottom: Math.max(10, window.innerHeight - rect.top + 6) });
    } else {
      setPos({ left, top: rect.bottom + 6 });
    }
  }, [align]);

  useEffect(() => {
    if (!open) return;
    updatePos();
    const onScroll = () => setOpen(false);
    window.addEventListener('scroll', onScroll, true);
    window.addEventListener('resize', updatePos);
    return () => {
      window.removeEventListener('scroll', onScroll, true);
      window.removeEventListener('resize', updatePos);
    };
  }, [open, updatePos]);

  return (
    <span
      ref={wrapRef}
      className={`${underline ? 'term-tip' : 'term-tip-plain'}${className ? ` ${className}` : ''}`}
      onMouseEnter={() => {
        updatePos();
        setOpen(true);
      }}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => {
        updatePos();
        setOpen(true);
      }}
      onBlur={() => setOpen(false)}
    >
      {children}
      {open &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            className="help-tip-popover term-tip-popover"
            role="tooltip"
            style={{
              left: pos.left,
              ...(pos.top !== undefined ? { top: pos.top } : {}),
              ...(pos.bottom !== undefined ? { bottom: pos.bottom } : {}),
            }}
          >
            {title && <div className="help-tip-title">{title}</div>}
            <div className="help-tip-body">{tip}</div>
          </div>,
          document.body
        )}
    </span>
  );
}
