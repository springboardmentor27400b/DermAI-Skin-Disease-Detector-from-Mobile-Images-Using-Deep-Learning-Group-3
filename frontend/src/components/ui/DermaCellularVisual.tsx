import React from 'react';

interface DermaCellularVisualProps {
  variant?: 'auth' | 'saliency' | 'cellular';
  className?: string;
}

/**
 * High-DPI vector scientific visual representing epidermal cellular layers,
 * polarized optical reticles, and Grad-CAM neural attention contours.
 * Uses strictly the Deep Emerald / Forest / Sage / Mint / Ivory palette.
 */
export const DermaCellularVisual: React.FC<DermaCellularVisualProps> = ({
  variant = 'cellular',
  className = '',
}) => {
  if (variant === 'auth') {
    return (
      <svg
        viewBox="0 0 480 600"
        className={`w-full h-full ${className}`}
        preserveAspectRatio="xMidYMid slice"
        aria-hidden="true"
      >
        <defs>
          <radialGradient id="authCore" cx="50%" cy="44%" r="55%">
            <stop offset="0%" stopColor="#A8BFA8" stopOpacity="0.45" />
            <stop offset="50%" stopColor="#173F35" stopOpacity="0.88" />
            <stop offset="100%" stopColor="#112A22" stopOpacity="1" />
          </radialGradient>
          <linearGradient id="mintRing" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#EDF3EE" stopOpacity="0.8" />
            <stop offset="100%" stopColor="#A8BFA8" stopOpacity="0.18" />
          </linearGradient>
        </defs>

        <rect width="480" height="600" fill="url(#authCore)" />

        {/* Subtle geometric telemetry grid */}
        <g stroke="#EDF3EE" strokeOpacity="0.08" strokeWidth="1">
          {Array.from({ length: 12 }).map((_, i) => (
            <line key={`h-${i}`} x1="0" y1={i * 55} x2="480" y2={i * 55} />
          ))}
          {Array.from({ length: 9 }).map((_, i) => (
            <line key={`v-${i}`} x1={i * 60} y1="0" x2={i * 60} y2="600" />
          ))}
        </g>

        {/* Concentric optical dermoscopy rings */}
        <circle cx="240" cy="240" r="190" fill="none" stroke="url(#mintRing)" strokeWidth="1.2" strokeDasharray="6 6" />
        <circle cx="240" cy="240" r="142" fill="none" stroke="#EDF3EE" strokeOpacity="0.28" strokeWidth="1.5" />
        <circle cx="240" cy="240" r="96" fill="none" stroke="#A8BFA8" strokeOpacity="0.45" strokeWidth="1" />

        {/* Organic cellular clusters */}
        <g fill="#EDF3EE" fillOpacity="0.1" stroke="#EDF3EE" strokeOpacity="0.32" strokeWidth="1.2">
          <ellipse cx="240" cy="240" rx="68" ry="54" transform="rotate(-14 240 240)" />
          <ellipse cx="244" cy="236" rx="44" ry="34" fill="#A8BFA8" fillOpacity="0.2" strokeDasharray="4 4" />
          <circle cx="152" cy="184" r="22" />
          <circle cx="328" cy="196" r="18" />
          <circle cx="164" cy="316" r="16" />
          <circle cx="318" cy="306" r="26" />
          <circle cx="240" cy="110" r="12" />
        </g>

        {/* Molecular bond vectors */}
        <g stroke="#EDF3EE" strokeOpacity="0.35" strokeWidth="1">
          <line x1="240" y1="240" x2="152" y2="184" />
          <line x1="240" y1="240" x2="328" y2="196" />
          <line x1="240" y1="240" x2="164" y2="316" />
          <line x1="240" y1="240" x2="318" y2="306" />
          <line x1="240" y1="240" x2="240" y2="110" />
        </g>

        <circle cx="240" cy="240" r="8" fill="#EDF3EE" fillOpacity="0.9" />
      </svg>
    );
  }

  return (
    <svg
      viewBox="0 0 320 200"
      className={`w-full h-auto ${className}`}
      aria-label="Epidermal cellular structure and neural attention contour visualization"
    >
      <defs>
        <radialGradient id="lesionFocus" cx="52%" cy="48%" r="42%">
          <stop offset="0%" stopColor="#173F35" stopOpacity="0.88" />
          <stop offset="55%" stopColor="#194B3B" stopOpacity="0.45" />
          <stop offset="100%" stopColor="#EDF3EE" stopOpacity="0.06" />
        </radialGradient>
      </defs>
      <rect x="2" y="2" width="316" height="196" rx="18" fill="#F7F5EF" stroke="#A8BFA8" strokeOpacity="0.6" strokeWidth="1.5" />
      <g stroke="#173F35" strokeOpacity="0.09" strokeWidth="1">
        <line x1="40" y1="16" x2="40" y2="184" />
        <line x1="160" y1="16" x2="160" y2="184" />
        <line x1="280" y1="16" x2="280" y2="184" />
        <line x1="16" y1="100" x2="304" y2="100" />
      </g>
      <circle cx="160" cy="100" r="76" fill="none" stroke="#A8BFA8" strokeWidth="1.2" strokeDasharray="5 4" />
      <circle cx="160" cy="100" r="54" fill="url(#lesionFocus)" />
      <path
        d="M126 98 C126 72, 192 66, 196 102 C200 132, 134 134, 126 98 Z"
        fill="none"
        stroke="#173F35"
        strokeWidth="2.2"
        strokeDasharray="6 4"
      />
      <circle cx="164" cy="96" r="14" fill="#EDF3EE" fillOpacity="0.45" stroke="#173F35" strokeWidth="1.5" />
      <circle cx="164" cy="96" r="4" fill="#173F35" />
    </svg>
  );
};
