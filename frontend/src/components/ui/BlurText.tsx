import React from 'react';

interface BlurTextProps {
  text: string;
  className?: string;
  delayMs?: number;
  highlightWords?: string[];
}

/**
 * ReactBits-inspired staggered word reveal with gentle blur-to-crisp settle.
 * Respects prefers-reduced-motion cleanly via index.css media rules.
 */
export const BlurText: React.FC<BlurTextProps> = ({
  text,
  className = '',
  delayMs = 55,
  highlightWords = [],
}) => {
  const words = text.split(' ');
  const highlightSet = new Set(highlightWords.map((w) => w.toLowerCase()));

  return (
    <span className={`inline-flex flex-wrap gap-x-[0.26em] ${className}`}>
      {words.map((word, idx) => {
        const clean = word.replace(/[.,!?;:]/g, '').toLowerCase();
        const isHighlighted = highlightSet.has(clean);
        return (
          <span
            key={`${word}-${idx}`}
            className={`rb-blur-word ${isHighlighted ? 'rb-gradient-word' : ''}`}
            style={{ animationDelay: `${idx * delayMs}ms` }}
          >
            {word}
          </span>
        );
      })}
    </span>
  );
};
