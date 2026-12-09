import React from 'react';

interface ShinyButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'subtle';
  children: React.ReactNode;
}

/**
 * Uiverse-inspired luminous CTA button with subtle light-sweep sheen
 * and smooth clinical emerald depth transitions.
 */
export const ShinyButton: React.FC<ShinyButtonProps> = ({
  variant = 'primary',
  children,
  className = '',
  ...rest
}) => {
  const baseClass =
    variant === 'primary'
      ? 'btn-primary uiverse-shiny-btn'
      : variant === 'secondary'
      ? 'btn-secondary'
      : 'btn-glow-secondary';

  return (
    <button className={`${baseClass} ${className}`} {...rest}>
      {variant === 'primary' && <span className="uiverse-sheen" aria-hidden="true" />}
      <span className="inline-flex items-center gap-2 relative z-[1]">{children}</span>
    </button>
  );
};
