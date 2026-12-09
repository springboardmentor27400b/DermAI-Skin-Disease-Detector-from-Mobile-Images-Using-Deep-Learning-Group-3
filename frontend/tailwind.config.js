/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './index.html',
    './src/**/*.{js,ts,jsx,tsx}',
  ],
  darkMode: ['selector', '[data-theme="dark"]'],
  theme: {
    extend: {
      colors: {
        emerald: {
          deep: '#145C46',
          forest: '#194B3B',
          sage: '#A8BFA8',
          mint: '#E5F1E8',
        },
        ivory: '#F8F6F0',
        charcoal: '#252D29',
        'muted-grey': '#78827C',
      },
      fontFamily: {
        sans: ['"Plus Jakarta Sans"', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['"JetBrains Mono"', 'monospace'],
      },
      borderRadius: {
        '2xl': '1.25rem',
        '3xl': '1.5rem',
      },
      animation: {
        'float-slow': 'floatSlow 6s ease-in-out infinite',
        'sheen': 'sheenSweep 3.4s ease-in-out infinite',
      },
      keyframes: {
        floatSlow: {
          '0%, 100%': { transform: 'translateY(0px)' },
          '50%': { transform: 'translateY(-6px)' },
        },
        sheenSweep: {
          '0%': { transform: 'translateX(-120%) skewX(-18deg)' },
          '55%, 100%': { transform: 'translateX(220%) skewX(-18deg)' },
        },
      },
    },
  },
  plugins: [],
};
