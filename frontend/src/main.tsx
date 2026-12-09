import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import './index.css';

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

class RootErrorBoundary extends React.Component<{ children: React.ReactNode }, ErrorBoundaryState> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, errorMessage: error?.message || 'Unexpected rendering error.' };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('DermAI RootErrorBoundary caught render error:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#0B0F0E] text-[#F1F5F3] flex items-center justify-center p-6">
          <div className="max-w-lg w-full rounded-2xl bg-[#121816] border border-[#CF566E]/45 p-6 space-y-4">
            <h1 className="text-lg font-extrabold text-[#F59AAA]">Unable to Render DermAI View</h1>
            <p className="text-xs text-[#B7C4BD] leading-relaxed">
              A component error occurred while rendering this view: <code className="text-[#F1F5F3]">{this.state.errorMessage}</code>
            </p>
            <button
              type="button"
              onClick={() => {
                this.setState({ hasError: false, errorMessage: '' });
                window.location.reload();
              }}
              className="px-4 py-2 rounded-xl bg-[#173F35] text-white text-xs font-bold border border-[#2BB686]/40"
            >
              Reload Page
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

ReactDOM.createRoot(document.getElementById('root') as HTMLElement).render(
  <React.StrictMode>
    <RootErrorBoundary>
      <App />
    </RootErrorBoundary>
  </React.StrictMode>
);
