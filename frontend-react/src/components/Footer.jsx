export default function Footer() {
  return (
    <footer className="app-footer">
      <div className="footer-container">
        <div className="footer-left">
          <span className="footer-brand">DermAI</span>
          <span className="footer-disclaimer-text">
            Research prototype for decision support. Not for medical diagnosis.
          </span>
        </div>
        <div className="footer-right">
          <a
            href="http://127.0.0.1:8000/docs"
            target="_blank"
            rel="noopener noreferrer"
            className="footer-link"
          >
            API Documentation ↗
          </a>
        </div>
      </div>
    </footer>
  )
}
