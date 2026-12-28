import ErrorBoundary from "./components/ErrorBoundary.jsx";
import { useJson } from "./lib/useJson.js";
import ResearchLab from "./sections/ResearchLab.jsx";

export default function App() {
  const research = useJson("research.json"); // FHWA TMAS forecasting experiment

  return (
    <>
      <a className="skip-link" href="#main">Skip to content</a>
      <header className="site-header">
        <div className="header-inner">
          <a className="brand" href="#main">
            <span>
              <span className="brand-name">Massachusetts Traffic Forecasting</span>
              <span className="brand-place">Independent student research project</span>
            </span>
          </a>
        </div>
      </header>

      <main id="main">
        <ErrorBoundary>
          <ResearchLab state={research} />
        </ErrorBoundary>
      </main>

      <footer className="site-footer">
        <p>
          An independent student research project. Every number is calculated from public traffic counts published by the
          Federal Highway Administration. It is not an official tool, and it supports, rather than replaces, the judgement of
          transportation professionals.
        </p>
      </footer>
    </>
  );
}
