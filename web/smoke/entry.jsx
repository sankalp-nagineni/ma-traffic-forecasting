// Renders the app's page and its panels to HTML on the server, using the real generated
// bundles. Built by `npm run test:render`; checked by smoke/render.test.js.
import { renderToString } from "react-dom/server";

import App from "../src/App.jsx";
import ResearchLab from "../src/sections/ResearchLab.jsx";
import { PredictionView } from "../src/sections/TrafficPredictions.jsx";

export function renderAll(research) {
  const ready = { status: "ready", data: research, error: null };
  const unfinished = { status: "ready", data: { ...research, status: "in_progress", results: null }, error: null };
  return {
    app: renderToString(<App />),
    research: renderToString(<ResearchLab state={ready} />),
    researchUnfinished: renderToString(<ResearchLab state={unfinished} />),
    researchMissing: renderToString(<ResearchLab state={{ status: "error", data: null, error: "research.json: HTTP 404" }} />),
  };
}

/** The Traffic predictions panel for one road file and date (no network: the data is passed in). */
export function renderPrediction({ roads, roadInfo, road, date, loading = false, error = false }) {
  const noop = () => {};
  return renderToString(
    <PredictionView roads={roads} roadInfo={roadInfo} road={road} date={date} onRoad={noop} onDate={noop} loading={loading} error={error} />,
  );
}
