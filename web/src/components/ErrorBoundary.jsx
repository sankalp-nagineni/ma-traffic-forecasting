import { Component } from "react";

import StateMessage from "./StateMessage.jsx";

/** If a section crashes while rendering, show the error there instead of a blank page. */
export default class ErrorBoundary extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <StateMessage kind="error" title="This section could not be displayed.">
          {String(this.state.error.message ?? this.state.error)}. The other sections still work.
        </StateMessage>
      );
    }
    return this.props.children;
  }
}
