// The browser's scene view applies the scene's updates one at a time, in the order the server
// sent them (see update_order.py). The component lungscope-updates-in-order, put into the view,
// makes the view start an update only once the update before it is applied and drawn.
(function () {
  "use strict";

  // ms: an update that has taken this long holds up the next one no longer, so that an update
  // that never ends cannot stop all later ones
  const WAIT = 10000;

  function settled(promise, ms) {
    // a promise that resolves once ``promise`` settles, or after ``ms``
    return new Promise((resolve) => {
      const timer = setTimeout(resolve, ms);
      promise.then(
        () => {},
        (error) => console.error("LungScope: a scene update failed", error),
      ).finally(() => {
        clearTimeout(timer);
        resolve();
      });
    });
  }

  function inOrder(view, wait = WAIT) {
    // ``view`` is what trame-vtk's vtk-sync-view provides as "view"; it applies every update it
    // gets (published changes, or a full scene) with updateViewState, which resolves once the
    // update's arrays are fetched, applied and drawn
    if (!view || typeof view.updateViewState !== "function") {
      console.warn("LungScope: no trame-vtk view to apply its updates in order");
      return;
    }
    if (view.lungscopeInOrder) {
      return;
    }
    const apply = view.updateViewState.bind(view);
    let previous = Promise.resolve();
    view.updateViewState = (state) => {
      const applied = previous.then(() => apply(state));
      previous = previous.then(() => settled(applied, wait)); // from when the update starts
      return applied;
    };
    view.lungscopeInOrder = true;
  }

  window.lungscope_update_order = {
    inOrder,
    install(app) {
      app.component("lungscope-updates-in-order", {
        setup() {
          inOrder(window.Vue.inject("view", null));
          return () => null;
        },
      });
    },
  };
})();
