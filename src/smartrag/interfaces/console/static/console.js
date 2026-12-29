"use strict";

// Ask before a form whose action cannot be taken back (再作成, 中止, removing an indexed source).
document.addEventListener("submit", (event) => {
  const message = event.target.dataset.confirm;
  if (message && !window.confirm(message)) {
    event.preventDefault();
  }
});

// A running index task: refresh its progress every 10 seconds, and reload the page when
// it ends, so the history shows how it ended.
const task = document.querySelector("[data-job-status]");
if (task) {
  const field = (name) => task.querySelector(`[data-field="${name}"]`);
  setInterval(async () => {
    try {
      const response = await fetch(task.dataset.jobStatus, { cache: "no-store" });
      if (!response.ok) {
        return;
      }
      const state = await response.json();
      if (!state.running) {
        window.location.reload();
        return;
      }
      for (const name of ["duration", "status", "chunks", "tokens"]) {
        field(name).textContent = state[name];
      }
      if (state.percent === null) {
        field("bar").removeAttribute("value");
      } else {
        field("bar").value = state.percent;
      }
    } catch (error) {
      // The next tick tries again.
    }
  }, 10000);
}
