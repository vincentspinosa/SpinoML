const status = document.getElementById("status");
const bar = document.getElementById("bar");

window.training.onProgress(({ done, total }) => {
  bar.value = total ? done / total : 0;
  status.textContent = `Training: ${done} of ${total}`;
});
document.getElementById("train").addEventListener("click", async () => {
  try {
    const result = await window.training.start();
    status.textContent = `Done: accuracy ${(100 * result.accuracy).toFixed(1)}% on the test rows (${result.nTrainRows} training rows).`;
  } catch (error) {
    status.textContent = `Stopped: ${error.message}`;
  }
});
document.getElementById("cancel").addEventListener("click", () => window.training.cancel());
