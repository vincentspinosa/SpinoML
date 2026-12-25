/**
 * Create a worker from a Blob URL so file:// does not need relative worker fetches (D-01).
 */

export function createBlobWorker(source: string): Worker {
  const blob = new Blob([source], { type: "text/javascript" });
  const url = URL.createObjectURL(blob);
  const worker = new Worker(url);
  // Keep the blob URL until the worker is terminated; revoke on terminate.
  const originalTerminate = worker.terminate.bind(worker);
  worker.terminate = () => {
    originalTerminate();
    URL.revokeObjectURL(url);
  };
  return worker;
}
