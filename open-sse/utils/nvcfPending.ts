/**
 * NVIDIA Cloud Functions (NVCF) pending responses.
 *
 * Any NVIDIA-hosted endpoint may answer `202` with an `NVCF-REQID` header while the request is
 * still running (cold or busy model). `fetch` reports that as `ok`, but the body is not a result:
 * the result has to be polled from the NVCF status URL.
 */
import { sleep } from "./sleep.ts";

const NVCF_STATUS_URL = "https://api.nvcf.nvidia.com/v2/nvcf/pexec/status";
const DEFAULT_TIMEOUT_MS = 60_000;
const DEFAULT_INTERVAL_MS = 250;

interface NvcfPollOptions {
  timeoutMs?: number;
  intervalMs?: number;
}

function gatewayTimeout(message: string): Response {
  return Response.json({ message }, { status: 504 });
}

/**
 * Returns `response` untouched unless it is a 202, in which case polls until NVIDIA answers with
 * another status. Gives up with a 504, which callers treat as retryable, when the deadline passes
 * or the 202 carries no usable request id. Network errors other than the deadline propagate.
 */
export async function awaitNvcfResult(
  response: Response,
  headers: Record<string, string>,
  { timeoutMs = DEFAULT_TIMEOUT_MS, intervalMs = DEFAULT_INTERVAL_MS }: NvcfPollOptions = {}
): Promise<Response> {
  if (response.status !== 202) return response;

  const deadline = Date.now() + timeoutMs;
  const timedOut = () => gatewayTimeout("NVIDIA did not finish the request in time");
  let current = response;
  let requestId = "";

  while (current.status === 202) {
    requestId = current.headers.get("nvcf-reqid") || requestId;
    // Release the connection: the body of a pending response is never read.
    await current.body?.cancel().catch(() => {});
    // The id becomes a URL path segment of a request that carries the operator's key.
    if (!/^[\w-]+$/.test(requestId)) {
      return gatewayTimeout("NVIDIA left the request pending without a request id");
    }

    await sleep(intervalMs);
    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) return timedOut();
    const signal = AbortSignal.timeout(remainingMs);
    try {
      current = await fetch(`${NVCF_STATUS_URL}/${requestId}`, { method: "GET", headers, signal });
    } catch (err) {
      if (signal.aborted) return timedOut();
      throw err;
    }
  }
  return current;
}
