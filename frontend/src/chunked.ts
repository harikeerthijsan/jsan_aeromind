import {getAuthToken} from './api';

// Big downloads (the 3D models' PLY files, 20-30 MB) as short byte ranges, a few at a time, each retried on its own.
// Over a slow link one long download gets cut off (Chrome: net::ERR_HTTP2_PING_FAILED when the connection's keep-alive
// pings go unanswered); a 4 MB piece finishes long before that, and a piece that fails is fetched again, not the file.
const CHUNK = 4 << 20, PARALLEL = 3, RETRIES = 4;

class HttpError extends Error { status: number; constructor(status: number) { super(`HTTP ${status}`); this.status = status; } }

async function piece(url: string, a: number, b: number, signal?: AbortSignal) {
  const t = getAuthToken();
  for (let i = 0; ; i++) {
    try {
      const r = await fetch(url, {credentials: 'include', signal, headers: {...(t ? {Authorization: `Bearer ${t}`} : {}), Range: `bytes=${a}-${b}`}});
      if (r.status !== 206 && r.status !== 200) throw new HttpError(r.status);
      const range = /bytes (\d+)-(\d+)\/(\d+)/.exec(r.headers.get('Content-Range') || '');
      const bytes = new Uint8Array(await r.arrayBuffer());  // the body too: a connection that drops mid-piece is retried
      if (range && bytes.length !== +range[2] - +range[1] + 1) throw new Error('incomplete piece');
      return {bytes, whole: r.status === 200 || !range, total: range ? +range[3] : bytes.length};
    } catch (e) {
      const st = e instanceof HttpError ? e.status : 0;
      if (signal?.aborted || i >= RETRIES || (st >= 400 && st < 500 && st !== 408 && st !== 429)) throw e;
      await new Promise(res => setTimeout(res, 1000 * 2 ** i));
    }
  }
}

/** The whole file at url. onProgress gets the share loaded (0-1). Falls back to one download if the server ignores ranges. */
export async function fetchChunked(url: string, onProgress?: (share: number) => void, signal?: AbortSignal): Promise<ArrayBuffer> {
  const first = await piece(url, 0, CHUNK - 1, signal);
  if (first.whole || first.bytes.length >= first.total) { onProgress?.(1); return first.bytes.slice().buffer; }
  const out = new Uint8Array(first.total); out.set(first.bytes, 0); let loaded = first.bytes.length; onProgress?.(loaded / first.total);
  const starts: number[] = []; for (let a = first.bytes.length; a < first.total; a += CHUNK) starts.push(a);
  let next = 0;
  const worker = async () => {
    while (next < starts.length) {
      const a = starts[next++], b = Math.min(a + CHUNK, first.total) - 1;
      const p = await piece(url, a, b, signal);
      if (p.whole) throw new Error('the server stopped answering with byte ranges');
      out.set(p.bytes, a); loaded += p.bytes.length; onProgress?.(loaded / first.total);
    }
  };
  await Promise.all(Array.from({length: Math.min(PARALLEL, starts.length)}, worker));
  return out.buffer;
}
