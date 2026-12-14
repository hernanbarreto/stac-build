/**
 * UPLOADS THAT SAY WHERE THEY STAND (USER 2026-12-14, a 179 MB IFC going up over a hotel's wifi to a page that showed
 * nothing for an hour, so he sent it twice: "deberia indicar si sube si no sube, si hay error, por que porcentaje va" /
 * "agrega todo lo que corresponde a una aplicacion de este nivel").
 *
 * Every upload of the page reports ONE state — how much went, how fast, how long is left, whether the link is being
 * retried, what failed and why — and can be cancelled. `fetch` cannot report an upload's progress, so the bytes go
 * through XMLHttpRequest.
 *
 *  · uploadInParts — the file in parts the server appends (bim_upload_api.py): a cut connection costs the bytes of
 *    one part at most; the same file sent again (a retry, a reload, another window) goes on from what the server holds.
 *  · uploadWhole — one request with its progress, for a route that takes the file whole (a session's video).
 */

export type UploadPhase = 'uploading' | 'retrying' | 'processing' | 'done' | 'failed' | 'cancelled'

export interface UploadState {
  /** `${kind}:${sessionId}:${name}` — one upload of a file into a session at a time */
  id: string
  kind: 'ifc' | 'video'
  sessionId: string
  name: string
  phase: UploadPhase
  /** bytes the server holds / the file's size */
  sent: number
  total: number
  /** bytes a second over the last seconds; null until it can be told */
  rate: number | null
  secondsLeft: number | null
  /** the attempt of the part in course (1 = the first) and when the next retry begins (ms since the epoch) */
  attempt: number
  retryAt: number | null
  /** bytes the server already held when this upload began (a resumed upload) */
  resumedFrom: number
  /** why it failed, as the server or the browser said it */
  detail?: string
}

export interface UploadHandle {
  cancel: () => void
  /** resolves when the upload ended, however it ended (its last state) */
  done: Promise<UploadState>
}

export const uploadId = (kind: UploadState['kind'], sessionId: string, name: string) => `${kind}:${sessionId}:${name}`

interface Sent { status: number; body: any }

class Cancelled extends Error {}

/** One request whose upload progress is reported: `onSent(bytes of this request's body sent so far)`. */
function send(method: string, url: string, body: Blob | FormData | string | null, headers: Record<string, string>,
  onSent: ((bytes: number) => void) | null, abort: { xhr: XMLHttpRequest | null; cancelled: boolean }): Promise<Sent> {
  return new Promise<Sent>((resolve, reject) => {
    if (abort.cancelled) { reject(new Cancelled()); return }
    const xhr = new XMLHttpRequest()
    abort.xhr = xhr
    xhr.open(method, url)
    for (const [k, v] of Object.entries(headers)) xhr.setRequestHeader(k, v)
    if (onSent) xhr.upload.onprogress = e => onSent(e.loaded)
    xhr.onload = () => {
      abort.xhr = null
      let parsed: any = null
      try { parsed = JSON.parse(xhr.responseText) } catch { /* not JSON: the status says it */ }
      resolve({ status: xhr.status, body: parsed })
    }
    xhr.onerror = () => { abort.xhr = null; reject(new Error('network')) }
    xhr.ontimeout = () => { abort.xhr = null; reject(new Error('timeout')) }
    xhr.onabort = () => { abort.xhr = null; reject(new Cancelled()) }
    xhr.send(body)
  })
}

/** The speed over the last `WINDOW_MS`: (time, bytes) marks, the oldest dropped. */
class Meter {
  private static WINDOW_MS = 12_000
  private marks: [number, number][] = []
  add(bytes: number) {
    const now = Date.now()
    this.marks.push([now, bytes])
    while (this.marks.length > 2 && now - this.marks[0][0] > Meter.WINDOW_MS) this.marks.shift()
  }
  /** bytes a second, null while under two seconds were watched */
  rate(): number | null {
    if (this.marks.length < 2) return null
    const [t0, b0] = this.marks[0], [t1, b1] = this.marks[this.marks.length - 1]
    return t1 - t0 < 2000 || b1 <= b0 ? null : (b1 - b0) * 1000 / (t1 - t0)
  }
  reset() { this.marks = [] }
}

const detailOf = (r: Sent, fallback: string): string => {
  const d = r.body?.detail
  return typeof d === 'string' ? d : typeof d?.why === 'string' ? d.why : fallback
}
const pause = (ms: number) => new Promise(r => setTimeout(r, ms))

/** how many times in a row a part is tried again before the upload is given up as failed (it can then be retried by
 *  hand and goes on from what the server holds), and the wait before each */
const MAX_RETRIES = 8
const retryDelayMs = (attempt: number) => Math.min(30_000, 1500 * 2 ** (attempt - 1))
/** a part is this many seconds of the link at its measured speed, within these bounds: the bar moves and a cut costs little */
const PART_SECONDS = 20
/** how often the page is told of the bytes that went (every byte would redraw the whole application) */
const TELL_EVERY_MS = 400
const PART_MIN = 256 * 1024

export interface PartRoutes {
  /** POST {filename,size,modified} → {received, part_bytes} */
  open: string
  /** PUT ?filename&size&modified&offset — the bytes → {received}; 409 {detail:{received}} */
  part: string
  /** POST {filename,size,modified} */
  finish: string
  /** DELETE ?filename&size&modified */
  cancel: string
}

export function uploadInParts(kind: UploadState['kind'], sessionId: string, file: File, routes: PartRoutes,
  auth: Record<string, string>, onState: (s: UploadState) => void): UploadHandle {
  const abort = { xhr: null as XMLHttpRequest | null, cancelled: false }
  const who = { filename: file.name, size: file.size, modified: Math.round(file.lastModified) }
  const query = (extra: Record<string, number>) => new URLSearchParams(
    Object.entries({ ...who, ...extra }).map(([k, v]) => [k, String(v)])).toString()
  const meter = new Meter()
  let state: UploadState = { id: uploadId(kind, sessionId, file.name), kind, sessionId, name: file.name, phase: 'uploading',
    sent: 0, total: file.size, rate: null, secondsLeft: null, attempt: 1, retryAt: null, resumedFrom: 0 }
  let told = { at: 0, phase: '' as string }
  const set = (patch: Partial<UploadState>) => {
    state = { ...state, ...patch }
    const rate = state.phase === 'uploading' ? meter.rate() : null
    state.rate = rate
    state.secondsLeft = rate && state.phase === 'uploading' ? Math.max(0, (state.total - state.sent) / rate) : null
    const now = Date.now()                                          // (the bytes: told a few times a second; a phase: at once)
    if (state.phase !== told.phase || now - told.at >= TELL_EVERY_MS) {
      told = { at: now, phase: state.phase }
      onState(state)
    }
    return state
  }
  const json = { ...auth, 'Content-Type': 'application/json' }

  const run = async (): Promise<UploadState> => {
    try {
      set({})
      const opened = await send('POST', routes.open, JSON.stringify(who), json, null, abort)
      if (opened.status !== 200) return set({ phase: 'failed', detail: detailOf(opened, `HTTP ${opened.status}`) })
      let offset: number = opened.body.received
      const partMax: number = opened.body.part_bytes
      let part = Math.min(partMax, 1024 * 1024)
      let failures = 0
      meter.add(offset)
      set({ sent: offset, resumedFrom: offset })
      while (offset < file.size) {
        const size = Math.min(part, file.size - offset)
        let res: Sent
        try {
          res = await send('PUT', `${routes.part}?${query({ offset })}`, file.slice(offset, offset + size), auth,
            sentOfPart => { meter.add(offset + sentOfPart); set({ sent: Math.min(file.size, offset + sentOfPart) }) }, abort)
        } catch (err) {
          if (err instanceof Cancelled) throw err
          // the link dropped: wait, ask the server where the file ends, go on from there
          if (++failures > MAX_RETRIES) return set({ phase: 'failed', sent: offset, detail: 'network' })
          const wait = retryDelayMs(failures)
          meter.reset()
          set({ phase: 'retrying', attempt: failures + 1, retryAt: Date.now() + wait, sent: offset })
          await pause(wait)
          if (abort.cancelled) throw new Cancelled()
          try {
            const again = await send('POST', routes.open, JSON.stringify(who), json, null, abort)
            if (again.status === 200) offset = again.body.received
          } catch (e) { if (e instanceof Cancelled) throw e }
          meter.add(offset)
          set({ phase: 'uploading', retryAt: null, sent: offset })
          continue
        }
        if (res.status === 409 && typeof res.body?.detail?.received === 'number') {   // the server says where it is
          offset = res.body.detail.received
          meter.reset(); meter.add(offset)
          set({ sent: offset })
          continue
        }
        if (res.status !== 200) {
          if (res.status >= 500 && res.status !== 507 && ++failures <= MAX_RETRIES) {
            const wait = retryDelayMs(failures)
            set({ phase: 'retrying', attempt: failures + 1, retryAt: Date.now() + wait, sent: offset })
            await pause(wait)
            if (abort.cancelled) throw new Cancelled()
            set({ phase: 'uploading', retryAt: null })
            continue
          }
          return set({ phase: 'failed', sent: offset, detail: detailOf(res, `HTTP ${res.status}`) })
        }
        failures = 0
        offset = res.body.received
        meter.add(offset)
        set({ sent: offset, attempt: 1 })
        const rate = meter.rate()
        if (rate) part = Math.max(PART_MIN, Math.min(partMax, Math.round(rate * PART_SECONDS)))
      }
      set({ phase: 'processing', sent: file.size })
      const fin = await send('POST', routes.finish, JSON.stringify(who), json, null, abort)
      if (fin.status !== 200) return set({ phase: 'failed', detail: detailOf(fin, `HTTP ${fin.status}`) })
      return set({ phase: 'done', sent: file.size })
    } catch (err) {
      if (err instanceof Cancelled) {
        // what the server received is removed: a cancelled upload leaves nothing behind
        void fetch(`${routes.cancel}?${query({})}`, { method: 'DELETE', headers: auth }).catch(() => { /* removed at the next upload of this name */ })
        return set({ phase: 'cancelled' })
      }
      return set({ phase: 'failed', detail: String((err as Error)?.message ?? err) })
    }
  }
  return { cancel: () => { abort.cancelled = true; abort.xhr?.abort() }, done: run() }
}

/** The file in ONE request (multipart field `file`), its progress reported; `processing` once every byte went and the
 *  server is answering. */
export function uploadWhole(kind: UploadState['kind'], sessionId: string, file: File, url: string,
  auth: Record<string, string>, onState: (s: UploadState) => void): UploadHandle {
  const abort = { xhr: null as XMLHttpRequest | null, cancelled: false }
  const meter = new Meter()
  let state: UploadState = { id: uploadId(kind, sessionId, file.name), kind, sessionId, name: file.name, phase: 'uploading',
    sent: 0, total: file.size, rate: null, secondsLeft: null, attempt: 1, retryAt: null, resumedFrom: 0 }
  let told = { at: 0, phase: '' as string }
  const set = (patch: Partial<UploadState>) => {
    state = { ...state, ...patch }
    const rate = state.phase === 'uploading' ? meter.rate() : null
    state.rate = rate
    state.secondsLeft = rate && state.phase === 'uploading' ? Math.max(0, (state.total - state.sent) / rate) : null
    const now = Date.now()                                          // (the bytes: told a few times a second; a phase: at once)
    if (state.phase !== told.phase || now - told.at >= TELL_EVERY_MS) {
      told = { at: now, phase: state.phase }
      onState(state)
    }
    return state
  }
  const run = async (): Promise<UploadState> => {
    try {
      set({})
      const form = new FormData()
      form.append('file', file)
      const res = await send('POST', url, form, auth, sent => {
        const bytes = Math.min(file.size, sent)                     // (the form's own framing is a few hundred bytes more)
        meter.add(bytes)
        set(bytes >= file.size ? { sent: file.size, phase: 'processing' } : { sent: bytes })
      }, abort)
      if (res.status < 200 || res.status >= 300) return set({ phase: 'failed', detail: detailOf(res, `HTTP ${res.status}`) })
      return set({ phase: 'done', sent: file.size })
    } catch (err) {
      if (err instanceof Cancelled) return set({ phase: 'cancelled' })
      return set({ phase: 'failed', detail: String((err as Error)?.message ?? err) })
    }
  }
  return { cancel: () => { abort.cancelled = true; abort.xhr?.abort() }, done: run() }
}
