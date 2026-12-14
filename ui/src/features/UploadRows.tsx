/**
 * An upload's state, where the user is looking (USER 2026-12-14: "deberia indicar si sube si no sube, si hay error,
 * por que porcentaje va" / "que me indique correctamente el sistema si se esta subiendo, si hay errores, etc, el
 * estado"): how much went of how much, how fast, how long is left; the link lost and being retried; received and
 * being prepared; done; failed and why — with Cancel, Retry (an IFC goes on from what the server holds) and Dismiss.
 */
import { useEffect, useState } from 'react'
import { Ban, RotateCw, X } from 'lucide-react'
import { Progress } from '../components/ui/Progress'
import { Button } from '../components/ui/Button'
import { IconButton } from '../components/ui/IconButton'
import { useFmt, useT } from '../i18n'
import type { UploadState } from '../uploads'

export interface UploadRowsProps {
  uploads: UploadState[]
  onCancel: (id: string) => void
  onRetry: (id: string) => void
  onDismiss: (id: string) => void
  /** name the session each upload goes to (a list of every session's uploads) */
  showSession?: boolean
}

const MB = 1024 * 1024
const TONE = { uploading: 'brand', retrying: 'warn', processing: 'brand', done: 'ok', failed: 'err', cancelled: 'warn' } as const

export function UploadRows({ uploads, onCancel, onRetry, onDismiss, showSession = false }: UploadRowsProps) {
  const t = useT()
  const fmt = useFmt()
  // a retry's countdown is the only thing here that changes without a new state: a tick a second while one waits
  const waiting = uploads.some(u => u.phase === 'retrying' && u.retryAt)
  const [, tick] = useState(0)
  useEffect(() => {
    if (!waiting) return
    const id = setInterval(() => tick(n => n + 1), 1000)
    return () => clearInterval(id)
  }, [waiting])
  if (!uploads.length) return null

  const rate = (r: number) => r >= MB ? t('uploads.rateMb', { n: fmt.number(r / MB, 1) }) : t('uploads.rateKb', { n: fmt.integer(Math.max(1, Math.round(r / 1024))) })
  const figures = (u: UploadState) => {
    const parts = [t('uploads.of', { sent: fmt.bytesMb(u.sent / MB), total: fmt.bytesMb(u.total / MB) })]
    if (u.phase === 'uploading') {
      parts.push(u.rate ? rate(u.rate) : t('uploads.measuring'))
      if (u.secondsLeft != null) parts.push(t('uploads.left', { time: fmt.duration(u.secondsLeft) }))
    }
    return parts.join(' · ')
  }
  const said = (u: UploadState) => {
    switch (u.phase) {
      case 'uploading': return u.resumedFrom > 0 ? t('uploads.resumed', { size: fmt.bytesMb(u.resumedFrom / MB) }) : t('uploads.uploading')
      case 'retrying': {
        const s = u.retryAt ? Math.max(0, Math.ceil((u.retryAt - Date.now()) / 1000)) : 0
        return s > 0 ? t('uploads.retrying', { seconds: s, n: u.attempt }) : t('uploads.retryingNow', { n: u.attempt })
      }
      case 'processing': return t('uploads.processing')
      case 'done': return t('uploads.done')
      case 'cancelled': return t('uploads.cancelled')
      default: return u.detail === 'network' || u.detail === 'timeout' ? t('uploads.failedNetwork') : t('uploads.failed', { detail: u.detail ?? '' })
    }
  }
  return (
    <ul className="stac-uploads">
      {uploads.map(u => {
        const live = u.phase === 'uploading' || u.phase === 'retrying' || u.phase === 'processing'
        return (
          <li key={u.id} className={`stac-uploads__row stac-uploads__row--${u.phase}`}>
            <div className="stac-uploads__head">
              <span className="stac-uploads__name stac-mono" title={u.name}>{u.name}</span>
              {showSession && <span className="stac-uploads__session">{u.sessionId}</span>}
              <span className="stac-uploads__actions">
                {live && <Button size="sm" variant="danger" icon={<Ban aria-hidden />} onClick={() => onCancel(u.id)}>{t('common.cancel')}</Button>}
                {(u.phase === 'failed' || u.phase === 'cancelled') && <Button size="sm" icon={<RotateCw aria-hidden />} onClick={() => onRetry(u.id)}>{t('common.retry')}</Button>}
                {!live && <IconButton size="sm" label={t('common.dismiss')} icon={<X aria-hidden />} onClick={() => onDismiss(u.id)} />}
              </span>
            </div>
            <Progress value={u.total > 0 ? 100 * u.sent / u.total : 0} tone={TONE[u.phase]} label={figures(u)} />
            <p className="stac-uploads__said" role="status">{said(u)}</p>
          </li>
        )
      })}
    </ul>
  )
}
