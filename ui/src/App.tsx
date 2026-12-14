/**
 * STAC Build — Main Application
 * Hernán Barreto — Ingerop IN3
 *
 * State and business logic live here unchanged (every endpoint, every
 * effect); the shell is composed from layout regions (AppHeader, ActivityBar,
 * SidePanel, Inspector, BottomDock, StatusBar) and feature panels
 * (features/*) that receive their handlers as props — prompt_ui.txt §5.
 * Status messages go through i18n (`tt` = translator for callbacks).
 */
import { useState, useCallback, useEffect, useMemo, useRef, lazy, Suspense } from 'react'
import Viewport, { ViewportHandle, SegmentInstance, type CubeInfo, type CalibrationMark, type CalibrationPlane } from './components/Viewport'
import type { UserVolume } from './components/assistantViz'
import { SyncPlayer } from './components/SyncPlayer'
import TeamPanel from './components/TeamPanel'
import WebRTCCall from './components/WebRTCCall'
import BIMNavigator from './components/BIMNavigator'
import FuseScansModal from './components/FuseScansModal'
import DeviationOverlay, { type DeviationResult } from './components/DeviationOverlay'
import type { IFCLoadResult } from './components/IFCLoader'
import { useAuth } from './context/AuthContext'
import LoginPage from './pages/LoginPage'
import AdminPage from './pages/AdminPage'
import SegmentationManager from './components/InteractiveSegmentation'
import { useConfirmDialog } from './components/ConfirmDialog'
import { DocumentationPanel, GanttPanel } from './features/ProjectPanels'
import { TicketsPanel, TicketCreateDialog, ticketTone, ticketHistory, objectName, type Ticket, type TicketCounts, type TicketDraft } from './features/TicketsPanel'
import { CommonPointsDialog, type CommonFit, type CommonPoint } from './features/CommonPointsDialog'
import AssistantPanel from './components/AssistantPanel'
import { Earth, TriangleAlert, BadgeCheck, FileText, ChartNoAxesGantt, Flag, Waypoints,
  Search, Tag, Plug, Settings, Crosshair, Maximize, Monitor, Grid3X3, RotateCcw, Ruler, TriangleRight, Scissors,
  Move, BookOpen, Keyboard, Info, Users, LogOut, FolderOpen, Axis3D, Building2, Package, ArrowUpFromLine, Trash2, Unlock,
  Clock, Scale, BarChart3, Home, Camera, SlidersHorizontal, Sparkles, Undo2, Brush, Layers, Star, Terminal,
  ListTodo, PanelLeftClose, PanelLeftOpen, Wand2,
  Circle, Sun, FlaskConical, Palette,
} from 'lucide-react'
import { useI18n, getT } from './i18n'
import { useLayout } from './layout/LayoutContext'
import { AppHeader, type HeaderMenu } from './layout/AppHeader'
import { ActivityBar, type ActivityItem } from './layout/ActivityBar'
import { SidePanel } from './layout/SidePanel'
import { Inspector } from './layout/Inspector'
import { BottomDock } from './layout/BottomDock'
import { StatusBar } from './layout/StatusBar'
import { CommandPalette, type Command } from './layout/CommandPalette'
import { registerCommands, registerOpeners, findByName, type Executors, type AdminCommandId, type BimCommandId, type ExportCommandId, type FuseCommandId, type ManagerCommandId, type CalibrationCommandId, type CallCommandId, type TeamCommandId, type EvaluationCommandId, type ReportCommandId, type FlythroughCommandId, type Outcome, type PanelCommandId, type ViewportCommandId } from './commands/registry'
import type { UiCommandId } from './commands/catalog.generated'
import { SettingsDialog } from './layout/SettingsDialog'
import { SceneLookDialog } from './layout/SceneLookDialog'
import { DEFAULT_LOOK, gridLength, parseLook, type SceneLook } from './components/viewport/sceneLook'
import { Tabs } from './components/ui/Tabs'
import { Button } from './components/ui/Button'
import { Banner } from './components/ui/Banner'
import { Dialog } from './components/ui/Dialog'
import { Field, SegmentedControl } from './components/ui/Field'
import { EmptyState } from './components/ui/EmptyState'
import { useToast } from './components/ui/Toast'
import { Menu, type MenuEntry } from './components/ui/Menu'
import type { ProgressStage } from './components/ui/Progress'
import { FloatingToolbar } from './components/viewport/FloatingToolbar'
import { ViewportHud, type ReadoutAnchor, type ViewPreset } from './components/viewport/ViewportHud'
import { SplashOverlay } from './components/viewport/SplashOverlay'
import { WelcomeScreen } from './components/viewport/WelcomeScreen'
import { tokenColor } from './components/viewport/palette'
import { SessionsPanel } from './features/SessionsPanel'
import { InstancesPanel, type ListedRows } from './features/InstancesPanel'
import { ScansPanel } from './features/ScansPanel'
import { PipelineDialog } from './features/PipelineDialog'
import { ResumeDialog } from './features/ResumeDialog'
import { ObjectLibraryDialog } from './features/ObjectLibraryDialog'
import { AutosegmentDialog, type AutosegmentState, type AutosegmentStages } from './features/AutosegmentDialog'
import { GenreconDialog } from './features/GenreconDialog'
import { SessionDownloadDialog, type DownloadSection } from './features/SessionDownloadDialog'
import { CalibrationDialog, type CalibrationDraft, type CalMeasurement, type CalPlane, type CalSummary } from './features/CalibrationDialog'
import { EvaluationPanel } from './features/EvaluationPanel'
import { PhysicsPanel } from './features/PhysicsPanel'
import { ConsolePanel, JobsPanel, PropertiesPanel, type JobTask } from './features/DockPanels'
import { uploadId, uploadInParts, uploadWhole, type UploadHandle, type UploadState } from './uploads'
import { setScanContext } from './net/scanHeader'
import { GlobePanel } from './features/globe/GlobePanel'
import { fetchGeoProjects, removeGeoref, type GeoProject } from './features/globe/geo'

// the works' map and its library are loaded when the globe is first opened (USER 2026-11-24 — features/globe)
const MapView = lazy(() => import('./features/globe/MapView'))
const LocationDialog = lazy(() => import('./features/globe/LocationDialog').then(m => ({ default: m.LocationDialog })))

/** Translator for callbacks defined before the i18n hook is read. */
const tt = (key: string, vars?: Record<string, string | number | null | undefined>) => getT()(key, vars)

interface SessionInfo {
  id: string
  name: string
  date: string
  frameCount: number
  chunkCount: number
  hasCloud: boolean
  hasSegments: boolean
  hasBim: boolean
  bimCount: number
  cloudSizeMb: number
  hasSabana: boolean
}

interface PipelineStageInfo {
  id: string
  label: string
  icon: string
  enabled: boolean
  status: string
  pct: number
  message: string
  elapsed: number
}

interface PipelineState {
  session_id?: string
  status: string
  current_stage_idx: number
  stages: PipelineStageInfo[]
  scans?: string[]  // scan keys being rebuilt
}

type Tool = 'navigate' | 'measure-distance' | 'measure-angle' | 'measure-plane' | 'section-box' | 'align' | 'erase'

const THREE_DEG = Math.PI / 180

/** stable identities for a bag of callbacks re-created on every render: each returned function calls
 *  the LATEST one, so a memoized child never sees a stale closure and never re-renders for a new
 *  function identity (USER 2026-10-16: the Instances list, re-rendered on every status update of the
 *  App, made the viewport crawl while the cloud moved) */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
function useStableCallbacks<T extends Record<string, (...args: any[]) => any>>(fns: T): T {
  const latest = useRef<T>(fns)
  latest.current = fns
  const stable = useRef<T | null>(null)
  if (!stable.current) {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const out: Record<string, (...args: any[]) => any> = {}
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    for (const k of Object.keys(fns)) out[k] = (...args: any[]) => (latest.current[k] as (...a: any[]) => any)(...args)
    stable.current = out as T
  }
  return stable.current
}

const DEFAULT_POINT_SIZE = 0.15

function App() {
  // auth first: token feeds the handlers' deps below (TDZ)
  const { user, token, loading: authLoading, logout } = useAuth()
  const { confirmDanger, dialogElement: appDialog } = useConfirmDialog()
  const [sessions, setSessions] = useState<SessionInfo[]>([])
  const [activeSession, setActiveSession] = useState<string | null>(null)
  const [selectedSession, setSelectedSession] = useState<string | null>(null)
  const [activeTool, setActiveTool] = useState<Tool>('navigate')
  // reference distance / plane dialog of the evaluation battery (keyframe images); null = closed
  // CALIBRATION ON THE 3D MODEL (USER 2026-11-13: "para calibrar debe hacerse tomando mediciones sobre el modelo 3d
  // no sobre las imagenes … se debe poder seleccionar que una medicion es de calibracion y deben quedar almacenadas"):
  // the pin of a measured distance opens the window with that measurement as its draft
  const [calibrationOpen, setCalibrationOpen] = useState(false)
  const [calibrationDraft, setCalibrationDraft] = useState<CalibrationDraft | null>(null)
  // the kind chosen in the Calibration button's selector (a distance or a plane): the next measurement of that
  // kind made on the model opens the window as its draft
  const [calibrating, setCalibrating] = useState<'distance' | 'plane' | null>(null)
  const calibratingRef = useRef<'distance' | 'plane' | null>(null)
  useEffect(() => { calibratingRef.current = calibrating }, [calibrating])
  // leaving the tool leaves the calibration it was armed for
  useEffect(() => {
    if (calibrating === 'distance' && activeTool !== 'measure-distance') setCalibrating(null)
    if (calibrating === 'plane' && activeTool !== 'measure-plane') setCalibrating(null)
  }, [activeTool, calibrating])
  const [eraseRadius, setEraseRadius] = useState(0.15)
  const [eraseMarks, setEraseMarks] = useState(0)
  const [eraseTarget, setEraseTarget] = useState<string>('')
  const [eraseShape, setEraseShape] = useState<'sphere' | 'cube' | 'box'>('sphere')
  const [eraseBoxSel, setEraseBoxSel] = useState(false)
  const [eraseYawDeg, setEraseYawDeg] = useState(0)
  // Brush confidence filter (user 2026-08-31): preview lights up the points
  // below the threshold in red; applying moves them to unsegmented.
  const [eraseConfThr, setEraseConfThr] = useState(0.25)
  const [eraseConfArmed, setEraseConfArmed] = useState(false)
  // Object library (user 2026-08-31): collection + every project GLB,
  // insertable as scene REFERENCES (delete never touches the source)
  const [showObjectLibrary, setShowObjectLibrary] = useState(false)
  const [objectLibrary, setObjectLibrary] = useState<Array<{ source: string; session?: string; name: string; url: string; size_mb: number }>>([])
  const [sceneObjSel, setSceneObjSel] = useState<number | null>(null)
  // gravity sandbox (USER 2026-10-01)
  const [physicsOpen, setPhysicsOpen] = useState(false)
  // shadows: meshes cast + receive, the cloud receives (USER 2026-10-01); on by default
  const [shadowsOn, setShadowsOn] = useState(true)
  useEffect(() => { viewportRef.current?.setShadows(shadowsOn) }, [shadowsOn])
  // points as cubes (USER 2026-10-04); OFF by default since
  // 2026-10-16 (USER: "destildado … para que siempre arranque con puntos")
  const [cubesOn, setCubesOn] = useState(false)
  useEffect(() => { viewportRef.current?.setPointShape(cubesOn ? 'cube' : 'disc') }, [cubesOn])
  // light intensity (USER 2026-10-16: "luz ambiente en la escena para que se vea mejor la nube" /
  // "¿se puede agregar intensidad de luz?"): the Display slider, 1 = the captured colour, saved in the prefs
  const [lightIntensity, setLightIntensity] = useState(1.0)
  useEffect(() => { viewportRef.current?.setAmbientLight(lightIntensity) }, [lightIntensity])
  const [pointOpacity, setPointOpacity] = useState(1.0)
  useEffect(() => { viewportRef.current?.setPointOpacity(pointOpacity) }, [pointOpacity])
  const [physicsDiameterCm, setPhysicsDiameterCm] = useState(20)
  const [physicsBounce, setPhysicsBounce] = useState(0.7)
  const [physicsCount, setPhysicsCount] = useState(0)
  const [physicsPlacing, setPhysicsPlacing] = useState(false)
  useEffect(() => {                       // the ghost follows the panel's diameter / bounce while placing
    if (physicsPlacing) viewportRef.current?.physicsPlace(physicsDiameterCm / 100, physicsBounce)
    else viewportRef.current?.physicsStopPlacing()
  }, [physicsPlacing, physicsDiameterCm, physicsBounce])
  useEffect(() => {                       // Esc ends placing
    if (!physicsPlacing) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setPhysicsPlacing(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [physicsPlacing])
  useEffect(() => {                       // how many spheres are still in the scene (they fall out)
    if (!physicsOpen) return
    const id = window.setInterval(() => setPhysicsCount(viewportRef.current?.physicsCount() ?? 0), 500)
    return () => window.clearInterval(id)
  }, [physicsOpen])
  const [placedObjects, setPlacedObjects] = useState<Array<{ id: number; name: string; visible: boolean }>>([])
  const [alignTargets, setAlignTargets] = useState<Array<{ key: string; label: string }>>([])
  const [alignTarget, setAlignTarget] = useState('')
  // bumped when a pipeline finishes: the geometry epoch (status bar, properties) is read again
  const [certifyRefresh, setCertifyRefresh] = useState(0)
  // ── Multi-scan project, VS-Code-style TABS (USER 2026-09-06): one tab
  // per open scan; the ACTIVE tab is the scan being viewed AND worked on
  // (segmentation, brush, meshing, chat). Closing a tab loses
  // nothing; the scans list reopens it (double-click). The composition
  // reference is a  on the list row (one per project).
  type ScanTab = { key: string; label: string; date: string; kind: 'scan' | 'fused' }
  const [projectScans, setProjectScans] = useState<any[]>([])
  // scans of EVERY project (tree children in the Projects list); the
  // loaded project's entry is refreshed together with projectScans
  const [allProjectScans, setAllProjectScans] = useState<Record<string, any[]>>({})
  const [scanTabs, setScanTabs] = useState<ScanTab[]>([])
  const [activeScanTab, setActiveScanTab] = useState<string | null>(null)
  // project whose scans are being fused — opened from the project row of the
  // Sessions tab, so it is not necessarily the loaded one (USER 2026-09-24)
  const [fuseSession, setFuseSession] = useState<string | null>(null)
  const openFuse = useCallback((sid: string) => setFuseSession(sid), [])
  // scan requested for the NEXT project open (tree double-click on a
  // not-loaded project); null  the composition reference opens
  const [openScanKey, setOpenScanKey] = useState<string | null>(null)
  const openScanKeyRef = useRef<string | null>(null)
  useEffect(() => { openScanKeyRef.current = openScanKey }, [openScanKey])
  const activeScanTabRef = useRef<string | null>(null)
  useEffect(() => { activeScanTabRef.current = activeScanTab }, [activeScanTab])
  const loadProjectScans = useCallback(async (sid: string): Promise<any[]> => {
    try {
      const r = await fetch(`/sessions/${sid}/scans`)
      if (!r.ok) return []
      const d = await r.json()
      const scans: any[] = d.scans || []
      setProjectScans(scans)
      setAllProjectScans(prev => ({ ...prev, [sid]: scans }))
      return scans
    } catch { return [] }
  }, [])
  // tree children for projects that are NOT loaded (best effort, parallel)
  const loadAllProjectScans = useCallback(async (ids: string[]) => {
    const entries: Array<[string, any[]]> = await Promise.all(ids.map(async (id): Promise<[string, any[]]> => {
      try {
        const r = await fetch(`/sessions/${id}/scans`)
        if (!r.ok) return [id, []]
        const d = await r.json()
        const scans: any[] = (d.scans || []).filter((sc: any) => sc.key !== 'legacy/default')
        return [id, scans]
      } catch { return [id, []] }
    }))
    setAllProjectScans(prev => {
      const next = { ...prev }
      for (const [id, scans] of entries) next[id] = scans
      return next
    })
  }, [])
  // switch the backend's active scan and reload the main cloud from it
  const activateScan = useCallback(async (sid: string, sc: { key: string; label: string; date: string; kind: 'scan' | 'fused' }, reload = true) => {
    setScanTabs(prev => prev.some(t => t.key === sc.key) ? prev : [...prev, { key: sc.key, label: sc.label, date: sc.date, kind: sc.kind }])
    setActiveScanTab(sc.key)
    try {
      await fetch(`/api/project/${sid}/active_scan`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scan_key: sc.key }),
      })
    } catch { /* legacy single-scan sessions have no project */ }
    if (reload) {
      viewportRef.current?.clearScanLayers()
      viewportRef.current?.sendCommandPreserveCamera({ type: 'load_session', session_id: sid, scan_key: sc.key })
      setStatusMessage(tt('scans.workingOn', { label: sc.label }))
    }
  }, [])
  const closeScanTab = useCallback((key: string) => {
    setScanTabs(prev => {
      const idx = prev.findIndex(t => t.key === key)
      const next = prev.filter(t => t.key !== key)
      if (activeScanTabRef.current === key && activeSession) {
        const neighbour = next[Math.max(0, idx - 1)]
        if (neighbour) activateScan(activeSession, neighbour)
        else setActiveScanTab(null)
      }
      return next
    })
  }, [activeSession, activateScan])
  // on session load: fetch the scans and open the active (or first) one as a tab
  useEffect(() => {
    viewportRef.current?.clearScanLayers()
    setProjectScans([]); setScanTabs([]); setActiveScanTab(null)
    if (!activeSession) return
    loadProjectScans(activeSession).then(scans => {
      if (!scans.length) return
      // opening a project shows the composition REFERENCE () — the
      // backend resets the active scan to it on the open load — unless a
      // scan was asked for explicitly from the tree
      const want = openScanKeyRef.current
      openScanKeyRef.current = null
      setOpenScanKey(null)
      const cur = (want && scans.find(s => s.key === want))
        || scans.find(s => s.is_reference) || scans.find(s => s.is_active) || scans[0]
      // the session load already showed this scan — register the tab only
      activateScan(activeSession, { key: cur.key, label: cur.label, date: cur.date, kind: cur.kind || 'scan' }, false)
    })
  }, [activeSession, loadProjectScans, activateScan])
  // Ctrl+Tab cycles tabs
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.ctrlKey && e.key === 'Tab') || scanTabs.length < 2 || !activeSession) return
      e.preventDefault()
      const i = scanTabs.findIndex(t => t.key === activeScanTabRef.current)
      const nxt = scanTabs[(i + (e.shiftKey ? scanTabs.length - 1 : 1)) % scanTabs.length]
      activateScan(activeSession, nxt)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [scanTabs, activeSession, activateScan])

  // Resume/Cancel dialog for incomplete propagation (USER 2026-09-06): on
  // opening the Segmentation Manager, if any instance was not fully
  // propagated (a prior pass OOM'd), ask before opening.
  const [resumeDialog, setResumeDialog] = useState<{ session: string; incomplete: any[]; complete: number } | null>(null)
  const [resumeBusy, setResumeBusy] = useState(false)
  // live progress of the resume task (USER 2026-09-06: "por dónde va y
  // cuánto falta" — the modal stays open until the task finishes)
  const [resumeProgress, setResumeProgress] = useState<{ pct: number; detail: string; elapsed_s: number } | null>(null)
  useEffect(() => {
    if (!resumeBusy || !resumeDialog) return
    const sid = resumeDialog.session
    const iv = setInterval(async () => {
      try {
        const d = await fetch(`/api/tasks/${sid}`).then(r => r.json())
        const t = (d.tasks || []).find((x: any) => x.task_type === 'resume')
        if (t) setResumeProgress({ pct: t.pct || 0, detail: t.detail || '', elapsed_s: t.elapsed_s || 0 })
      } catch { /* keep last */ }
    }, 2000)
    return () => clearInterval(iv)
  }, [resumeBusy, resumeDialog])
  // Open the manager directly (it loads SAM3). The Resume/Cancel dialog is
  // raised AFTER SAM3 reaches "ready" (USER 2026-09-06: Cancel just clears
  // the incomplete ones and you keep segmenting; Resume finds SAM3 already
  // loaded). The check-on-ready lives in a dedicated effect below.
  const [resumeCheckedFor, setResumeCheckedFor] = useState<string | null>(null)
  const openSegmentationManager = useCallback((sid: string) => {
    setResumeCheckedFor(null)
    setInteractiveSessionId(sid)
  }, [])
  // leaving the brush turns the red preview off
  useEffect(() => {
    if (activeTool !== 'erase') {
      setEraseConfArmed(false)
      viewportRef.current?.setConfHighlight(null)
    }
  }, [activeTool])
  // shell state now lives in LayoutContext (prompt_ui.txt §5)
  const layoutCtx = useLayout()
  // the BIM panel's two views: the model's tree and the comparison's REPORT (USER 2026-11-19: "el report me aparece
  // como una opcion dentro del panel BIM, ahi me debe mostrar report, y quitarlo de la funcion consola")
  const [bimView, setBimView] = useState<'model' | 'report'>('model')
  const setActivePanel = useCallback((p: 'sessions' | 'segments' | 'bim' | 'team' | 'analysis' | 'assistant' | null) => {
    if (p === null) layoutCtx.setLeftTab(null)
    else if (p === 'segments') layoutCtx.setLeftTab('instances')
    else if (p === 'analysis') { layoutCtx.setLeftTab('bim'); setBimView('report') }
    else if (p === 'assistant') layoutCtx.openInspector('assistant')
    else layoutCtx.setLeftTab(p)
  }, [layoutCtx])
  const consoleOpen = layoutCtx.state.dockOpen && layoutCtx.state.dockTab === 'console'
  const setConsoleOpen = useCallback((open: boolean) => { if (open) layoutCtx.openDock('console'); else layoutCtx.setDockOpen(false) }, [layoutCtx])
  const [connected, setConnected] = useState(false)
  const [serverAlive, setServerAlive] = useState(false)

  const [bimModels, setBimModels] = useState<IFCLoadResult[]>([])
  // THE PROJECT'S IFC MODELS, listed at a session's open and NOT loaded (USER 2026-11-24: "cuando se carga una sesión
  // que tenga bim por defecto no aparezca visible, no lo cargue, como con la malla, que solo se vea si el usuario lo
  // elige, para que no demore la carga, solo se carga la nube al abrir la sesión"): a tick in the BIM panel loads one,
  // and hides or shows it once loaded. The comparison is the server's: it needs the file, not the page's model.
  const [bimAvailable, setBimAvailable] = useState<{ name: string; url: string }[]>([])
  const [bimLoading, setBimLoading] = useState<string[]>([])
  const [bimHidden, setBimHidden] = useState<string[]>([])
  const hasBim = bimModels.length > 0 || bimAvailable.length > 0
  const [vlmStatus, setVlmStatus] = useState<'up' | 'loading' | 'busy' | 'down' | null>(null)
  // THE POINT SIZE OF A SCAN WITH NO STORED PREFERENCE — HIS (USER 2026-11-19: "por defecto en 0.15"; it was 5, the
  // slider's maximum: "me deja los puntos el 5"). A scan he has set keeps his own value (per user, per scan).
  const [pointSize, setPointSize] = useState(DEFAULT_POINT_SIZE)
  // Potree LOD point budget (max points rendered at once). Higher = more of the
  // cloud visible, but more client GPU/RAM. Slider lets it scale to any
  // cloud/machine. Default 10M (good overview for large clouds; raise if your
  // viewer GPU handles it).
  const [pointBudget, setPointBudget] = useState(10_000_000)
  // Display-settings popover (groups Point Size / Detail / Confidence so they
  // don't eat toolbar space).
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.0)
  const [hasConfidence, setHasConfidence] = useState(false)

  const [showAxes, setShowAxes] = useState(false)
  const [showGrid, setShowGrid] = useState(true)
  // the session's background and grid (USER 2026-11-09: View, Background and grid), saved in its prefs
  const [sceneLook, setSceneLook] = useState<SceneLook>(DEFAULT_LOOK)
  const [sceneLookOpen, setSceneLookOpen] = useState(false)
  const [pointCount, setPointCount] = useState(0)
  // STICKY: the viewer HAS an octree for this session. `pointCount` is the
  // VISIBLE count, reported every frame — it dips to 0 whenever Potree swaps
  // loaders (a new cloud pushed mid-pipeline: CloudCompy's, then the octree)
  // and the covering overlay used to slam back over a cloud the user was
  // already looking at. USER 2026-09-23: *"si hay octree enviado al ui, no me
  // lo pise con el panel azul de reconstruccion ni ningun otro panel azul"*.
  // Cleared only where the scene really goes away (disconnect / session switch
  // / clear / logout), never by a frame that happened to render nothing.
  const [cloudEverShown, setCloudEverShown] = useState(false)
  const [sessionLoading, setSessionLoading] = useState<string | null>(null)
  const [fps, setFps] = useState(0)
  const [consoleLogs, setConsoleLogs] = useState<{ ts: string; level: string; msg: string }[]>([])
  const viewportRef = useRef<ViewportHandle>(null)
  // Timestamp (ms) of the last time a cloud actually loaded into the viewer (point
  // count > 0). Used by the pipeline-done handler to tell "the cloud arrived on this
  // live socket" from "WS reconnected mid-pipeline  potree_ready went to a dead socket".
  const lastCloudLoadAtRef = useRef(0)
  const activeSessionRef = useRef<string | null>(null)
  useEffect(() => { activeSessionRef.current = activeSession }, [activeSession])
  // every request says the session and scan on THIS device's screen (net/scanHeader.ts — each device its own)
  useEffect(() => { setScanContext(activeSession, activeScanTab) }, [activeSession, activeScanTab])
  const [flythroughOpen, setFlythroughOpen] = useState<string | null>(null)
  const [adminOpen, setAdminOpen] = useState(false)

  // ── Sábana state ──
  const [sabanaVisible, setSabanaVisible] = useState(false)
  const [sabanaLoading, setSabanaLoading] = useState(false)
  const [sabanaMetrics, setSabanaMetrics] = useState<any>(null)
  // the scan the comparison sheet on disk was computed on (the project keeps ONE sheet): it is neither
  // loaded nor offered over another scan of the project
  const [sabanaScan, setSabanaScan] = useState<string | null>(null)
  // THE COMPARISON'S TOLERANCE, in mm — ONE (USER 2026-11-19: "deja la tolerancia por defecto en 50mm pero toma la
  // del slider"): the Report tab's slider sets it, every launch sends it, the server compares with it and the
  // legend shows the one the stored comparison was run with. It starts at the stored comparison's, else at
  // the configuration's.
  const [deviationTolerance, setDeviationTolerance] = useState(50)
  // the comparison STORED in the project, of the scan on screen: every element's numbers (the Report tab)
  const [deviationReport, setDeviationReport] = useState<DeviationResult | null>(null)

  // ── Camera Poses state ──
  const [showCameraPoses, setShowCameraPoses] = useState(true)
  const [hasCameraPoses, setHasCameraPoses] = useState(false)

  // Team / WebRTC state
  const teamWsRef = useRef<WebSocket | null>(null)
  const [callTarget, setCallTarget] = useState<{ userId: number; username: string } | null>(null)
  const [incomingCall, setIncomingCall] = useState<{ from: number; username: string; callId: string; media: string } | null>(null)

  // Pipeline state
  const [pipelineDialogOpen, setPipelineDialogOpen] = useState(false)
  const [pipelineDialogSession, setPipelineDialogSession] = useState<string | null>(null)

  // The pipeline always runs end-to-end (reconstruction  cloud cleaning 
  // TSDF); the backend ignores any stage selection, so the dialog only asks
  // which scans to rebuild and whether to replace existing outputs.
  const [pipelineReplace, setPipelineReplace] = useState(true)
  // scans whose segmentation chain runs after the cloud — OFF by default (USER 2026-10-05)
  const [pipelineSegment, setPipelineSegment] = useState<string[]>([])
  const [autosegOpen, setAutosegOpen] = useState(false)
  const [autosegState, setAutosegState] = useState<AutosegmentState | null>(null)
  const [autosegLoading, setAutosegLoading] = useState(false)
  const [autosegScansTicked, setAutosegScans] = useState<string[]>([])
  const [pipelineRunning, setPipelineRunning] = useState<PipelineState | null>(() => {
    try {
      const saved = sessionStorage.getItem('pipelineRunning')
      return saved ? JSON.parse(saved) : null
    } catch { return null }
  })
  const pipelineRunningRef = useRef<PipelineState | null>(pipelineRunning)
  // RECONCILE AGAINST THE SERVER, never trust the restored state.
  // `sessionStorage` is a convenience so a reload does not lose a running
  // pipeline; it is not the truth. On 2026-09-21 a pipeline finished while
  // the viewer was disconnected, the final event reached nobody, and every
  // reload restored "running at 5%" from storage — the blue panel covered the
  // cloud forever although the server had said `pipelines: {}` all along.
  // The same reasoning applies to the epoch and the octree below: state is
  // asked for, not caught.
  // EVERY active pipeline, not just the one this tab launched (USER 2026-09-23:
  // "los proyectos que mande deben identificar cual esta en reconstruccion,
  // cual en cola"). The manager runs one at a time and queues the rest, so a
  // project list has to say which is which. Polled, because the progress
  // broadcast only carries the job that moved.
  const [pipelineJobs, setPipelineJobs] = useState<Record<string, { status: string; queue_position: number; scan_key?: string;
                                                                    scans?: Record<string, { status: string; queue_position: number }> }>>({})
  useEffect(() => {
    let stop = false
    const poll = async () => {
      try {
        const r = await fetch('/api/pipelines/active')
        if (r.ok && !stop) {
          const live = ((await r.json())?.pipelines ?? {}) as Record<string, any>
          // which SCAN the job is on: the manager resolves it into session_dir
          // (".../scans/<date>/src_<source>"), and the tree keys its scans
          // "<date>/<source>" — so the row that is actually being rebuilt can
          // be marked (USER 2026-09-23, multi-scan projects).
          const scanKeyOf = (dir?: string): string | undefined => {
            const m = /\/scans\/([^/]+)\/src_([^/]+)/.exec(String(dir ?? ''))
            return m ? `${m[1]}/${m[2]}` : undefined
          }
          // one job per session + scan since 2026-10-05 (every scan of a multi-scan
          // order waits in the queue as its own job): group them by session — the
          // project row shows the best state, each scan row its own
          const grouped: Record<string, { status: string; queue_position: number; scan_key?: string; scans: Record<string, { status: string; queue_position: number }> }> = {}
          for (const j of Object.values(live)) {
            const sid = String(j.session_id ?? '')
            if (!sid) continue
            const st = String(j.status)
            const qp = Number(j.queue_position ?? 0)
            const sk = (j.scan_key ? String(j.scan_key) : undefined) ?? scanKeyOf(j.session_dir)
            const g = grouped[sid] ?? (grouped[sid] = { status: st, queue_position: qp, scan_key: sk, scans: {} })
            if (sk) g.scans[sk] = { status: st, queue_position: qp }
            if (st === 'running' || (g.status !== 'running' && qp < g.queue_position)) {
              g.status = st; g.queue_position = qp; g.scan_key = sk
            }
          }
          setPipelineJobs(grouped)
          // USER 2026-11-05 ("cuando terminó no le avisó al visor … tuve que refrescar la página"): a job the server
          // no longer lists has ENDED even when its final event never reached this tab — the state restored or
          // caught here is cleared at once (it used to wait for a reload or a window focus)
          setPipelineRunning(prev => (prev && !Object.values(live).some(j => String(j.session_id ?? '') === prev.session_id))
            ? null : prev)
        }
      } catch { /* offline: keep the last picture rather than blank the list */ }
      if (!stop) window.setTimeout(poll, 4000)
    }
    void poll()
    return () => { stop = true }
  }, [])

  useEffect(() => {
    let cancelled = false
    const reconcile = async () => {
      try {
        const r = await fetch('/api/pipelines/active')
        if (!r.ok || cancelled) return
        const live = ((await r.json())?.pipelines ?? {}) as Record<string, unknown>
        setPipelineRunning(prev => {
          if (!prev) return prev
          if (Object.values(live).some(j => (j as { session_id?: string }).session_id === prev.session_id)) return prev
          // the server does not know it: it finished while we were away
          return null
        })
      } catch { /* offline: keep what we have rather than guess */ }
    }
    reconcile()
    const onFocus = () => { void reconcile() }
    window.addEventListener('focus', onFocus)
    return () => { cancelled = true; window.removeEventListener('focus', onFocus) }
  }, [])
  useEffect(() => {
    pipelineRunningRef.current = pipelineRunning
    if (pipelineRunning && pipelineRunning.status !== 'done' && pipelineRunning.status !== 'failed' && pipelineRunning.status !== 'cancelled') {
      sessionStorage.setItem('pipelineRunning', JSON.stringify(pipelineRunning))
    } else {
      sessionStorage.removeItem('pipelineRunning')
    }
  }, [pipelineRunning])
  const [interactiveSessionId, setInteractiveSessionId] = useState<string | null>(null)
  const interactiveSessionRef = useRef(interactiveSessionId)
  const [compareDialogOpen, setCompareDialogOpen] = useState(false)
  const [manualAlignmentChosen, setUseManualAlignment] = useState(true)
  // Video upload  frame extraction, keyed by session id. Presence means the
  // session has no frames yet and is uploading/extracting; pct drives the spinner.
  const [extractingSessions, setExtractingSessions] = useState<Record<string, number>>({})
  const videoInputRef = useRef<HTMLInputElement>(null)
  const pendingVideoSession = useRef<string | null>(null)
  // a session ZIP on its way in ("new session → from a ZIP"): the upload in parts, then the
  // server's check and extraction — one at a time
  const zipInputRef = useRef<HTMLInputElement>(null)
  const [sessionImport, setSessionImport] = useState<{ phase: 'uploading' | 'validating' | 'extracting'; pct: number; name: string } | null>(null)
  // EVERY FILE GOING UP SAYS WHERE IT STANDS (USER 2026-12-14, an IFC sent twice because the page showed nothing:
  // "deberia indicar si sube si no sube, si hay error, por que porcentaje va"): its state lives here, drawn in the
  // BIM panel and in Jobs; the handle cancels it, the file is kept to retry it.
  const [uploads, setUploads] = useState<UploadState[]>([])
  const uploadHandles = useRef<Map<string, UploadHandle>>(new Map())
  const uploadFiles = useRef<Map<string, File>>(new Map())
  const trackUpload = useCallback((s: UploadState) => {
    setUploads(prev => (prev.some(u => u.id === s.id) ? prev.map(u => (u.id === s.id ? s : u)) : [...prev, s]))
  }, [])
  const uploadsLive = uploads.filter(u => u.phase === 'uploading' || u.phase === 'retrying' || u.phase === 'processing').length
  useEffect(() => {                                   // leaving the page stops what is going up: the browser asks first
    if (!uploadsLive) return
    const ask = (e: BeforeUnloadEvent) => { e.preventDefault(); e.returnValue = '' }
    window.addEventListener('beforeunload', ask)
    return () => window.removeEventListener('beforeunload', ask)
  }, [uploadsLive])
  const sessionImportJob = useRef<{ job: string | null; cancelled: boolean } | null>(null)
  const sessionZipName = useRef<string | undefined>(undefined)   // another name for the session the ZIP brings
  const [scansList, setScansList] = useState<{ date: string; source: string; key: string; frame_count: number; has_output: boolean; recon_state?: string; cached_chunks?: number }[]>([])
  const [selectedScans, setSelectedScans] = useState<string[]>([])




  // Periodic server health check — updates indicator only
  // NOTE: timeout/threshold are generous because the Python server does heavy
  // CPU-bound work (BIM registration, SAM3 loading, reconstruction) that blocks
  // the GIL for up to several minutes. Short thresholds cause false disconnects.
  const failCountRef = useRef(0)
  const FAIL_THRESHOLD = 10 // ~60s of unresponsiveness before declaring dead
  useEffect(() => {
    interactiveSessionRef.current = interactiveSessionId
  }, [interactiveSessionId])
  // Raise the Resume/Cancel dialog AFTER SAM3 reaches "ready" for the just-
  // opened manager (USER 2026-09-06): Cancel clears the incomplete ones and
  // you keep segmenting; Resume finds SAM3 already loaded.
  useEffect(() => {
    const sid = interactiveSessionId
    if (!sid || resumeCheckedFor === sid) return
    let cancelled = false
    const check = async () => {
      for (let i = 0; i < 150 && !cancelled; i++) {
        const s = await fetch(`/api/segmentation/init_status/${sid}`).then(r => r.json()).catch(() => ({}))
        if (s.status === 'ready') break
        if (s.status === 'error') return
        await new Promise(r => setTimeout(r, 2000))
      }
      if (cancelled) return
      try {
        const st = await fetch(`/api/segmentation/resume/status/${sid}`).then(r => r.json())
        if (!cancelled && st.needs_resume) {
          setResumeDialog({ session: sid, incomplete: st.incomplete || [], complete: st.complete || 0 })
        }
      } catch { /* silent */ }
      if (!cancelled) setResumeCheckedFor(sid)
    }
    check()
    return () => { cancelled = true }
  }, [interactiveSessionId, resumeCheckedFor])
  // Health poll: 5 s while the server answers, BACKING OFF to 30 s once it is
  // declared down. A dead backend used to be polled forever at 5-10 s by this
  // loop and by the login page at the same time — pure noise in the proxy log
  // and in the server's own access log, and the status bar already says it is
  // down. The first failure still reacts at full speed.
  useEffect(() => {
    let intervalMs = 5000
    let timerId: ReturnType<typeof setTimeout> | null = null
    const downDelay = () =>
      Math.min(30000, 5000 * 2 ** Math.max(0, failCountRef.current - FAIL_THRESHOLD))
    const checkHealth = async () => {
      try {
        const resp = await fetch('/health', { signal: AbortSignal.timeout(60000) })
        if (resp.ok) {
          failCountRef.current = 0
          setServerAlive(true)
          intervalMs = 5000
        } else {
          failCountRef.current++
          if (failCountRef.current >= FAIL_THRESHOLD) setServerAlive(false)
          intervalMs = failCountRef.current >= FAIL_THRESHOLD ? downDelay() : 5000
        }
      } catch {
        failCountRef.current++
        if (failCountRef.current >= FAIL_THRESHOLD) setServerAlive(false)
        intervalMs = failCountRef.current >= FAIL_THRESHOLD ? downDelay() : 5000
      }
      timerId = setTimeout(checkHealth, intervalMs)
    }
    checkHealth()
    return () => { if (timerId) clearTimeout(timerId) }
  }, [])

  // When server goes down, clear session state
  const prevAliveRef = useRef(serverAlive)
  useEffect(() => {
    if (prevAliveRef.current && !serverAlive) {
      // Server just went from alive  dead (after 3 consecutive failures)
      setConnected(false)
      setActivePanel('sessions')
      setSessions([])
      setActiveSession(null)
      setSelectedSession(null)
      setSegments([])
      setBimModels([]); setBimAvailable([]); setBimHidden([])
      setPointCount(0)
      setCloudEverShown(false)
      setPipelineRunning(null)
      setSessionLoading(null)
      setStatusMessage(tt('status.serverDisconnected'))
      // Dispose Potree data from GPU to free memory and stop LOD updates
      viewportRef.current?.clearScene()
    }
    if (!prevAliveRef.current && serverAlive) {
      // Server just went from dead  alive: clear stale message
      setStatusMessage('')
    }
    prevAliveRef.current = serverAlive
  }, [serverAlive])

  // Console log WebSocket
  useEffect(() => {
    if (!consoleOpen) return
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/logs`)
    ws.onmessage = (ev) => {
      try {
        const entry = JSON.parse(ev.data)
        setConsoleLogs(prev => {
          const next = [...prev, entry]
          return next.length > 500 ? next.slice(-400) : next
        })
      } catch { /* ignore */ }
    }
    ws.onclose = () => { }
    return () => ws.close()
  }, [consoleOpen])

  const [statusMessage, setStatusMessage] = useState('')
  const [segments, setSegments] = useState<SegmentInstance[]>([])
  // Unsegmented point count for the panel (user 2026-08-31: every segment
  // shows its count except Unsegmented). null = unknown  hidden.
  const [unsegmentedCount, setUnsegmentedCount] = useState<number | null>(null)
  // Masks that are NOT objects: the matching resolved them into another
  // instance (same space, or same label and contiguous) or they matched no
  // cloud point. They are kept out of the list — but the panel says how many,
  // so the fusion is visible instead of silent (USER 2026-09-17).
  const [absorbedCount, setAbsorbedCount] = useState<number | null>(null)
  const refreshUnsegmentedCount = useCallback(async (sid: string | null) => {
    if (!sid) { setUnsegmentedCount(null); return }
    try {
      const r = await fetch(`/api/sessions/${sid}/segmentation`)
      if (r.ok) {
        const d = await r.json()
        setUnsegmentedCount(typeof d.unsegmented_points === 'number' ? d.unsegmented_points : null)
        setAbsorbedCount(Array.isArray(d.absorbed) ? d.absorbed.length : null)
      }
    } catch { /* silent */ }
  }, [])
  // Reload the segment list from the server PRESERVING the user's visibility
  // choices (user 2026-08-31: refreshes that reset everything to visible
  // desynced the panel from the viewer — and the panel's visible-list is the
  // brush's protection list, so the desync corrupted transactions).
  const reloadSegments = useCallback(async (sid: string | null) => {
    if (!sid) return
    try {
      const r = await fetch(`/api/sessions/${sid}/segmentation`)
      if (!r.ok) return
      const d = await r.json()
      if (typeof d.unsegmented_points === 'number') setUnsegmentedCount(d.unsegmented_points)
      setAbsorbedCount(Array.isArray(d.absorbed) ? d.absorbed.length : null)
      if (Array.isArray(d.instances)) {
        setSegments(prev => {
          const vis = new Map(prev.map(s => [s.id, s.visible]))
          return d.instances.map((inst: any) => ({
            key: inst.global_id || `${inst.label}_${inst.instance_id || inst.id}`,
            id: inst.instance_id || inst.id,
            // the CLASS BYTE the octree carries (compact above 255 instances) — every
            // visibility call is keyed by it; a list rebuilt without it toggled nothing
            // or the wrong object (pccr 2026-10-01)
            classId: (inst.class_byte ?? (inst.instance_id || inst.id)) as number,
            label: `${inst.label}`,
            color: inst.color || tokenColor('--measure'),
            totalPoints: inst.total_points || 0,
            visible: vis.get(inst.instance_id || inst.id) ?? true,
            excluded: inst.excluded || false,
          }))
        })
      }
    } catch { /* silent */ }
  }, [])
  // Floory=0 leveling: candidates + which floor instance sits at y=0.
  // Changing the combobox re-levels instantly (no confirm); the manager
  // close and session load call the auto modes.
  const [floorLevel, setFloorLevel] = useState<{ candidates: { instance_id: number, label: string, height_m: number | null }[], selected: number | null }>({ candidates: [], selected: null })
  const floorLevelCheckedRef = useRef<string | null>(null)

  // Cloud object-level visibility — App owns the truth (Unsegmented + segments).
  // Reset to "visible" on every session switch; the second useEffect combines
  // it with `segments` and tells the Viewport whether to keep the cloud in the
  // scene (true) or pull it out (false  frees GPU, the Potree LOD self-gates,
  // and the raycaster skips it so measurements land on meshes).
  const [unsegmentedVisible, setUnsegmentedVisible] = useState(true)
  useEffect(() => {
    setUnsegmentedVisible(true)
    setUnsegmentedCount(null)
    refreshUnsegmentedCount(activeSession)
    // running flags are per-job, progress is per-session: switching sessions
    // must not leave the Mesh buttons stuck on a job from another session
  }, [activeSession, refreshUnsegmentedCount])
  useEffect(() => {
    if (!activeSession) return
    const anyVisible = unsegmentedVisible || segments.some(s => s.visible)
    viewportRef.current?.setCloudObjectVisible(anyVisible)
  }, [activeSession, unsegmentedVisible, segments])

  // Sidebar lists for generated meshes (visibility toggles only — generation
  // happens through the modals). Folder is the on-disk dir name used as a
  // stable React key when instance_id collides between shape and tsdf.
  type MeshListItem = {
    instanceId: number
    label: string
    folder: string
    visible: boolean
  }
  const [tsdfMeshes, setTsdfMeshes] = useState<MeshListItem[]>([])

  // Same for TSDF mesh list.
  // `resetVisibility` (default true) follows a viewer reset (reloadTsdf / session load) that drops
  // every per-instance mesh; false = an in-place refresh (USER 2026-10-15: a new mesh folder from any
  // writer joins the list while the shown meshes keep their state)
  const refreshTsdfMeshList = useCallback(async (sessionId: string, resetVisibility: boolean = true) => {
    try {
      const res = await fetch(`/api/segmentation/tsdf/list/${sessionId}`)
      if (!res.ok) { setTsdfMeshes([]); return }
      const data = await res.json()
      const items = (data?.shapes || []) as Array<{
        folder: string
        meta: { instance_id?: number; label?: string; method?: string }
      }>
      setTsdfMeshes(prev => {
        const prevVis = new Map(prev.map(m => [m.folder, m.visible]))
        // Include every TSDF mesh — per-object AND the whole-scene mesh
        // (folder "scene", which has no instance_id).
        return items.map(s => ({
          instanceId: s.meta?.instance_id ?? -1,
          label: (s.meta?.label as string)
            || (s.meta?.method === 'tsdf_scene' ? ' TSDF — whole scene'
                : s.meta?.method === 'poisson_scene' ? ' Poisson — whole scene'
                : s.folder === 'scene' ? ' Whole scene' : s.folder),
          folder: s.folder,
          // EVERY mesh starts hidden and not loaded (USER 2026-11-13: the GenRecon meshes off when a
          // session opens, so it opens fast): a refresh that resets visibility follows a viewer reset
          // (reloadTsdf / session load) that left them all pending, so every checkbox is unchecked —
          // checking it triggers the on-demand load in the Viewport (setTsdfVisibility).
          // A mesh that is NEW in a refresh that keeps visibility (tsdf_ready, the refresh button)
          // was just loaded into the scene by the Viewport (addNewTsdfEntries) and shows checked
          // (USER 2026-10-15).
          visible: resetVisibility ? false : (prevVis.get(s.folder) ?? true),
        }))
      })
    } catch { /* ignore */ }
  }, [])

  // Refresh the TSDF mesh list when the active session changes (or clear
  // them on session unload). The Viewport already auto-loads the GLBs into
  // the scene; this keeps the sidebar list in sync with what's on disk.
  useEffect(() => {
    if (!activeSession) {
      setTsdfMeshes([])
      return
    }
    refreshTsdfMeshList(activeSession)
  }, [activeSession, refreshTsdfMeshList])

  const connectToServer = useCallback(async () => {
    try {
      const headers: HeadersInit = {}
      if (token) headers['Authorization'] = `Bearer ${token}`
      const res = await fetch('/sessions', { headers })
      const data = await res.json()
      const list = Array.isArray(data) ? data : (data.sessions || [])
      const sessionList: SessionInfo[] = list.map((s: any) => ({
        id: s.id || s.session_id,
        name: s.id || s.session_id,
        date: s.date || s.created || '',
        frameCount: s.frame_count || 0,
        chunkCount: s.chunk_count || 0,
        hasCloud: s.has_cloud || false,
        hasSegments: s.has_segments || false,
        hasBim: s.has_bim || false,
        bimCount: s.bim_count || 0,
        cloudSizeMb: s.cloud_size_mb || 0,
        hasSabana: s.has_sabana || false,
      }))
      setSessions(sessionList)
      setConnected(true)
      loadAllProjectScans(sessionList.map(s => s.id))
      // console.log(`[STAC] Connected. ${sessionList.length} sessions found.`)
    } catch (err) {
      console.error('[STAC] Failed to connect:', err)
      setConnected(false)
      setActivePanel('sessions')
    }
  }, [token, loadAllProjectScans])

  // Recover active pipeline state after page load/refresh
  useEffect(() => {
    if (!connected) return
    fetch('/api/pipelines/active')
      .then(r => r.ok ? r.json() : null)
      .then(data => {
        if (!data?.pipelines) {
          // Server restarted with no active pipelines — clear stale state
          setPipelineRunning(null)
          return
        }
        const entries = Object.entries(data.pipelines)
        if (entries.length > 0) {
          // Restore the first running pipeline
          const [, job] = entries[0] as [string, any]
          setPipelineRunning({
            session_id: job.session_id,
            status: job.status,
            current_stage_idx: job.current_stage_idx,
            stages: job.stages,
          })
        } else {
          // No active pipelines — clear stale state
          setPipelineRunning(null)
        }
      })
      .catch(() => { })
  }, [connected])

  // Select session — highlight only, no cloud loading
  const handleSessionSelect = useCallback((sessionId: string) => {
    setSelectedSession(sessionId)
  }, [])

  // Projects-tree double-click on a scan: on the loaded project it opens the
  // tab; on another project it makes that scan the active one and loads the
  // project (the load then registers the tab).
  const openScanFromTree = useCallback(async (sid: string, sc: any) => {
    const tab = { key: sc.key, label: sc.label, date: sc.date, kind: (sc.kind || 'scan') as 'scan' | 'fused' }
    if (sid === activeSession) { activateScan(sid, tab); return }
    try {
      await fetch(`/api/project/${sid}/active_scan`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scan_key: sc.key }),
      })
    } catch { /* legacy */ }
    openScanKeyRef.current = sc.key
    setOpenScanKey(sc.key)     // the open load asks for this scan explicitly
    handleSessionLoad(sid)
  }, [activeSession, activateScan])  

  // Load session — actually loads the cloud in the viewport
  const handleSessionLoad = useCallback((sessionId: string) => {
    // Check if session has a cloud to load
    const sess = sessions.find(s => s.id === sessionId)
    if (sess && !sess.hasCloud && sess.chunkCount === 0) {
      // Nothing loadable yet — route straight to the reconstruction dialog.
      // It auto-detects cached/partial runs and defaults to resume mode.
      handleReconstruct(sessionId)
      return
    }
    // Unload current session if any
    viewportRef.current?.clearScene()
    viewportRef.current?.sendCommand({ type: 'cleared' })
    // Clear React state
    setSegments([])
    setBimModels([]); setBimAvailable([]); setBimHidden([])
    setPointCount(0)
    setCloudEverShown(false)
    setStatusMessage('')
    setSessionLoading(sessionId)
    setActiveSession(sessionId)
    setSelectedSession(sessionId)
    setActiveTool('navigate')
    // Clear sábana state
    setSabanaVisible(false)
    setSabanaMetrics(null)
    setDeviationReport(null)
    // Reset OBBs visibility
    viewportRef.current?.setOBBsVisible(true)
  }, [sessions])  

  // Dismiss loading overlay when points arrive (session load only, not refresh). USER 2026-11-05 (zaragoza, an IFC
  // that never finished loading: the toolbar never appeared): the cloud on screen ends the load — a session's BIM
  // and its deviation map keep loading behind it with their own status (the sábana check below still runs)
  const prevPointCount = useRef(0)
  useEffect(() => {
    if (prevPointCount.current === 0 && pointCount > 0 && sessionLoading) {
      setSessionLoading(null)
    }
    prevPointCount.current = pointCount
  }, [pointCount, sessionLoading, sessions, activeSession])

  // Timeout: if loading overlay stays for 15s without points, dismiss with error
  useEffect(() => {
    if (!sessionLoading) return
    const timer = setTimeout(() => {
      if (pointCount === 0 && sessionLoading) {
        setSessionLoading(null)
        // Only show error if no pipeline is running on this session
        if (!pipelineRunning || pipelineRunning.status !== 'running' || pipelineRunning.session_id !== activeSession) {
          setStatusMessage(tt('sessions.noCloudData'))
        }
      }
    }, 45000)  // 45s: large octrees need time to download before points appear
    return () => clearTimeout(timer)
  }, [sessionLoading, pipelineRunning, activeSession])  

  // A comparison runs in the server's own process: its state is asked for until it ends, then its
  // sheet is shown. Shared by the launch and by a session opened WHILE one runs (a page reloaded
  // during the minutes it takes must still end showing the sheet).
  const loadDeviationReport = useCallback(async (sid: string) => {
    try {
      const r = await fetch(`/api/sessions/${sid}/sabana/report`)
      const d = r.ok ? await r.json() : null
      setDeviationReport(d && Array.isArray(d.results) ? d : null)
      if (d && typeof d.tolerance_mm === 'number') setDeviationTolerance(d.tolerance_mm)
    } catch { setDeviationReport(null) }
  }, [])

  const followComparison = useCallback(async (sid: string, scan: string | null, first?: any) => {
    const scanQuery = scan ? `?scan=${encodeURIComponent(scan)}` : ''
    let data = first ?? { status: 'running' }
    setSabanaLoading(true)
    try {
      while (data.status === 'running') {
        setStatusMessage(tt('deviation.progress', { pct: data.progress ?? 0 }))
        await new Promise(r => setTimeout(r, 1500))
        data = await (await fetch(`/api/bim/compare/${sid}/status${scanQuery}`)).json()
      }
      if (data.status !== 'done') {
        const why = data.error || (typeof data.detail === 'string' ? data.detail : '')
        setStatusMessage(tt('deviation.failed', { detail: why }))
        return
      }
      viewportRef.current?.sendCommand({ type: 'load_sabana', session_id: sid })
      setActiveTool(prev => prev === 'align' ? 'navigate' : prev)
      setSabanaVisible(true)
      setSessions(prev => prev.map(s => s.id === sid ? { ...s, hasSabana: true } : s))
      setSabanaScan(scan)
      try {
        const metaRes = await fetch(`/api/sessions/${sid}/sabana/meta`)
        if (metaRes.ok) {
          const fullMeta = await metaRes.json()
          setSabanaMetrics(fullMeta)
        }
      } catch { /* ignore */ }
      await loadDeviationReport(sid)
    } catch (e: any) {
      setStatusMessage(tt('deviation.failed', { detail: e.message }))
    } finally {
      setSabanaLoading(false)
    }
  }, [loadDeviationReport])

  // Auto-detect sábana when BIM models first appear after session load
  const prevBimCount = useRef(0)
  useEffect(() => {
    const wasZero = prevBimCount.current === 0
    const known = Math.max(bimModels.length, bimAvailable.length)   // listed or loaded
    prevBimCount.current = known
    // Only trigger when transitioning from 0  N models (fresh session load)
    if (!wasZero || known === 0 || !activeSession) return
    const sid = activeSession, scan = activeScanTab ?? null
    // a comparison of this scan still running (launched before a reload): follow it to its sheet
    // (asked by the scan's key and with none: a run launched before the tabs knew the scan named none)
    const ask = (q: string) => fetch(`/api/bim/compare/${sid}/status${q}`).then(r => r.json()).catch(() => null)
    ask(scan ? `?scan=${encodeURIComponent(scan)}` : '')
      .then(async st => {
        if (typeof st?.default_tolerance_mm === 'number') setDeviationTolerance(st.default_tolerance_mm)
        let runScan = scan
        if (st?.status !== 'running' && scan) { st = await ask(''); runScan = null }
        if (st?.status === 'running') {
          setSessionLoading(null)
          followComparison(sid, runScan, st).then(() => { if (scan) setSabanaScan(scan) })
          return null
        }
        return fetch(`/api/sessions/${sid}/sabana/exists`).then(r => r.json())
      })
      .then(d => {
        if (!d) return
        setSabanaScan(d.exists ? d.scan ?? null : null)
        // OPENING A SESSION SHOWS ITS CLOUD AND NOTHING ELSE (USER 2026-11-19: "cuando abro la sesion se abre
        // automaticamente la sabana, no!, solo cuando la solicito … cargar si los segmentos, el BIM, pero mostrar
        // la nube y quedarse en el panel de sesiones, nada mas"). A stored comparison of the scan on screen is only
        // made AVAILABLE: the toolbar offers it, the Report tab holds its numbers. No panel is switched.
        setSessions(prev => prev.map(x => (x.id === sid ? { ...x, hasSabana: !!d.exists } : x)))
        if (d.exists && (!d.scan || !activeScanTab || d.scan === activeScanTab)) void loadDeviationReport(sid)
        else setDeviationReport(null)
        setSessionLoading(null)
      })
      .catch(() => { setSessionLoading(null) })
  }, [bimModels, bimAvailable, activeSession, followComparison, loadDeviationReport])

  // the overlay text the tasks poll put up, so it takes down exactly that one
  const taskOverlayRef = useRef<string | null>(null)
  // Poll server for active tasks (survives reconnect)
  useEffect(() => {
    if (!activeSession || !connected) return
    let cancelled = false
    let timer: ReturnType<typeof setTimeout> | null = null

    const poll = async () => {
      if (cancelled) return
      try {
        const res = await fetch(`/api/tasks/${activeSession}`)
        if (!res.ok || cancelled) return
        const data = await res.json()
        // a PIPELINE job (running or waiting its turn in the queue) is never a session load:
        // it has its own progress, and taking it for one hid the toolbar of a session whose
        // segmentation sat queued behind another scan for hours (USER 2026-10-09, observatorio)
        const tasks = ((data.tasks || []) as { label: string; pct: number; detail: string; task_type?: string }[])
          .filter(tk => tk.task_type !== 'pipeline' && tk.task_type !== 'export')   // (nor is an export: it reads, in its own process)
        if (tasks && tasks.length > 0) {
          const t = tasks[0]  // show the first active task
          const msg = t.detail ? `${t.label} — ${t.detail}` : t.label
          // Don't set sessionLoading when pipeline is running — pipeline panel already shows progress
          const pr = pipelineRunningRef.current
          const pipelineActive = pr && (pr.status === 'running' || pr.status === 'queued') && pr.session_id === activeSession
          if (!pipelineActive) {
            taskOverlayRef.current = msg
            setSessionLoading(msg)
          }
          // Keep polling while tasks are active
          timer = setTimeout(poll, 3000)
        } else {
          // Tasks done — if overlay was showing a server task, dismiss it (the one THIS poll
          // put up: the closure's sessionLoading/pointCount are the values of the effect's start)
          if (taskOverlayRef.current) {
            const shown = taskOverlayRef.current
            taskOverlayRef.current = null
            setSessionLoading(cur => (cur === shown ? null : cur))
            // Refresh segments in case segmentation tasks finished
            try {
              await reloadSegments(activeSession)
              viewportRef.current?.refreshSegmentOBBs(activeSession)
            } catch { /* silent */ }
          }
        }
      } catch { /* server unreachable, stop polling */ }
    }

    // Check immediately on session load / reconnect
    const initialDelay = setTimeout(poll, 500)

    return () => {
      cancelled = true
      if (timer) clearTimeout(timer)
      clearTimeout(initialDelay)
    }
  }, [activeSession, connected])  

  // Poll frame-extraction progress until it finishes, then refresh the session
  // list so frameCount > 0 and the "+" button becomes the reconstruct hammer.
  const pollVideoExtraction = useCallback((sessionId: string) => {
    const tick = async () => {
      try {
        const r = await fetch(`/api/sessions/${sessionId}/video/extract_progress`)
        if (!r.ok) throw new Error(`HTTP ${r.status}`)
        const p = await r.json()
        if (p.phase === 'extracting') {
          setExtractingSessions(prev => ({ ...prev, [sessionId]: p.pct || 0 }))
          setStatusMessage(tt('video.extracting', { saved: p.saved || 0, total: p.total ? `/${p.total}` : '', pct: p.pct || 0 }))
          setTimeout(tick, 1500)
        } else if (p.phase === 'error') {
          setExtractingSessions(prev => { const n = { ...prev }; delete n[sessionId]; return n })
          setStatusMessage(tt('video.extractFailed', { detail: p.error || '' }))
        } else {
          // done or idle  frames are on disk
          setExtractingSessions(prev => { const n = { ...prev }; delete n[sessionId]; return n })
          setStatusMessage(tt('video.extracted', { n: p.saved || p.frame_count || 0 }))
          connectToServer()
        }
      } catch {
        setExtractingSessions(prev => { const n = { ...prev }; delete n[sessionId]; return n })
        setStatusMessage(tt('video.lostConnection'))
      }
    }
    tick()
  }, [connectToServer])

  // Trigger the hidden file picker for a given session (the "+" button).
  const handlePickVideo = useCallback((sessionId: string) => {
    pendingVideoSession.current = sessionId
    if (videoInputRef.current) {
      videoInputRef.current.value = ''  // allow re-selecting the same file
      videoInputRef.current.click()
    }
  }, [])

  // Upload the chosen video and kick off background extraction.
  const handleVideoSelected = useCallback(async (file: File) => {
    const sessionId = pendingVideoSession.current
    pendingVideoSession.current = null
    if (!sessionId || !token) return
    const id = uploadId('video', sessionId, file.name)
    if (uploadHandles.current.has(id)) { setStatusMessage(tt('uploads.already', { name: file.name })); return }
    setExtractingSessions(prev => ({ ...prev, [sessionId]: 0 }))
    setStatusMessage(tt('uploads.started', { name: file.name }))
    // its progress, speed and time left are in Jobs (the route takes the video whole: a cut upload starts again)
    uploadFiles.current.set(id, file)
    const handle = uploadWhole('video', sessionId, file, `/api/sessions/${sessionId}/video/upload`,
      { 'Authorization': `Bearer ${token}` }, trackUpload)
    uploadHandles.current.set(id, handle)
    const last = await handle.done
    uploadHandles.current.delete(id)
    if (last.phase === 'done') {
      setStatusMessage(tt('uploads.videoDone', { name: file.name }))
      pollVideoExtraction(sessionId)
      return
    }
    setExtractingSessions(prev => { const n = { ...prev }; delete n[sessionId]; return n })
    setStatusMessage(last.phase === 'cancelled' ? tt('uploads.videoCancelled', { name: file.name })
      : tt('video.uploadFailed', { detail: last.detail === 'network' || last.detail === 'timeout' ? tt('uploads.failedNetwork') : last.detail ?? '' }))
  }, [token, pollVideoExtraction, trackUpload])

  const refreshFloorLevel = useCallback(async (sessionId: string) => {
    try {
      const res = await fetch(`/api/segmentation/floor_level/${sessionId}`)
      if (res.ok) {
        const d = await res.json()
        setFloorLevel({ candidates: d.candidates || [], selected: d.selected ?? null })
      }
    } catch { /* panel simply hides the combobox */ }
  }, [])

  // the EXPLICIT floor action (the floor combobox): the server applies it only under the
  // user's rule — docs/plan_determinismo.md point 161 — and never at load (point 158)
  const applyFloorLevel = useCallback(async (
    sessionId: string, mode: 'auto' | 'explicit', instanceId?: number
  ) => {
    try {
      const res = await fetch('/api/segmentation/level_floor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, mode, instance_id: instanceId }),
      })
      if (!res.ok) return
      const d = await res.json()
      if (d.candidates) setFloorLevel({ candidates: d.candidates, selected: d.selected ?? null })
      if (d.leveled && d.changed && d.matrix) {
        viewportRef.current?.setFloorTransform(d.matrix)
        viewportRef.current?.refreshSegmentOBBs(sessionId)
        setStatusMessage(tt('instances.floorLeveled', { mm: d.residual_before_mm ?? '' }))
      }
    } catch { /* non-fatal */ }
  }, [])

  // On session load (once the cloud is in the viewer) only the floor candidates are READ
  // for the combobox. OPENING NEVER WRITES (docs/plan_determinismo.md points 158 / 161,
  // 2026-10-08): the automatic re-levelling that ran here ('auto_if_needed' — a 1 cm /
  // 0.5° bar on an unseeded plane, rewriting the floor frame, every OBB and the store at
  // every open) is gone; levelling is the explicit floor action, judged by the user's rule.
  useEffect(() => {
    if (!activeSession || pointCount <= 0) return
    if (floorLevelCheckedRef.current === activeSession) return
    floorLevelCheckedRef.current = activeSession
    refreshFloorLevel(activeSession)
  }, [activeSession, pointCount, refreshFloorLevel])

  const handleReconstruct = useCallback(async (sessionId: string) => {
    setPipelineDialogSession(sessionId)
    setPipelineSegment([])
    // Fetch available scans for this project
    try {
      const res = await fetch(`/sessions/${sessionId}/scans`)
      if (res.ok) {
        const data = await res.json()
        const scans = data.scans || []
        setScansList(scans)
        // Pre-select only scans NOT currently being rebuilt
        const pr = pipelineRunningRef.current
        const isActive = pr && (pr.status === 'running' || pr.status === 'queued') && pr.session_id === sessionId
        // If pipeline is active but scans list is missing, treat ALL as rebuilding
        const rebuildingKeys = isActive ? (pr.scans || scans.map((s: any) => s.key)) : []
        const selected = scans.filter((s: any) => !rebuildingKeys.includes(s.key)).map((s: any) => s.key)
        setSelectedScans(selected)
        // Resume detection: if any selected scan has a partial (cached but
        // unfinished) reconstruction, default "Replace existing outputs" to OFF
        // so Run completes the missing parts instead of wiping the cache.
        const anyPartial = scans.some((s: any) => selected.includes(s.key) && s.recon_state === 'partial')
        setPipelineReplace(!anyPartial)
      } else {
        setScansList([])
        setSelectedScans([])
      }
    } catch {
      setScansList([])
      setSelectedScans([])
    }
    setPipelineDialogOpen(true)
  }, [])

  // "Reconstruir" goes over HTTP and NEVER loads the session (USER 2026-10-05: the
  // order used to travel on the viewer socket after loading the session, the socket
  // choked on the segmentation broadcast and the order was lost in silence — three
  // sent, one arrived). The jobs list polls /api/pipelines/active, so progress shows
  // whether or not a viewer socket is open.
  const handlePipelineRun = useCallback(async () => {
    if (!pipelineDialogSession) return
    if (selectedScans.length === 0) return
    const session = pipelineDialogSession
    const scans = [...selectedScans]
    setPipelineDialogOpen(false)
    try {
      const r = await fetch('/api/pipeline/run', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: session, replace: pipelineReplace, scans, segment: pipelineSegment.filter(k => scans.includes(k)) }),
      })
      const d = await r.json().catch(() => ({}))
      if (!r.ok || !d.ok) { setStatusMessage(d.detail || d.error || `${session}: reconstruction command rejected`); return }
      setPipelineRunning({ session_id: session, status: 'queued', current_stage_idx: -1, stages: [], scans })
      setStatusMessage(tt('pipeline.started', { session, n: scans.length }))
    } catch (e) {
      setStatusMessage(`${session}: ${e}`)
    }
  }, [pipelineDialogSession, pipelineReplace, selectedScans, pipelineSegment])

  // Autosegment (USER 2026-10-05): the segmentation chain on demand, prompts editable
  // USER 2026-11-05: "GenRecon es un botón más, como el de autosegmentar": the mesh of the OPEN scan, with the
  // confidence chosen in its window — an order of the GenRecon stage alone (pipeline.auto_genrecon is off)
  const [genreconOpen, setGenreconOpen] = useState(false)
  // the exporter (USER 2026-11-17: "hagamos un exportador … que la persona lo pueda descargar en su maquina")
  // THE SESSION'S DOWNLOAD WINDOW (USER 2026-11-19): opened by the Download button of a session's row — the
  // session as it is (its scans ticked) or an export for other programs; there is no other Export. `n` makes
  // each opening a new window (its ticks start clean).
  const [downloadDialog, setDownloadDialog] = useState<{ session: string; section: DownloadSection; n: number } | null>(null)
  const openDownload = useCallback((session: string, section: DownloadSection) => setDownloadDialog({ session, section, n: Date.now() }), [])
  const runGenrecon = useCallback(async (confidence: number): Promise<true | string> => {
    if (!activeSession) return 'no session'
    const rr = await fetch('/api/pipeline/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: activeSession, replace: false, scans: activeScanTab ? [activeScanTab] : [],
                             autosegment: { stages: { genrecon: true }, genrecon_confidence: confidence } }),
    })
    const dd = await rr.json().catch(() => ({}))
    if (!rr.ok || !dd.ok) { setStatusMessage(dd.detail || dd.error || 'GenRecon: command rejected'); return String(dd.detail || dd.error || 'GenRecon: command rejected') }
    setGenreconOpen(false)
    setStatusMessage(tt('genrecon.started', { session: activeSession, pct: Math.round(confidence * 100) }))
    return true
  }, [activeSession, activeScanTab])

  const openAutosegment = useCallback(async () => {
    if (!activeSession) return
    setAutosegState(null)
    setAutosegLoading(true)
    setAutosegOpen(true)
    // per SCAN (USER 2026-10-06): the open scan comes marked; the prompts shown are that scan's
    setAutosegScans(activeScanTab ? [activeScanTab] : [])
    try {
      const q = activeScanTab ? `?scan=${encodeURIComponent(activeScanTab)}` : ''
      const r = await fetch(`/api/autosegment/${activeSession}${q}`)
      const d = await r.json()
      if (d.ok) setAutosegState(d as AutosegmentState)
      else setStatusMessage(d.detail || d.error || 'autosegment: state unavailable')
    } catch (e) {
      setStatusMessage(`autosegment: ${e}`)
    } finally {
      setAutosegLoading(false)
    }
  }, [activeSession, activeScanTab])

  const runAutosegment = useCallback(async (vlmPrompt: string, sam3Prompts: string[], stages: AutosegmentStages, scansOfCommand?: string[]): Promise<true | string> => {
    // (`scansOfCommand`: the scans STAC was asked for — the window's ticked ones otherwise)
    const autosegScans = scansOfCommand ?? autosegScansTicked
    if (!activeSession || autosegScans.length === 0) return 'no scan'
    // the SAM3 prompts travel only when SAM3 runs WITHOUT a new VLM pass (a VLM pass makes them)
    const sam3List = stages.sam3 && !stages.vlm ? sam3Prompts : undefined
    // the prompts are saved in EACH marked scan (the session's record), then ONE order queues one task per scan.
    // A save the server refuses as BUSY (409: a job of that scan is queued or running with other prompts —
    // point 162) does not stop the order: the order carries its own prompts and the job writes them into the
    // scan when it runs (deliver_job_inputs); the refusal is only reported.
    const deferred: string[] = []
    for (const scan of autosegScans) {
      const body: Record<string, unknown> = { vlm_prompt: vlmPrompt, scan }
      if (sam3List) body.sam3_prompts = sam3List
      const r = await fetch(`/api/autosegment/${activeSession}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      const d = await r.json().catch(() => ({}))
      if (!r.ok || !d.ok) {
        const busy = r.status === 409 && (d.busy === true || d.detail?.busy === true)
        if (!busy) { const why = String(d.detail?.error || d.detail || d.error || `autosegment ${scan}: prompts not saved`); setStatusMessage(why); return why }
        deferred.push(scan)
      }
    }
    // THE PROMPTS TRAVEL WITH THE ORDER (docs/plan_determinismo.md point 162): the command itself carries
    // the VLM prompt and the SAM3 list — the job runs with THESE, whatever the scan's files say by then
    const autosegment: Record<string, unknown> = { stages, vlm_prompt: vlmPrompt }
    if (sam3List) autosegment.sam3_prompts = sam3List
    const rr = await fetch('/api/pipeline/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ session_id: activeSession, replace: false, scans: autosegScans, autosegment }),
    })
    const dd = await rr.json().catch(() => ({}))
    if (!rr.ok || !dd.ok) { const why = String(dd.detail || dd.error || 'autosegment: command rejected'); setStatusMessage(why); return why }
    setAutosegOpen(false)
    const note = deferred.length ? ` — ${deferred.join(', ')}: a job is active, the queued job writes the prompts when it runs` : ''
    setStatusMessage(tt('autosegment.started', { session: `${activeSession} (${autosegScans.length})` }) + note)
    return true
  }, [activeSession, autosegScansTicked])

  const handlePipelineCancel = useCallback(() => {
    const targetSession = pipelineRunning?.session_id || activeSession
    if (!targetSession) return
    viewportRef.current?.sendCommand({ type: 'cancel_pipeline', session_id: targetSession })
    setPipelineRunning(null)
    setStatusMessage(tt('pipeline.cancelled'))
  }, [activeSession, pipelineRunning])

  const handlePipelineProgress = useCallback((data: Record<string, unknown>) => {
    const newState: PipelineState = {
      session_id: (data.session_id as string) || undefined,
      status: (data.status as string) || 'running',
      current_stage_idx: (data.current_stage_idx as number) ?? -1,
      stages: (data.stages as PipelineStageInfo[]) || [],
    }
    const terminal = newState.status === 'done' || newState.status === 'failed'
      || newState.status === 'cancelled'
    // Exit the "stage pipeline" UI IMMEDIATELY on completion. The old code kept the
    // running state for 5s, so right after the cloud arrived the viewer still looked
    // like the pipeline was running ("vuelve a poner stage pipeline").
    if (terminal) {
      setPipelineRunning(null)
    } else {
      setPipelineRunning(prev => ({ ...newState, scans: prev?.scans }))
    }
    // Update status bar with current stage info (concise: stage + percentage only)
    const currentStage = newState.stages[newState.current_stage_idx]
    if (currentStage) {
      const pct = Math.round(currentStage.pct)
      // Short message for status bar; verbose detail stays in Pipeline dialog only
      const shortMsg = currentStage.message?.length > 60
        ? currentStage.message.slice(0, 57) + '…'
        : currentStage.message
      setStatusMessage(`${currentStage.label}: ${shortMsg || ''} ${pct} %`)
    }
    // Dead-socket FALLBACK only: if the WS reconnected during a long pipeline, the
    // backend's _on_pipeline_complete closure sent potree_ready on the now-dead socket,
    // so no cloud arrives on THIS live socket  reload the session. If the cloud DID load
    // here (the normal case), do NOTHING. The old code unconditionally clearScene()'d +
    // reloaded, which WIPED the cloud potree_ready had just loaded  the viewer got stuck
    // and only a backend restart + manual reload recovered it. No clearScene now: the
    // potree_ready handler already disposes/replaces the loader on reload.
    if (newState.status === 'done' && newState.session_id) {
      const sid = newState.session_id
      const doneAt = Date.now()
      setCertifyRefresh(v => v + 1)
      setTimeout(() => {
        if (lastCloudLoadAtRef.current >= doneAt) return  // cloud arrived on this socket  keep it
        if (activeSessionRef.current !== sid) return       // another session's job: the one on screen stays
        viewportRef.current?.sendCommandPreserveCamera({ type: 'load_session', session_id: sid })
      }, 8000)
    }
  }, [])

  const handleSegment = useCallback((sessionId: string) => {
    viewportRef.current?.sendCommand({ type: 'set_prompt', prompt: 'auto' })
    setStatusMessage(tt('segmentation.segmenting', { session: sessionId }))
  }, [])

  const handleUnload = useCallback(() => {
    viewportRef.current?.clearScene()
    viewportRef.current?.sendCommand({ type: 'cleared' })
    setActiveSession(null)
    setSegments([])
    setBimModels([]); setBimAvailable([]); setBimHidden([])
    setPointCount(0)
    setCloudEverShown(false)
    setStatusMessage('')
  }, [])

  // ── Auto-load viewer prefs from server AFTER cloud finishes loading ──
  // Triggered when pointCount goes from 0 to >0 (cloud ready, all reset callbacks done)
  const prefsLoadedRef = useRef(false)
  const prevPointCountRef = useRef(0)
  useEffect(() => {
    const wasZero = prevPointCountRef.current === 0
    prevPointCountRef.current = pointCount
    if (!wasZero || pointCount === 0) return  // Only trigger on 0  N transition
    if (!activeSession || !token) return
    prefsLoadedRef.current = false
    fetch(`/api/sessions/${activeSession}/prefs`, {
      headers: { 'Authorization': `Bearer ${token}` }
    })
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json() })
      .then(prefs => {
        setPointSize(typeof prefs.pointSize === 'number' ? prefs.pointSize : DEFAULT_POINT_SIZE)
        setConfidenceThreshold(typeof prefs.confidenceThreshold === 'number' ? prefs.confidenceThreshold : 0.0)
        setPointBudget(typeof prefs.pointBudget === 'number' ? prefs.pointBudget : 10_000_000)
        // USER 2026-11-05 ("la muestra instantáneamente y después la apaga"): a session OPENS with its cloud on screen.
        // Light 0 paints every point black (colour × light) and opacity 0 discards them — the state left behind
        // when the cloud was turned off to look at a mesh (pccr, zaragoza, station had both saved at 0). Those two
        // are restored only when they still show the cloud; 0 opens at 1.
        const visible = (v: unknown) => typeof v === 'number' && Number.isFinite(v) && v > 0
        setLightIntensity(visible(prefs.lightIntensity) ? prefs.lightIntensity : 1.0)
        setPointOpacity(visible(prefs.pointOpacity) ? prefs.pointOpacity : 1.0)
        setSceneLook(parseLook(prefs.sceneLook))
        setTimeout(() => { prefsLoadedRef.current = true }, 300)
      })
      .catch(() => {
        // the preferences could NOT be read (the login no longer valid, the server away): what the user has on
        // screen stays — it was put back to the defaults, 5 for the point size — and nothing is saved over the
        // stored ones until they are read (prefsLoadedRef stays false)
      })
  }, [pointCount])  

  // ── Auto-save viewer prefs to server on change (debounced) ──
  const prefsSaveTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(() => {
    if (!prefsLoadedRef.current || !activeSession || !token) return
    if (prefsSaveTimer.current) clearTimeout(prefsSaveTimer.current)
    prefsSaveTimer.current = setTimeout(() => {
      fetch(`/api/sessions/${activeSession}/prefs`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${token}`
        },
        body: JSON.stringify({ pointSize, confidenceThreshold, pointBudget, lightIntensity, pointOpacity, sceneLook })
      }).catch(() => {})
    }, 500)
    return () => { if (prefsSaveTimer.current) clearTimeout(prefsSaveTimer.current) }
  }, [pointSize, confidenceThreshold, pointBudget, lightIntensity, pointOpacity, sceneLook])

  // ── Sábana: Generate comparison (auto_match  compare  show via Potree) ──
  // Open the comparison dialog (shows toggle inside)
  const handleGenerateComparison = useCallback(() => {
    if (!activeSession) return
    setCompareDialogOpen(true)
  }, [activeSession])

  // Actually run the comparison after dialog confirm
  const runComparison = useCallback(async (registration?: unknown, toleranceMm?: number) => {
    if (!activeSession) return
    // (a click passes its event: only 'auto' / 'manual' is a registration asked for by command)
    const useManualAlignment = registration === 'manual' ? true : registration === 'auto' ? false : manualAlignmentChosen
    setCompareDialogOpen(false)
    setSabanaLoading(true)
    setSabanaMetrics(null)
    if (sabanaVisible) setSabanaVisible(false)
    viewportRef.current?.sendCommand({ type: 'load_session', session_id: activeSession })
    viewportRef.current?.setOBBsVisible(true)
    setActivePanel('bim')
    setStatusMessage(useManualAlignment ? tt('deviation.runningManual') : tt('deviation.runningAuto'))
    try {
      // the scan ON SCREEN is the one compared (a project holds several)
      const scanQuery = activeScanTab ? `?scan=${encodeURIComponent(activeScanTab)}` : ''
      const matchRes = await fetch(`/api/bim/auto_match/${activeSession}${scanQuery}`)
      const matchData = await matchRes.json()
      if (!matchData.matches?.length) {
        setStatusMessage(matchData.error ? tt('deviation.failed', { detail: matchData.error }) : tt('deviation.noMatches'))
        setSabanaLoading(false)
        return
      }
      const compareRes = await fetch('/api/bim/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: activeSession,
          matches: matchData.matches,
          skip_registration: useManualAlignment,
          scan: activeScanTab || null,
          tolerance_mm: typeof toleranceMm === 'number' ? toleranceMm : deviationTolerance,
        }),
      })
      // The server answers at once and compares in its own process (minutes on a scan of today):
      // its state is asked for until it ends.
      const compareData = await compareRes.json()
      if (!compareRes.ok) {
        const why = compareData.error || (typeof compareData.detail === 'string' ? compareData.detail : '')
        setStatusMessage(tt('deviation.failed', { detail: why }))
        setSabanaLoading(false)
        return
      }
      await followComparison(activeSession, activeScanTab ?? null, compareData)
    } catch (e: any) {
      setStatusMessage(tt('deviation.failed', { detail: e.message }))
    }
    setSabanaLoading(false)
  }, [activeSession, activeScanTab, sabanaVisible, manualAlignmentChosen, followComparison, deviationTolerance])

  // ── Sábana: Toggle visibility via Potree streaming ──
  const handleToggleSabana = useCallback(() => {
    if (!activeSession) return
    if (sabanaVisible) {
      // Toggle OFF: the scan's cloud set aside for the sheet comes back where the camera is, the BIM models and meshes
      // untouched (USER 2026-11-28: "cuando salgo del mapa de calor para ver nuevamente la nube, me muestra la vista por
      // defecto … debe mostrarme la posicion que el usuario tiene elegida"); the session is loaded again only when no
      // cloud was set aside (camera preserved)
      const vp = viewportRef.current
      if (vp?.restoreScanCloud()) vp.clearDeviationSurface()
      else vp?.sendCommandPreserveCamera({ type: 'load_session', session_id: activeSession })
      viewportRef.current?.setOBBsVisible(true)
      setSabanaVisible(false)
      setSabanaMetrics(null)
      setStatusMessage(tt('deviation.reloadingCloud'))
      setActivePanel('bim')
      return
    }
    // Toggle ON  load sábana + hide OBBs + fetch analysis meta
    setStatusMessage(tt('deviation.loading'))
    viewportRef.current?.sendCommand({ type: 'load_sabana', session_id: activeSession })
    if (activeTool === 'align') setActiveTool('navigate')
    setSabanaVisible(true)
    // Fetch full metadata  show analysis panel
    fetch(`/api/sessions/${activeSession}/sabana/meta`)
      .then(r => r.ok ? r.json() : null)
      .then(fullMeta => {
        if (fullMeta) {
          setSabanaMetrics(fullMeta)
        }
      })
      .catch(() => { })
  }, [activeSession, sabanaVisible])
  // (the assistant's colour action — declared above — reads these)
  const sabanaVisibleRef = useRef(false)
  sabanaVisibleRef.current = sabanaVisible
  const handleToggleSabanaRef = useRef<() => void>(() => undefined)
  handleToggleSabanaRef.current = handleToggleSabana


  const hasSession = activeSession !== null
  // ── Shell wiring (prompt_ui.txt §5): layout regions, palette, toasts ──
  const { t, fmt, lang, setLang } = useI18n()
  const layout = useLayout()
  const { notify } = useToast()

  // THE GLOBE (features/globe — USER 2026-11-24: "en el panel izquierdo debe haber una opción con icono de mundo …
  // cuando selecciono alguno de los pines, me lleva a ese lugar del mapa … y abre la sesión por defecto"): the
  // works and their places, the one being placed, the one to fly to
  const [geoProjects, setGeoProjects] = useState<GeoProject[]>([])
  const [geoLoading, setGeoLoading] = useState(false)
  const [geoError, setGeoError] = useState<string | null>(null)
  const [locating, setLocating] = useState<string | null>(null)       // the work whose Location window is open
  const [globeFocus, setGlobeFocus] = useState<{ sid: string; n: number } | null>(null)
  // THE GLOBE STAYS while its section is the current one, its list (the left panel) shown or hidden over it (USER
  // 2026-11-25: "si vuelvo a presionar el icono del globo cuando esta el globo puesto no debe sacar el globo, debe
  // ocultar el panel como en el resto de las barras laterales, sino en celulares no se puede ver"): the globe's icon
  // hides and shows its list like every other section's; choosing another section, or opening a work from a pin, gives
  // the screen back to the 3D viewer
  const globeListOpen = layout.state.leftTab === 'globe'
  const [globeOn, setGlobeOn] = useState(globeListOpen)
  useEffect(() => {
    if (layout.state.leftTab === 'globe') setGlobeOn(true)
    else if (layout.state.leftTab) setGlobeOn(false)
  }, [layout.state.leftTab])
  const refreshGeo = useCallback(async () => {
    setGeoLoading(true)
    try { setGeoProjects(await fetchGeoProjects()); setGeoError(null) }
    catch (e) { setGeoError(e instanceof Error ? e.message : String(e)) }
    finally { setGeoLoading(false) }
  }, [])
  // the places are read when the globe opens and whenever the sessions change (the sessions list marks the placed ones)
  useEffect(() => { if (globeOn) void refreshGeo() }, [globeOn, refreshGeo])
  const sessionIds = sessions.map(s => s.id).join('|')
  useEffect(() => { if (sessionIds) void refreshGeo() }, [sessionIds, refreshGeo])
  const geoPlaced = useMemo(() => Object.fromEntries(geoProjects.filter(p => p.georef).map(p => [p.session_id, p.georef!])),
    [geoProjects])
  const flyToWork = useCallback((sid: string) => setGlobeFocus(f => ({ sid, n: (f?.n ?? 0) + 1 })), [])
  const onLocated = useCallback(async (sid: string) => {
    setLocating(null)
    await refreshGeo()
    notify(t('globe.saved', { name: sid }), { tone: 'ok' })
  }, [refreshGeo, notify, t])
  const removePlace = useCallback(async (sid: string) => {
    try { await removeGeoref(sid, token); await refreshGeo() }
    catch (e) { setGeoError(e instanceof Error ? e.message : String(e)) }
  }, [token, refreshGeo])
  // a work touched in the globe's list: the globe flies there and the list steps aside (USER 2026-11-25: "cuando abro
  // un proyecto en el globo, es decir que toco la lista debe ocultarse la lista para que en celulares pueda ver el globo")
  const showFromGlobeList = useCallback((sid: string) => { flyToWork(sid); layout.setLeftTab(null) }, [flyToWork, layout])
  const [paletteOpen, setPaletteOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [selectedSegmentId, setSelectedSegmentId] = useState<number | null>(null)
  // Select an object and FLY TO it (USER 2026-09-21) — the instance list's click, and the
  // assistant's answer about an object (USER 2026-10-09: "debe mover la escena y enfocar
  // exactamente el elemento como si lo hubiera clickeado"). The frame comes from the
  // instance's own OBB, so a 9 m floor and a 20 cm light both fill the view; an instance with
  // no OBB (just propagated, no points) simply does not move the camera.
  const selectSegmentRef = useRef<(id: number | null, fromModel?: boolean) => void>(() => {})
  const selectSegment = useCallback((id: number | null, fromModel = false) => selectSegmentRef.current(id, fromModel), [])
  const focusSegmentsRef = useRef<(ids: number[]) => void>(() => {})
  const focusSegments = useCallback((ids: number[]) => focusSegmentsRef.current(ids), [])
  selectSegmentRef.current = (id: number | null, fromModel = false) => {
    setSelectedSegmentId(id)
    if (id == null) return
    // A TOUCH ON THE MODEL OPENS NO PANEL (USER 2026-11-19: "siempre que toque un objeto no quiero ni que abra el
    // panel lateral derecho ni el izquierdo, nunca"): the object is selected — its box, its dimensions — and
    // the panels stay as he has them. (A selection from the list or the palette still shows its properties;
    // the chat stays open when it is the inspector's tab: switching would close it.)
    // (where the page holds one side panel at a time, the list he is choosing from is not closed for it)
    if (!fromModel && layout.state.inspectorTab !== 'assistant' && !layout.panelsExclusive()) layout.openInspector('properties')
    const seg = segments.find(s => s.id === id)
    if (seg?.focus) viewportRef.current?.flyToPoint(seg.focus.center, seg.focus.radius)
  }
  // several objects (a distance, a clearance): the first is selected, the view frames them all
  // (from the assistant: the chat stays open — no inspector switch, it would close the chat)
  focusSegmentsRef.current = (ids: number[]) => {
    const segs = ids.map(i => segments.find(s => s.id === i)).filter((s): s is SegmentInstance => !!s)
    if (!segs.length) return
    setSelectedSegmentId(segs[0].id)
    const framed = segs.filter(s => s.focus).map(s => s.focus!)
    if (!framed.length) return
    const c = [0, 1, 2].map(k => framed.reduce((a, f) => a + f.center[k], 0) / framed.length) as [number, number, number]
    const r = Math.max(...framed.map(f => Math.hypot(f.center[0] - c[0], f.center[1] - c[1], f.center[2] - c[2]) + f.radius))
    viewportRef.current?.flyToPoint(c, r)
  }
  // Evaluation volumes are the SCENE's, whoever made them (the assistant or the user): drawn,
  // listed in Instances, deletable — they do not leave with the chat (USER 2026-10-09)
  const [userVolumes, setUserVolumes] = useState<UserVolume[]>([])
  const refreshVolumes = useCallback(async () => {
    if (!activeSession) { setUserVolumes([]); return }
    try {
      const r = await fetch('/api/scene/volumes/list', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                                        body: JSON.stringify({ session_id: activeSession }) })
      const d = await r.json()
      const vols: UserVolume[] = Array.isArray(d.volumes) ? d.volumes : []
      setUserVolumes(vols)
      for (const v of vols) viewportRef.current?.addUserVolume(v)
    } catch { /* no instance store yet */ }
  }, [activeSession])
  useEffect(() => { refreshVolumes() }, [refreshVolumes, cloudEverShown])
  const deleteVolume = useCallback(async (id: number) => {
    try {
      await fetch('/api/scene/volumes/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                                 body: JSON.stringify({ session_id: activeSession, volume_id: id }) })
    } catch { /* the list below is refreshed either way */ }
    viewportRef.current?.removeUserVolume(id)
    setUserVolumes(prev => prev.filter(v => v.volume_id !== id))
  }, [activeSession])
  const focusVolume = useCallback((id: number) => {
    const v = userVolumes.find(x => x.volume_id === id)
    if (v) viewportRef.current?.flyToPoint(v.center as [number, number, number], Math.max(0.5, Math.hypot(v.size[0], v.size[1], v.size[2]) / 2))
  }, [userVolumes])
  // Esc deselects the object: its OBB and dimensions go (USER 2026-10-09)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      const el = e.target as HTMLElement | null
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable)) return
      setSelectedSegmentId(null)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  // the list's OBB / visible boxes for every kind of row (USER 2026-10-09): OBBs off by default
  const [obbKeys, setObbKeys] = useState<Set<string>>(new Set())
  const [placedObb, setPlacedObb] = useState<Set<number>>(new Set())
  const [volumeHidden, setVolumeHidden] = useState<Set<number>>(new Set())
  // the cubes of the session's cut (USER 2026-11-06): listed in the Instances tab, each shown / hidden there;
  // another session starts with every cube hidden (the viewer forgets its choices with it)
  const [cubes, setCubes] = useState<CubeInfo[]>([])
  const [cubeVisible, setCubeVisible] = useState<Set<number>>(new Set())
  useEffect(() => { setCubes([]); setCubeVisible(new Set()) }, [activeSession])
  const [volumeObb, setVolumeObb] = useState<Set<number>>(new Set())
  const flip = <K,>(set: Set<K>, k: K, on: boolean) => { const n = new Set(set); if (on) n.add(k); else n.delete(k); return n }
  const toggleObb = useCallback((key: string, on: boolean) => {
    setObbKeys(prev => flip(prev, key, on)); viewportRef.current?.toggleOBB(key, on)
  }, [])
  const togglePlacedObb = useCallback((id: number, on: boolean) => {
    setPlacedObb(prev => flip(prev, id, on)); viewportRef.current?.setSceneObjectObb(id, on)
  }, [])
  const toggleVolume = useCallback((id: number, visible: boolean) => {
    setVolumeHidden(prev => flip(prev, id, !visible)); viewportRef.current?.setVolumeVisible(id, visible)
  }, [])
  const toggleVolumeObb = useCallback((id: number, on: boolean) => {
    setVolumeObb(prev => flip(prev, id, on)); viewportRef.current?.setVolumeObb(id, on)
  }, [])
  useEffect(() => { setObbKeys(new Set()); setPlacedObb(new Set()); setVolumeHidden(new Set()); setVolumeObb(new Set()) }, [activeSession])
  // THE CHAT DRIVES THE VIEWER (USER 2026-10-09): every `viewer` action its tools return is
  // performed here, with the same handlers the list and the view controls use
  const viewerActionRef = useRef<(a: Record<string, unknown>) => void>(() => {})
  const runViewerAction = useCallback((a: Record<string, unknown>) => viewerActionRef.current(a), [])
  viewerActionRef.current = (a: Record<string, unknown>) => {
    const ids = Array.isArray(a.ids) ? (a.ids as number[]) : []
    const vp = viewportRef.current
    const setVis = (pick: (s: SegmentInstance) => boolean | null) => {
      const next = segments.map(s => { const v = pick(s); return v == null ? s : { ...s, visible: v } })
      next.forEach(s => { vp?.setSegmentVisibility(s.classId, s.visible); vp?.toggleOBB(s.key, s.visible && obbKeys.has(s.key)) })
      setSegments(next)
    }
    switch (a.action) {
      case 'focus': focusSegmentsRef.current(ids); break
      case 'select': {
        // "SHOW ME / SELECT <an object>" (server phase5_qa/selection.py — USER 2026-11-24: "no me los muestra
        // como si yo lo tocara en la pantalla"): as a touch on the model — its box and dimensions, the camera
        // on it, nothing filtered, no panel. Several of one label: the one nearest the camera is selected and
        // all of them are framed. A hidden one is shown first (a touch could not reach it).
        const targets = ids.map(i => segments.find(s => s.id === i)).filter((s): s is SegmentInstance => !!s)
        if (!targets.length) break
        if (targets.some(s => !s.visible)) setVis(s => (ids.includes(s.id) ? true : null))
        const cam = vp?.getCameraPosition() ?? null
        const dist = (s: SegmentInstance) => (cam && s.focus
          ? Math.hypot(s.focus.center[0] - cam[0], s.focus.center[1] - cam[1], s.focus.center[2] - cam[2])
          : Number.POSITIVE_INFINITY)
        const pick = targets.reduce((a, b) => (dist(b) < dist(a) ? b : a))
        focusSegmentsRef.current([pick.id, ...targets.filter(s => s !== pick).map(s => s.id)])
        break
      }
      case 'visibility': setVis(s => (ids.includes(s.id) ? !!a.visible : null)); break
      case 'show_only': setVis(s => ids.includes(s.id)); break
      case 'show_all': setVis(() => true); break
      case 'obb': ids.forEach(id => { const seg = segments.find(s => s.id === id); if (seg) toggleObb(seg.key, !!a.on) }); break
      case 'view': if (a.view === 'home') vp?.resetCamera(); else vp?.setStandardView(a.view as ViewPreset); break
      case 'orbit': {
        // a visible turn, not a jump: the orbit in steps over ~1 s
        const steps = 40, yaw = THREE_DEG * Number(a.yaw_deg || 0) / steps, pitch = -THREE_DEG * Number(a.pitch_deg || 0) / steps
        for (let k = 1; k <= steps; k++) setTimeout(() => viewportRef.current?.orbitBy(yaw, pitch), k * 25)
        break
      }
      case 'travel': {
        focusSegmentsRef.current(ids.slice(0, 1))
        if (ids.length > 1) setTimeout(() => focusSegmentsRef.current(ids.slice(1, 2)), 2200)
        break
      }
      // (the real colour or the stored comparison's deviation: the status and votes colourings are gone)
      case 'color': if ((a.mode === 'deviation') !== sabanaVisibleRef.current) handleToggleSabanaRef.current(); break
      case 'clear': setSelectedSegmentId(null); vp?.clearAssistantViz(); break
    }
  }
  const [cursor, setCursor] = useState<{ x: number; y: number; z: number } | null>(null)
  const [readouts, setReadouts] = useState<ReadoutAnchor[]>([])
  // the scan's stored calibration measurements, drawn on the model: the ones of the CURRENT geometry epoch (a stale
  // one was picked on another cloud: its points are no longer on this one)
  const [calibrationSummary, setCalibrationSummary] = useState<CalSummary | null>(null)
  // THE STORED MEASUREMENTS ON THE MODEL: off unless the user turns them on in the Calibration window, and off
  // again with every other session or scan (USER 2026-11-28: "no deben quedar ahi mostrados, de ultima que los pueda
  // prender y apagar, pero no de forma permanente" / "en la de calibracion")
  const [calibrationMarksOn, setCalibrationMarksOn] = useState(false)
  const calibrationMarksOnRef = useRef(false)
  calibrationMarksOnRef.current = calibrationMarksOn
  const calibrationMarksRef = useRef<{ marks: CalibrationMark[]; planes: CalibrationPlane[] }>({ marks: [], planes: [] })
  const showCalibrationMarks = useCallback(() => {
    const { marks, planes } = calibrationMarksRef.current
    if (calibrationMarksOnRef.current) viewportRef.current?.setCalibrationMarks(marks, planes)
    else viewportRef.current?.setCalibrationMarks([], [])
  }, [])
  const drawCalibrationMarks = useCallback((measurements: CalMeasurement[], summary: CalSummary, planes: CalPlane[] = []) => {
    setCalibrationSummary(summary)
    const stale = new Set([...summary.rows.filter(r => r.stale).map(r => r.id), ...(summary.planes ?? []).filter(pl => pl.stale).map(pl => pl.id)])
    calibrationMarksRef.current = {
      marks: measurements.filter(m => !stale.has(m.id)).map(m => ({ id: m.id, a: m.a, b: m.b, metres: m.measured_m, role: m.role })),
      planes: planes.filter(pl => !stale.has(pl.id)).map(pl => ({ id: pl.id, points: pl.points, label: pl.label, inclinationDeg: pl.inclination_deg })),
    }
    showCalibrationMarks()
  }, [showCalibrationMarks])
  useEffect(() => { showCalibrationMarks() }, [calibrationMarksOn, showCalibrationMarks])
  useEffect(() => {
    calibrationMarksRef.current = { marks: [], planes: [] }
    setCalibrationMarksOn(false)
    viewportRef.current?.setCalibrationMarks([])
    setCalibrationSummary(null)
    if (!activeSession || !cloudEverShown) return
    let cancelled = false
    fetch(`/api/calibration/${encodeURIComponent(activeSession)}${activeScanTab ? `?scan_key=${encodeURIComponent(activeScanTab)}` : ''}`)
      .then(r => (r.ok ? r.json() : null))
      .then(d => {
        if (cancelled || !d?.summary) return
        drawCalibrationMarks(d.document?.measurements ?? [], d.summary, d.document?.planes ?? [])
        // said as the cloud opens (USER 2026-11-13: "para mostrarle al usuario que esa nube aun no esta calibrada")
        if (d.summary.state === 'uncalibrated') setStatusMessage(tt('calibration.openUncalibrated'))
      })
      .catch(() => { /* a scan with no calibration yet */ })
    return () => { cancelled = true }
  }, [activeSession, activeScanTab, cloudEverShown, drawCalibrationMarks])
  const [metersPerPixel, setMetersPerPixel] = useState<number | null>(null)
  const [certifyState, setCertifyState] = useState<any>(null)
  const [activeTasks, setActiveTasks] = useState<JobTask[]>([])
  const canManage = user?.role === 'admin' || user?.role === 'manager'

  useEffect(() => { setSelectedSegmentId(null); setReadouts([]) }, [activeSession])
  // geometry epoch for the status bar: certify state (re-read with the kit)
  useEffect(() => {
    if (!activeSession) { setCertifyState(null); return }
    let cancelled = false
    fetch(`/api/certify/state/${activeSession}`).then(r => (r.ok ? r.json() : null)).then(st => { if (!cancelled) setCertifyState(st) }).catch(() => {})
    return () => { cancelled = true }
  }, [activeSession, certifyRefresh])
  // EVERY running server task, of every session, for the Jobs dock and the count on the console icon (USER
  // 2026-11-19: "deberia figurar en jobs" / "en el icono de consola deberia figurar el numero de tareas que se
  // estan ejecutando o en cola") — an export, a comparison, a fusion… (pipeline jobs: /api/pipelines/active)
  useEffect(() => {
    if (!connected) { setActiveTasks([]); return }
    let stop = false
    const poll = async () => {
      try {
        const d = await fetch('/api/tasks').then(r => r.json())
        // (a pipeline job is registered there too, as type 'pipeline': it has its own rows — the followed job's stages
        //  and the queue, from /api/pipelines/active — and counted here as well it showed 2 for one reconstruction)
        const next: JobTask[] = (d.tasks || []).filter((x: any) => x.task_type !== 'pipeline').map((x: any) => ({ id: String(x.task_id ?? ''), session: String(x.session_id ?? ''), type: String(x.task_type ?? ''),
                                                                  label: x.label || x.task_type || '', pct: x.pct || 0, detail: x.detail || '' }))
        // (the same list is the same state: the app is not drawn again every poll)
        if (!stop) setActiveTasks(prev => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next))
      } catch { /* keep last */ }
    }
    void poll()
    const iv = setInterval(poll, 4000)
    return () => { stop = true; clearInterval(iv) }
  }, [connected])

  // keyboard: palette, inspector, left panel, console, reset camera
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tgt = e.target as HTMLElement | null
      const typing = tgt && (tgt.tagName === 'INPUT' || tgt.tagName === 'TEXTAREA' || tgt.isContentEditable)
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setPaletteOpen(o => !o); return }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'j') { e.preventDefault(); layout.toggleInspector(); return }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'b') { e.preventDefault(); layout.setLeftTab(layout.state.leftTab ? null : 'sessions'); return }
      if ((e.ctrlKey || e.metaKey) && e.key === '`') { e.preventDefault(); if (layout.state.dockOpen && layout.state.dockTab === 'console') layout.setDockOpen(false); else layout.openDock('console'); return }
      if (typing) return
      if (e.key === 'Home') { viewportRef.current?.resetCamera(); e.preventDefault() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [layout])

  const report = useCallback((msg: string, tone: 'ok' | 'err' | 'warn' | 'info' = 'info') => {
    setStatusMessage(msg)
    if (tone !== 'info') notify(msg, { tone })
  }, [notify])

  // AN EXPORT IS A JOB OF THE APP, NOT OF ITS WINDOW (USER 2026-11-19: "cerre la ventana de exportacion y no figura
  // en jobs la tarea de exportar, que paso?, se corto? … deberia figurar en jobs, y poder cancelarse o dejarla
  // continuar"): the exports this page launched are followed HERE — their window may be closed — and when one ends
  // its ZIP is downloaded, or its failure said. Kept across a page reload, as the running pipeline is.
  const exportWatch = useRef<Set<string>>(new Set())
  const [exportsWatched, setExportsWatched] = useState(0)                   // how many: it starts and stops the poll
  const keepExportWatch = useCallback(() => {
    try { sessionStorage.setItem('exportsWatched', JSON.stringify([...exportWatch.current])) } catch { /* no storage: this page only */ }
    setExportsWatched(exportWatch.current.size)
  }, [])
  const watchExport = useCallback((sid: string) => { exportWatch.current.add(sid); keepExportWatch() }, [keepExportWatch])
  useEffect(() => {
    try {
      for (const sid of JSON.parse(sessionStorage.getItem('exportsWatched') || '[]')) if (typeof sid === 'string') exportWatch.current.add(sid)
    } catch { /* nothing kept */ }
    setExportsWatched(exportWatch.current.size)
  }, [])
  useEffect(() => {
    if (!exportsWatched || !connected) return
    const iv = setInterval(async () => {
      for (const sid of [...exportWatch.current]) {
        try {
          const d = await (await fetch(`/api/export/${encodeURIComponent(sid)}/session_status`)).json()
          if (d.status === 'running' || !exportWatch.current.delete(sid)) continue    // (the delete: ONE tick hands it over)
          keepExportWatch()
          if (d.status === 'done' && d.report?.file) {
            const a = document.createElement('a')
            a.href = `/api/export/${encodeURIComponent(sid)}/session_download`
            a.download = d.report.file
            document.body.appendChild(a); a.click(); a.remove()
            report(t('jobs.exportReady', { session: sid, file: d.report.file }), 'ok')
          } else if (d.status === 'failed') report(t('jobs.exportFailed', { session: sid, detail: d.error ?? '' }), 'err')
          else if (d.status === 'cancelled') report(t('jobs.exportCancelled', { session: sid }), 'warn')
          else report(t('jobs.exportLost', { session: sid }), 'err')                 // (the server was restarted under it)
        } catch { /* the next tick tells */ }
      }
    }, 2000)
    return () => clearInterval(iv)
  }, [exportsWatched, connected, keepExportWatch, report, t])
  const cancelExport = useCallback(async (sid: string) => {
    try {
      const r = await fetch(`/api/export/${encodeURIComponent(sid)}/session_cancel`, { method: 'POST' })
      const d = await r.json().catch(() => ({}))
      if (!r.ok) { report(t('jobs.exportCancelFailed', { session: sid, detail: String(d?.detail?.error ?? `HTTP ${r.status}`) }), 'err'); return }
      // (an export this page launched is reported by its watch above; another page's, here)
      if (!exportWatch.current.has(sid)) report(t('jobs.exportCancelled', { session: sid }), 'warn')
    } catch (err: any) { report(t('jobs.exportCancelFailed', { session: sid, detail: String(err?.message ?? err) }), 'err') }
  }, [report, t])

  const disconnect = useCallback((andLogout = false) => {
    viewportRef.current?.sendCommand({ type: 'cleared' })
    viewportRef.current?.clearScene()
    setConnected(false)
    setActivePanel('sessions')
    setSessions([])
    setActiveSession(null)
    setSelectedSession(null)
    setSessionLoading(null)
    setSegments([])
    setBimModels([]); setBimAvailable([]); setBimHidden([])
    setPointCount(0)
    setCloudEverShown(false)
    setActiveTool('navigate')
    setStatusMessage('')
    if (andLogout) logout()
  }, [logout])  

  const openObjectLibrary = useCallback(async () => {
    setShowObjectLibrary(true)
    try {
      const r = await fetch('/api/objects/library')
      if (r.ok) setObjectLibrary((await r.json()).items || [])
    } catch { /* silent */ }
  }, [])

  const undoBrush = useCallback(async () => {
    if (!activeSession) return
    try {
      const r = await fetch('/api/segmentation/erase/undo', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: activeSession }) })
      const d = await r.json()
      report(d.ok ? t('brush.undone', { n: fmt.integer(d.restored || 0) }) : (d.detail || t('brush.nothingToUndo')), d.ok ? 'ok' : 'warn')
      if (d.ok) await reloadSegments(activeSession)
    } catch { report(t('brush.undoFailed'), 'err') }
  }, [activeSession, report, t, fmt, reloadSegments])

  const toggleFullscreen = useCallback(() => {
    if (document.fullscreenElement) document.exitFullscreen()
    else document.documentElement.requestFullscreen()
  }, [])

  const renameSession = useCallback(async (id: string, name: string) => {
    try {
      const headers: HeadersInit = { 'Content-Type': 'application/json' }
      if (token) headers['Authorization'] = `Bearer ${token}`
      const res = await fetch(`/sessions/${id}`, { method: 'PATCH', headers, body: JSON.stringify({ name }) })
      if (!res.ok) { const err = await res.json().catch(() => ({})); report(err.detail || t('sessions.renameFailed'), 'err'); return String(err.detail || t('sessions.renameFailed')) }
      report(t('sessions.renamed', { name }), 'ok'); connectToServer(); return true
    } catch { report(t('sessions.renameFailed'), 'err'); return t('sessions.renameFailed') }
  }, [token, connectToServer, report, t])

  const deleteSession = useCallback(async (id: string, confirmed?: boolean): Promise<boolean> => {
    // (`confirmed` === true: STAC's spoken confirmation was given — no dialog)
    const ok = confirmed === true || await confirmDanger(t('sessions.deleteMessage', { id }), t('sessions.deleteTitle', { id }))
    if (!ok) return false
    try {
      const headers: HeadersInit = {}
      if (token) headers['Authorization'] = `Bearer ${token}`
      const res = await fetch(`/sessions/${id}`, { method: 'DELETE', headers })
      if (!res.ok) { const err = await res.json().catch(() => ({ detail: `HTTP ${res.status}` })); report(err.detail || t('sessions.deleteFailed'), 'err') }
      else { if (activeSession === id) handleUnload(); report(t('sessions.deleted', { id }), 'ok'); connectToServer(); return true }
    } catch (err: any) { report(t('sessions.deleteFailedDetail', { detail: err?.message || err }), 'err') }
    return false
  }, [token, activeSession, handleUnload, connectToServer, confirmDanger, report, t])

  const createSession = useCallback(async (name: string) => {
    try {
      const headers: HeadersInit = { 'Content-Type': 'application/json' }
      if (token) headers['Authorization'] = `Bearer ${token}`
      const res = await fetch('/sessions', { method: 'POST', headers, body: JSON.stringify({ name }) })
      if (!res.ok) { const err = await res.json().catch(() => ({})); report(err.detail || t('sessions.createFailed'), 'err'); return String(err.detail || t('sessions.createFailed')) }
      report(t('sessions.created', { name }), 'ok'); connectToServer(); return true
    } catch { report(t('sessions.createFailed'), 'err'); return t('sessions.createFailed') }
  }, [token, connectToServer, report, t])

  // ── TICKETS (USER 2026-11-09: "una herramienta simple para marcar tickets en cualquier parte del proyecto,
  // como un punto de revisión o una no conformidad: es para mostrar el concepto nomás") ──
  // The project's tickets, the one being marked (its kind and title are stated in the window, its POINT
  // is the next click on the model — never guessed) and the one selected.
  // the tickets whose pin is not drawn ("deben poder mostrarse todos o cada uno")
  const [hiddenTickets, setHiddenTickets] = useState<Set<string>>(new Set())
  // THE SELECTED OBJECT'S MENU (a right click on one of its points) and the ticket being written from it
  const [objectMenu, setObjectMenu] = useState<{ x: number; y: number; point: [number, number, number]; segmentId: number } | null>(null)
  const [ticketForm, setTicketForm] = useState<{ point: [number, number, number]; segmentId: number } | null>(null)
  const [ticketSaving, setTicketSaving] = useState(false)
  const [ticketFormError, setTicketFormError] = useState<string | null>(null)
  const [tickets, setTickets] = useState<Ticket[]>([])
  const [ticketCounts, setTicketCounts] = useState<TicketCounts | null>(null)
  const [ticketDraft, setTicketDraft] = useState<TicketDraft | null>(null)
  const ticketDraftRef = useRef<TicketDraft | null>(null)
  useEffect(() => { ticketDraftRef.current = ticketDraft }, [ticketDraft])
  const [selectedTicket, setSelectedTicket] = useState<string | null>(null)
  const [ticketsError, setTicketsError] = useState<string | null>(null)

  const loadTickets = useCallback(async (sid: string | null) => {
    if (!sid) { setTickets([]); setTicketCounts(null); setTicketsError(null); return }
    try {
      const r = await fetch(`/api/tickets/${encodeURIComponent(sid)}`)
      const d = await r.json().catch(() => ({}))
      if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : `HTTP ${r.status}`)
      setTickets(d.tickets); setTicketCounts(d.counts); setTicketsError(null)
    } catch (e: any) { setTicketsError(String(e?.message ?? e)) }
  }, [])
  useEffect(() => { setTicketDraft(null); setSelectedTicket(null); void loadTickets(activeSession) }, [activeSession, loadTickets])
  // (read again at each opening: another user of the session may have marked or resolved one)
  useEffect(() => { if (layout.state.leftTab === 'tickets') void loadTickets(activeSession) }, [layout.state.leftTab])  // eslint-disable-line react-hooks/exhaustive-deps

  const ticketRequest = useCallback(async (method: 'POST' | 'PATCH' | 'DELETE', path: string, body?: unknown) => {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' }
    if (token) headers['Authorization'] = `Bearer ${token}`
    const r = await fetch(`/api/tickets/${encodeURIComponent(activeSession ?? '')}${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) })
    const d = await r.json().catch(() => ({}))
    if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : `HTTP ${r.status}`)
    return d
  }, [token, activeSession])

  const startTicket = useCallback((draft: TicketDraft) => {
    setTicketDraft(draft); layout.setLeftTab('tickets'); setActiveTool('navigate')
    setStatusMessage(t('tickets.placing', { title: draft.title }))
  }, [t])

  // the click on the model that a ticket being marked was waiting for
  const placeTicket = useCallback(async (p: { x: number; y: number; z: number }, classId: number | null) => {
    const draft = ticketDraftRef.current
    if (!draft || !activeSession) return
    setTicketDraft(null)
    const seg = classId != null ? segments.find(sg => sg.classId === classId) : undefined
    try {
      const d = await ticketRequest('POST', '', { ...draft, position: [p.x, p.y, p.z], scan: activeScanTab ?? null,
                                                 instance_id: seg ? seg.id : null, label: seg ? seg.label : null })
      setTickets(prev => [...prev, d.ticket]); setTicketCounts(d.counts); setSelectedTicket(d.ticket.id)
      report(t('tickets.created', { n: d.ticket.number }), 'ok')
    } catch (e: any) { report(t('tickets.failed', { detail: e?.message ?? e }), 'err') }
  }, [activeSession, activeScanTab, segments, ticketRequest, report, t])

  const setTicketStatus = useCallback(async (tk: Ticket, status: 'open' | 'resolved') => {
    try {
      const d = await ticketRequest('PATCH', `/${tk.id}`, { status })
      setTickets(prev => prev.map(x => (x.id === tk.id ? d.ticket : x))); setTicketCounts(d.counts)
      return true as const
    } catch (e: any) { report(t('tickets.failed', { detail: e?.message ?? e }), 'err'); return String(e?.message ?? e) }
  }, [ticketRequest, report, t])

  const deleteTicket = useCallback(async (tk: Ticket, confirmed?: boolean) => {
    const ok = confirmed === true || await confirmDanger(t('tickets.deleteMessage', { n: tk.number, title: tk.title }), t('tickets.deleteTitle'))
    if (!ok) return 'cancelled'
    try {
      const d = await ticketRequest('DELETE', `/${tk.id}`)
      // (a deleted ticket STAYS in the list, as history: marked deleted, with no pin)
      setTickets(prev => prev.map(x => (x.id === tk.id ? (d.ticket ?? { ...x, status: 'deleted' as const }) : x))); setTicketCounts(d.counts)
      setSelectedTicket(prev => (prev === tk.id ? null : prev))
      return true as const
    } catch (e: any) { report(t('tickets.failed', { detail: e?.message ?? e }), 'err'); return String(e?.message ?? e) }
  }, [ticketRequest, confirmDanger, report, t])

  const focusTicket = useCallback((tk: Ticket) => {
    setSelectedTicket(tk.id)
    viewportRef.current?.flyToPoint(tk.position, 1.5)
  }, [])

  // a ticket written in the modal the selected object's menu opened: its point is the right click's
  const createTicketAt = useCallback(async (draft: TicketDraft) => {
    if (!ticketForm || !activeSession) return
    const seg = segments.find(sg => sg.id === ticketForm.segmentId)
    setTicketSaving(true); setTicketFormError(null)
    try {
      const d = await ticketRequest('POST', '', { ...draft, position: ticketForm.point, scan: activeScanTab ?? null,
                                                 instance_id: seg ? seg.id : null, label: seg ? seg.label : null })
      setTickets(prev => [...prev, d.ticket]); setTicketCounts(d.counts); setSelectedTicket(d.ticket.id)
      setTicketForm(null)
      report(t('tickets.created', { n: d.ticket.number }), 'ok')
    } catch (e: any) { setTicketFormError(String(e?.message ?? e)) }
    finally { setTicketSaving(false) }
  }, [ticketForm, activeSession, activeScanTab, segments, ticketRequest, report, t])

  // the pins on the model: the tickets of the scan on screen that are not hidden; a pin says the rest when the
  // cursor rests on it ("si me poso sobre el numero de tiket me muestra en un tooltip la observacion, el estado etc")
  const ticketPins = useMemo(() => tickets
    .filter(x => x.status !== 'deleted' && (!x.scan || !activeScanTab || x.scan === activeScanTab) && !hiddenTickets.has(x.id))
    .map(x => ({ id: x.id, position: x.position, number: x.number, tone: ticketTone(x), title: x.title, selected: x.id === selectedTicket,
      tooltip: [`#${x.number} · ${t(`tickets.kind_${x.kind}`)} · ${t(`tickets.status_${x.status}`)}`, x.title, x.description,
                x.object ? objectName(x.object) : '',
                ...ticketHistory(x).map(h => t(`tickets.history_${h.action}`, { name: h.by, date: fmt.date(h.at) }))].filter(Boolean).join('\n') })),
  [tickets, activeScanTab, selectedTicket, hiddenTickets, t, fmt])

  // ── COMMON POINTS (USER 2026-11-17: "deberían marcarse dos puntos y decir estos son los mismos en ambas …
  // para que se puedan posar uno sobre otro y comparar") ──
  // The same physical point marked on two scans of the project (a click on each), and the factor, turn
  // and shift the points marked on both give — REPORTED by the server, nothing applied.
  const [commonOpen, setCommonOpen] = useState(false)
  const [commonPoints, setCommonPoints] = useState<CommonPoint[]>([])
  const [commonPlacing, setCommonPlacing] = useState<string | null>(null)
  const commonPlacingRef = useRef<string | null>(null)
  useEffect(() => { commonPlacingRef.current = commonPlacing }, [commonPlacing])
  const [commonOther, setCommonOther] = useState<string | null>(null)
  const [commonScale, setCommonScale] = useState<number | ''>('')
  const [commonFit, setCommonFit] = useState<CommonFit | null>(null)
  const [commonNote, setCommonNote] = useState<string | null>(null)
  const [commonError, setCommonError] = useState<string | null>(null)
  const commonBase = activeSession ? `/api/project/${encodeURIComponent(activeSession)}/common_points` : null
  const otherScans = useMemo(() => projectScans.filter((sc: any) => sc.key !== activeScanTab && sc.kind !== 'fused')
    .map((sc: any) => ({ key: sc.key as string, label: `${sc.date} ${sc.label ?? ''}`.trim() })), [projectScans, activeScanTab])

  const commonRequest = useCallback(async (method: 'GET' | 'POST' | 'PUT' | 'DELETE', path: string, body?: unknown) => {
    if (!commonBase) throw new Error('no session')
    const headers: Record<string, string> = { 'Content-Type': 'application/json' }
    if (token) headers['Authorization'] = `Bearer ${token}`
    const r = await fetch(`${commonBase}${path}`, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) })
    const d = await r.json().catch(() => ({}))
    if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : `HTTP ${r.status}`)
    return d
  }, [commonBase, token])

  // (read when the window opens and when the session changes: the points are the project's)
  useEffect(() => {
    setCommonPlacing(null); setCommonFit(null); setCommonNote(null)
    if (!commonOpen || !commonBase) { if (!commonBase) setCommonPoints([]); return }
    commonRequest('GET', '').then(d => { setCommonPoints(d.points); setCommonError(null) })
      .catch((e: any) => setCommonError(String(e?.message ?? e)))
  }, [commonOpen, commonBase])  // eslint-disable-line react-hooks/exhaustive-deps
  // the other scan: the first of the project that is not the one on screen, until the user picks one
  useEffect(() => {
    if (!otherScans.some(o => o.key === commonOther)) setCommonOther(otherScans[0]?.key ?? null)
  }, [otherScans, commonOther])
  // what the points give between the scan on screen and the other one, asked again whenever they change
  useEffect(() => {
    if (!commonOpen || !commonBase || !activeScanTab || !commonOther) { setCommonFit(null); return }
    let stale = false
    const q = new URLSearchParams({ scan: activeScanTab, reference: commonOther })
    if (commonScale !== '' && commonScale > 0) q.set('scale', String(commonScale))
    commonRequest('GET', `/solve?${q}`).then(d => { if (!stale) { setCommonFit(d); setCommonNote(null) } })
      .catch((e: any) => { if (!stale) { setCommonFit(null); setCommonNote(String(e?.message ?? e)) } })
    return () => { stale = true }
  }, [commonOpen, commonBase, activeScanTab, commonOther, commonScale, commonPoints])  // eslint-disable-line react-hooks/exhaustive-deps

  const startCommonMark = useCallback(async (pointId: string | null) => {
    if (!activeScanTab) return String(t('commonPoints.needsTwoScans'))
    try {
      let id = pointId
      if (!id) { const d = await commonRequest('POST', '', {}); setCommonPoints(d.points); id = d.point as string }
      setCommonOpen(true); setCommonPlacing(id); setActiveTool('navigate')
      return true as const
    } catch (e: any) { report(t('commonPoints.failed', { detail: e?.message ?? e }), 'err'); return String(e?.message ?? e) }
  }, [activeScanTab, commonRequest, report, t])

  // the click on the model that a common point being marked was waiting for
  const placeCommonPoint = useCallback(async (p: { x: number; y: number; z: number }) => {
    const id = commonPlacingRef.current
    if (!id || !activeScanTab) return
    setCommonPlacing(null)
    try {
      const d = await commonRequest('PUT', `/${id}/marks`, { scan: activeScanTab, position: [p.x, p.y, p.z] })
      setCommonPoints(d.points)
      report(t('commonPoints.marked_done', { name: (d.points as CommonPoint[]).find(x => x.id === id)?.name ?? '' }), 'ok')
    } catch (e: any) { report(t('commonPoints.failed', { detail: e?.message ?? e }), 'err') }
  }, [activeScanTab, commonRequest, report, t])

  const commonChange = useCallback(async (method: 'DELETE', path: string) => {
    try { const d = await commonRequest(method, path); setCommonPoints(d.points) }
    catch (e: any) { report(t('commonPoints.failed', { detail: e?.message ?? e }), 'err') }
  }, [commonRequest, report, t])

  // their pins: the points marked on the scan on screen (shown while their window is open)
  const commonPins = useMemo(() => (!commonOpen || !activeScanTab ? [] : commonPoints
    .filter(x => x.marks[activeScanTab])
    .map(x => ({ id: `cp:${x.id}`, position: x.marks[activeScanTab].position, number: 0, label: x.name,
                 tone: (x.marks[activeScanTab].stale ? 'stale' : 'common') as 'stale' | 'common', title: x.name, selected: x.id === commonPlacing }))),
  [commonOpen, commonPoints, activeScanTab, commonPlacing])

  // THE SESSION AS ONE ZIP (USER 2026-11-18: "una función en cada sesión para descargarla como zip").
  // A browser download: the browser writes the ZIP to the disk as it arrives — a 100 GB session never
  // sits in the page's memory. A link cannot carry the login, so the server gives a link for it; the
  // ZIP's size is known from the start and the browser can RESUME it on that link if it is cut.
  // `scans`: only these scans of it (USER 2026-11-19: "seleccionar cual de los escaneos quiere agregar o excluir");
  // none given = the whole session.
  const downloadSessionZip = useCallback(async (id: string, scans?: string[]) => {
    try {
      const headers: Record<string, string> = {}
      if (token) headers['Authorization'] = `Bearer ${token}`
      if (scans) headers['Content-Type'] = 'application/json'
      report(t('sessions.zipPreparing', { name: id }))            // (the server lists the session first: seconds on a large one)
      const res = await fetch(`/api/session_archive/${encodeURIComponent(id)}/ticket`,
                              { method: 'POST', headers, body: scans ? JSON.stringify({ scans }) : undefined })
      const d = await res.json().catch(() => ({}))
      if (!res.ok) {
        const why = typeof d.detail === 'string' ? d.detail : t('sessions.zipFailed')
        report(t('sessions.zipFailedDetail', { name: id, detail: why }), 'err')
        return String(why)
      }
      const a = document.createElement('a')
      a.href = d.url
      a.download = d.filename
      document.body.appendChild(a)
      a.click()
      a.remove()
      const size = d.zip_bytes ?? d.bytes
      report(t('sessions.zipStarted', { name: id, files: d.files, gb: (size / 1e9).toFixed(size >= 1e10 ? 0 : 1) }), 'ok')
      return true
    } catch (err: any) {
      report(t('sessions.zipFailedDetail', { name: id, detail: err?.message ?? err }), 'err')
      return String(err?.message ?? err)
    }
  }, [token, report, t])

  const pickSessionZip = useCallback((name?: string) => {
    sessionZipName.current = name
    if (zipInputRef.current) {
      zipInputRef.current.value = ''
      zipInputRef.current.click()
    }
  }, [])

  const cancelSessionImport = useCallback(() => {
    const cur = sessionImportJob.current
    if (!cur) return
    cur.cancelled = true
    if (cur.job) void fetch(`/api/session_import/${cur.job}`, { method: 'DELETE', headers: token ? { 'Authorization': `Bearer ${token}` } : {} }).catch(() => {})
  }, [token])

  // The ZIP goes up in parts (a proxy's body limit or a cut connection costs one part, not the file),
  // then the server checks it against a session's structure, extracts it and removes it.
  const handleSessionZipSelected = useCallback(async (file: File) => {
    if (sessionImportJob.current) return
    const auth: Record<string, string> = token ? { 'Authorization': `Bearer ${token}` } : {}
    const state = { job: null as string | null, cancelled: false }
    sessionImportJob.current = state
    const fail = (detail: string) => { setSessionImport(null); sessionImportJob.current = null; report(t('sessions.importFailed', { name: file.name, detail }), 'err') }
    const detailOf = (d: any, fallback: string) => typeof d?.detail === 'string' ? d.detail : fallback
    try {
      setSessionImport({ phase: 'uploading', pct: 0, name: file.name })
      const opened = await fetch('/api/session_import', { method: 'POST', headers: { ...auth, 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, size: file.size, name: sessionZipName.current ?? null }) })
      const o = await opened.json().catch(() => ({}))
      if (!opened.ok) return fail(detailOf(o, `HTTP ${opened.status}`))
      state.job = o.job
      const part: number = o.part_bytes
      let offset = 0, retries = 0
      while (offset < file.size) {
        if (state.cancelled) { setSessionImport(null); sessionImportJob.current = null; report(t('sessions.importCancelled', { name: file.name }), 'warn'); return }
        let res: Response
        try {
          res = await fetch(`/api/session_import/${o.job}/part?offset=${offset}`, { method: 'PUT', headers: auth, body: file.slice(offset, offset + part) })
        } catch (err: any) {
          if (++retries > 5) return fail(String(err?.message ?? err))
          await new Promise(r => setTimeout(r, 1500 * retries))
          continue
        }
        const d = await res.json().catch(() => ({}))
        if (res.status === 409 && typeof d?.detail?.received === 'number') { offset = d.detail.received; continue }   // the server says where it is
        if (!res.ok) {
          if (res.status >= 500 && res.status !== 507 && ++retries <= 5) { await new Promise(r => setTimeout(r, 1500 * retries)); continue }
          return fail(detailOf(d, `HTTP ${res.status}`))
        }
        retries = 0
        offset = d.received
        setSessionImport({ phase: 'uploading', pct: 100 * offset / file.size, name: d.session_id || file.name })
      }
      const fin = await fetch(`/api/session_import/${o.job}/finish`, { method: 'POST', headers: auth })
      if (!fin.ok) return fail(detailOf(await fin.json().catch(() => ({})), `HTTP ${fin.status}`))
      for (;;) {
        await new Promise(r => setTimeout(r, 1000))
        const st = await (await fetch(`/api/session_import/${o.job}`, { headers: auth })).json()
        if (st.phase === 'failed') return fail(st.error || '')
        if (st.phase === 'done') {
          setSessionImport(null); sessionImportJob.current = null
          report(t('sessions.importDone', { name: st.session_id }), 'ok')
          connectToServer()
          return
        }
        setSessionImport({ phase: st.phase === 'extracting' ? 'extracting' : 'validating', pct: st.pct ?? 0, name: st.session_id || file.name })
      }
    } catch (err: any) { fail(String(err?.message ?? err)) }
  }, [token, report, t, connectToServer])

  const setReference = useCallback(async (sid: string, sc: any) => {
    if (sc.is_reference || sc.kind === 'fused') return false
    try {
      await fetch(`/api/project/${sid}/composition/reference`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ scan_key: sc.key }) })
      report(t('scans.referenceSet', { label: sc.label }), 'ok')
      loadProjectScans(sid)
      return true
    } catch { report(t('scans.referenceFailed'), 'err'); return false }
  }, [loadProjectScans, report, t])

  const renameSegment = useCallback(async (seg: SegmentInstance, newLabel: string): Promise<boolean> => {
    if (!activeSession) return false
    try {
      const r = await fetch('/api/segmentation/rename', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: activeSession, instance_id: seg.id, label: newLabel }),
      })
      if (!r.ok) {
        const d = await r.json().catch(() => ({}))
        report(t('instances.renameFailed', { detail: d.detail || r.status }), 'err')
        return false
      }
    } catch (e) { report(t('instances.renameFailed', { detail: String(e) }), 'err'); return false }
    setSegments(prev => prev.map(s => (s.key === seg.key ? { ...s, label: newLabel } : s)))
    viewportRef.current?.refreshSegmentOBBs(activeSession)
    return true
  }, [activeSession, report, t])

  const deleteSegment = useCallback(async (seg: SegmentInstance, confirmed?: boolean): Promise<boolean> => {
    const ok = confirmed === true || await confirmDanger(t('instances.deleteMessage', { label: seg.label }), t('instances.deleteTitle'))
    if (!ok || !activeSession) return false
    const res = await fetch('/api/segmentation/delete', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      // label pins the EXACT row: instance_id alone collides across writers (strip the ' #N' suffix)
      body: JSON.stringify({ session_id: activeSession, instance_id: seg.id, label: seg.label.replace(/ #\d+$/, '') }),
    })
    if (res.ok) {
      setSegments(prev => prev.filter(s => s.key !== seg.key))
      viewportRef.current?.setSegmentVisibility(seg.classId, false)
      viewportRef.current?.refreshSegmentOBBs(activeSession)
      report(t('instances.deleted', { label: seg.label }), 'ok')
      return true
    }
    report(t('instances.deleteFailed', { status: res.status }), 'err')
    return false
  }, [activeSession, confirmDanger, report, t])

  // a generated (ShapeR) object: rename = its label; delete = its WHOLE folder, after a confirmation
  // like a segment's (USER 2026-10-01)

  const deleteTsdfMesh = useCallback(async (m: MeshListItem, confirmed?: boolean): Promise<boolean> => {
    if (!activeSession) return false
    const ok = confirmed === true || await confirmDanger(t('instances.deleteMeshMessage', { label: m.label, folder: m.folder }), t('instances.deleteMeshTitle'))
    if (!ok) return false
    try {
      const r = await fetch('/api/segmentation/tsdf/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: activeSession, folder: m.folder }) })
      const d = await r.json()
      if (d.ok) {
        report(t('instances.meshDeleted', { label: m.label }), 'ok')
        viewportRef.current?.clearTsdf()
        await refreshTsdfMeshList(activeSession)
        viewportRef.current?.reloadTsdf(activeSession)
        return true
      }
      report(t('instances.meshDeleteFailed', { detail: d.detail || '' }), 'err')
    } catch { report(t('instances.meshDeleteFailed', { detail: '' }), 'err') }
    return false
  }, [activeSession, confirmDanger, refreshTsdfMeshList, report, t])

  const resumeRun = useCallback(async () => {
    if (!resumeDialog) return
    const sid = resumeDialog.session
    setResumeBusy(true)
    setResumeProgress(null)
    setStatusMessage(t('resume.statusResuming'))
    try {
      const r = await fetch('/api/segmentation/resume/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: sid }) })
      const d = await r.json().catch(() => ({}))
      report(r.ok ? t('resume.done') : t('resume.failed', { detail: d.detail || '' }), r.ok ? 'ok' : 'err')
    } catch {
      // the browser may drop a very long POST while the backend keeps working — wait for the task itself
      setStatusMessage(t('resume.waitingBackend'))
      for (let i = 0; i < 2400; i++) {
        await new Promise(r => setTimeout(r, 3000))
        const d = await fetch(`/api/tasks/${sid}`).then(r => r.json()).catch(() => null)
        if (d && !(d.tasks || []).some((x: any) => x.task_type === 'resume')) break
      }
      report(t('resume.finished'), 'ok')
    }
    setResumeBusy(false)
    setResumeDialog(null)
  }, [resumeDialog, report, t])

  const resumeCancel = useCallback(async () => {
    if (!resumeDialog) return
    const sid = resumeDialog.session
    setResumeBusy(true)
    setStatusMessage(t('resume.deleting'))
    try {
      const r = await fetch('/api/segmentation/resume/cancel', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: sid }) })
      const d = await r.json().catch(() => ({}))
      report(r.ok ? t('resume.deletedIncomplete', { n: d.deleted || 0 }) : t('resume.cancelFailed'), r.ok ? 'ok' : 'err')
    } catch { report(t('resume.cancelFailed'), 'err') }
    setResumeBusy(false)
    setResumeDialog(null)
  }, [resumeDialog, report, t])

  const closeSegmentationManager = useCallback(async (dirty: boolean) => {
    const sid = interactiveSessionId
    setInteractiveSessionId(null)
    if (!sid) return
    if (!dirty) {
      setStatusMessage(t('segmentation.closedNoChanges'))
      try {
        await reloadSegments(sid)
        viewportRef.current?.refreshSegmentOBBs(sid)
        viewportRef.current?.sendCommandPreserveCamera({ type: 'load_session', session_id: sid })
      } catch { /* silent */ }
      return
    }
    setSessionLoading(t('segmentation.refreshing'))
    setStatusMessage(t('segmentation.refreshingDbscan'))
    try {
      const res = await fetch('/api/segmentation/refresh', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: sid }) })
      if (res.ok) {
        const data = await res.json()
        if (data.queued) {
          // the re-projection (+ certification) is a JOB of the pipeline manager now
          // (docs/plan_determinismo.md point 160): the segments, the octree and the floor
          // arrive through the job's completion broadcast, like any other run; the floor is
          // re-levelled by the certification itself, never from here
          report('Re-projection queued — the segments and the octree arrive when the job ends', 'ok')
          setSessionLoading(null)
          return
        }
        report(t('segmentation.refreshed', { n: data.instances?.length || 0 }), 'ok')
        if (Array.isArray(data.instances)) {
          setSegments(data.instances.map((inst: any) => ({
            key: inst.global_id || `${inst.label}_${inst.instance_id || inst.id}`,
            id: inst.instance_id || inst.id,
            classId: (inst.class_byte ?? (inst.instance_id || inst.id)) as number,
            label: `${inst.label}`,
            color: inst.color || tokenColor('--measure'),
            totalPoints: inst.total_points || 0,
            visible: true,
            excluded: inst.excluded || false,
          })))
        }
        viewportRef.current?.refreshSegmentOBBs(sid)
        refreshUnsegmentedCount(sid)
        refreshFloorLevel(sid)
        viewportRef.current?.sendCommandPreserveCamera({ type: 'load_session', session_id: sid })
      }
    } catch { /* silent */ }
    finally { setSessionLoading(null) }
  }, [interactiveSessionId, reloadSegments, refreshUnsegmentedCount, refreshFloorLevel, report, t])

  // THE PROJECT'S IFC MODELS COME WITH THE SESSION, UNTICKED (USER 2026-11-25: "si lo debe mandar al ui, solo que debe
  // estar destildado, porque cuando lo tildo recien ahi lo trae, no no, ya lo debe enviar solo que destildado para que
  // no se cargue en el visor"), BY PARTS, WITHOUT STALLING THE PAGE (USER 2026-11-25: "no hay manera de ue el IFC se
  // cargue de a partes mientras se muestra la nube?" → "te dije si a esto del IFC"): once the cloud is on screen (USER
  // 2026-11-24: "para que no demore la carga, solo se carga la nube al abrir la sesion") every listed model is read in
  // a worker at a low priority, one after another; its group enters the scene at once — HIDDEN unless ticked — and
  // fills in as its parts are built; its tick only shows it. A model that fails is said once and loaded again only by
  // its tick; opening another session stops what is on its way.
  const bimHiddenRef = useRef<string[]>([])
  useEffect(() => { bimHiddenRef.current = bimHidden }, [bimHidden])
  const bimInFlight = useRef<Set<string>>(new Set())
  const bimFailed = useRef<Set<string>>(new Set())
  const bimPending = useRef<Map<string, { visible: boolean }>>(new Map())     // groups in the scene, still filling in
  const bimAbort = useRef<AbortController>(new AbortController())
  useEffect(() => {
    bimFailed.current.clear()
    bimAbort.current.abort()                                                 // another session: its models stop
    bimAbort.current = new AbortController()
  }, [activeSession])
  const onBimAvailable = useCallback((models: { name: string; url: string }[]) => {
    bimHiddenRef.current = models.map(m => m.name)                       // every model arrives unticked
    setBimHidden(bimHiddenRef.current)
    setBimAvailable(models)
  }, [])
  /** one listed model AS ITS TILES (USER 2026-11-28: "se pone densa la pagina al mostrar el ifc y ademas aun luego de
   *  apagar el ifc queda lento" / "tipo los tiles del glb?" / "si, mejora todo"): its elements and tree read now (the
   *  server tiles it first if it has to), its tiles streamed only while its tick is on and freed when it is off — the
   *  page no longer builds every triangle of every IFC at the session's open; null when it is already on its way, or
   *  when another session was opened meanwhile */
  const loadBimModel = useCallback(async (item: { name: string; url: string }) => {
    const signal = bimAbort.current.signal                               // this session's
    if (signal.aborted || bimInFlight.current.has(item.name)) return null
    bimInFlight.current.add(item.name)
    setBimLoading(l => [...l.filter(n => n !== item.name), item.name])
    try {
      const { fetchIfcTiles } = await import('./components/ifcTiles')
      const info = await fetchIfcTiles(item.url, { signal, onBuilding: () => setStatusMessage(tt('bim.tilesBuilding', { name: item.name })) })
      const vp = viewportRef.current
      if (signal.aborted || !vp) return null
      const group = vp.openIfcTiles(item.name, info.tilesetUrl, info.parts)
      vp.addBIMGroup(group)
      ;(group.userData.show as (on: boolean) => void)(!bimHiddenRef.current.includes(item.name))
      const result: IFCLoadResult = { group, hierarchy: info.hierarchy, filename: item.name }
      setBimModels(prev => [...prev.filter(m => m.filename !== item.name), result])
      return result
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return null      // another session opened
      viewportRef.current?.removeBIMGroup(item.name)                                   // what it had built goes
      throw err
    } finally {
      bimPending.current.delete(item.name)
      bimInFlight.current.delete(item.name)
      setBimLoading(l => l.filter(n => n !== item.name))
    }
  }, [])
  const cloudOnScreen = pointCount > 0 || cloudEverShown
  const [bimNext, setBimNext] = useState(0)
  useEffect(() => {
    if (!cloudOnScreen || bimInFlight.current.size > 0) return
    const next = bimAvailable.find(m => !bimModels.some(x => x.filename === m.name) && !bimFailed.current.has(m.name))
    if (!next) return
    void loadBimModel(next)
      .catch(err => {
        bimFailed.current.add(next.name)
        report(t('bim.uploadFailed', { detail: err instanceof Error ? err.message : String(err) }), 'err')
      })
      .finally(() => setBimNext(n => n + 1))
  }, [cloudOnScreen, bimAvailable, bimModels, bimNext, loadBimModel, report, t])
  /** a tick in the BIM panel shows or hides its model — read in the background, hidden; one still filling in is shown
   *  or hidden at once while its parts keep arriving; one that is not loaded (it failed) is loaded now */
  const toggleBimModel = useCallback(async (name: string, on: boolean) => {
    bimHiddenRef.current = on ? bimHiddenRef.current.filter(n => n !== name) : [...bimHiddenRef.current.filter(n => n !== name), name]
    setBimHidden(bimHiddenRef.current)
    const loaded = bimModels.find(m => m.filename === name)
    if (loaded) {
      const show = loaded.group.userData.show as ((v: boolean) => void) | undefined
      if (show) show(on); else loaded.group.visible = on
      return
    }
    const pending = bimPending.current.get(name)
    if (pending) { pending.visible = on; return }
    const item = bimAvailable.find(m => m.name === name)
    if (!on || !item || bimInFlight.current.has(name)) return
    setStatusMessage(t('bim.uploadedLoading', { name }))
    bimFailed.current.delete(name)
    try {
      const result = await loadBimModel(item)
      if (result) report(t('bim.loaded', { name, n: result.group.userData.parts ?? result.group.children.length }), 'ok')
    } catch (err) {
      bimFailed.current.add(name)
      report(t('bim.uploadFailed', { detail: err instanceof Error ? err.message : String(err) }), 'err')
    } finally {
      setBimNext(n => n + 1)
    }
  }, [bimModels, bimAvailable, loadBimModel, report, t])
  /** delete one BIM model from the server; `confirmed`: already confirmed (STAC's spoken confirmation) */
  // AN IFC GOES UP IN PARTS (bim_upload_api.py): what the server holds is asked first, so the same file sent again —
  // a retry, a reload, a second window — goes on from there; its state is drawn in the BIM panel and in Jobs.
  const startIfcUpload = useCallback((file: File, sessionId: string | null = activeSessionRef.current) => {
    if (!sessionId || !token) return
    const id = uploadId('ifc', sessionId, file.name)
    if (uploadHandles.current.has(id)) { report(t('uploads.already', { name: file.name }), 'warn'); return }
    uploadFiles.current.set(id, file)
    const base = `/api/sessions/${encodeURIComponent(sessionId)}/bim_upload`
    const handle = uploadInParts('ifc', sessionId, file, { open: `${base}/open`, part: `${base}/part`, finish: `${base}/finish`, cancel: base },
      { 'Authorization': `Bearer ${token}` }, trackUpload)
    uploadHandles.current.set(id, handle)
    setStatusMessage(t('uploads.started', { name: file.name }))
    void handle.done.then(async last => {
      uploadHandles.current.delete(id)
      if (last.phase === 'failed') {
        report(t('bim.uploadFailed', { detail: last.detail === 'network' || last.detail === 'timeout' ? t('uploads.failedNetwork') : last.detail ?? '' }), 'err')
        return
      }
      if (last.phase !== 'done') return
      uploadFiles.current.delete(id)
      if (activeSessionRef.current !== sessionId) { report(t('bim.uploadedLoading', { name: file.name }), 'ok'); return }   // (another session is on screen: it is listed when this one opens)
      setStatusMessage(t('bim.uploadedLoading', { name: file.name }))
      const item = { name: file.name, url: `/api/sessions/${sessionId}/bim/${file.name}` }
      // a model uploaded again: its former tiles leave the scene, the new version's come
      viewportRef.current?.removeBIMGroup(file.name)
      setBimModels(prev => prev.filter(m => m.filename !== file.name))
      bimHiddenRef.current = bimHiddenRef.current.filter(n => n !== file.name)
      setBimHidden(bimHiddenRef.current)
      setBimAvailable(prev => (prev.some(m => m.name === file.name) ? prev : [...prev, item]))
      const result = await loadBimModel(item)
      if (result) report(t('bim.loaded', { name: file.name, n: result.group.userData.parts ?? result.group.children.length }), 'ok')
      connectToServer()
    })
  }, [token, report, t, trackUpload, loadBimModel, connectToServer])
  const cancelUpload = useCallback((id: string) => { uploadHandles.current.get(id)?.cancel() }, [])
  const dismissUpload = useCallback((id: string) => {
    uploadFiles.current.delete(id)
    setUploads(prev => prev.filter(u => u.id !== id))
  }, [])
  const retryUpload = useCallback((id: string) => {
    const file = uploadFiles.current.get(id)
    const u = uploads.find(x => x.id === id)
    if (!file || !u || uploadHandles.current.has(id)) return
    if (u.kind === 'ifc') startIfcUpload(file, u.sessionId)
    else { pendingVideoSession.current = u.sessionId; void handleVideoSelected(file) }
  }, [uploads, startIfcUpload, handleVideoSelected])

  const deleteIfc = useCallback(async (filename: string, confirmed = false): Promise<boolean> => {
    if (!activeSession || !token) return false
    const ok = confirmed || await confirmDanger(t('bim.deleteMessage', { name: filename }), t('bim.deleteTitle'))
    if (!ok) return false
    try {
      const res = await fetch(`/api/sessions/${activeSession}/bim/${filename}`, { method: 'DELETE', headers: { 'Authorization': `Bearer ${token}` } })
      if (res.ok) { report(t('bim.deleted', { name: filename }), 'ok'); viewportRef.current?.removeBIMGroup(filename); setBimModels(prev => prev.filter(m => m.filename !== filename)); setBimAvailable(prev => prev.filter(m => m.name !== filename)); connectToServer(); return true }
      report(t('bim.deleteFailed', { detail: (await res.json()).detail }), 'err')
    } catch (err: any) { report(t('bim.deleteFailed', { detail: err.message }), 'err') }
    return false
  }, [activeSession, token, confirmDanger, report, t, connectToServer])
  /** merge whole objects of the segmentation into one */
  const mergeSegments = useCallback(async (target: number, sources: number[]): Promise<boolean> => {
    if (!activeSession) return false
    try {
      const r = await fetch('/api/segmentation/merge', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: activeSession, target_id: target, source_ids: sources }) })
      const d = await r.json()
      if (!r.ok) { report(t('brush.mergeFailed', { detail: d.detail || r.status }), 'err'); return false }
      const tgt = segments.find(x => x.id === target)
      report(t('brush.merged', { n: sources.length, target: tgt ? `${tgt.label} ${tgt.id}` : String(target) }), 'ok')
      await reloadSegments(activeSession)
      viewportRef.current?.refreshSegmentOBBs(activeSession)
      return true
    } catch (e) { report(t('brush.mergeFailed', { detail: String(e) }), 'err'); return false }
  }, [activeSession, segments, reloadSegments, report, t])
  const renamePlaced = useCallback(async (id: number, name: string): Promise<boolean> => {
    if (!activeSession) return false
    try {
      const r = await fetch('/api/objects/scene/update', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: activeSession, id, name }) })
      if (r.ok) { setPlacedObjects(prev => prev.map(o => (o.id === id ? { ...o, name } : o))); return true }
      report(t('instances.renameFailed', { status: r.status }), 'err')
    } catch { report(t('instances.renameFailed', { status: '' }), 'err') }
    return false
  }, [activeSession, report, t])
  /** insert one item of the object library into the scene as a reference object */
  const addLibraryItem = useCallback(async (it: { source: string; name: string; url: string }): Promise<boolean> => {
    if (!activeSession) return false
    try {
      const r = await fetch('/api/objects/scene/add', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: activeSession, name: it.name, url: it.url }) })
      const d = await r.json()
      if (d.ok) {
        setShowObjectLibrary(false)
        await viewportRef.current?.placeSceneObject(d.object)
        // a collection object (the reference human…) stands ON the floor, y = 0 (USER 2026-10-01)
        if (it.source === 'collection') viewportRef.current?.alignSceneObject('floor')
        return true
      }
    } catch { report(t('library.addFailed'), 'err') }
    return false
  }, [activeSession, report, t])
  // the lists' search boxes: the app's state, so STAC filters them by command
  const [sessionFilter, setSessionFilter] = useState('')
  const [instanceSearch, setInstanceSearch] = useState('')

  // ── STAC's commands of the interface (the database of commands: server/commands; the
  //    executors: ui/src/commands/registry.ts). USER 2026-11-14: "le pedi que conecte con el
  //    servidor y no conecto" / "le pedi que abra pccr y no abrio nada" — every command the
  //    catalogue declares for the interface has its executor HERE (the type below does not
  //    compile otherwise). They read the app's CURRENT state through a ref: registered once.
  const cmd = useRef({
    connected, connectToServer, disconnect, sessions, activeSession, handleSessionLoad, handleUnload,
    projectScans, activeScanTab, activateScan, openFuse, layout, setLang, lang, pointSize, tsdfMeshes,
    openObjectLibrary, openAutosegment, handleReconstruct,
    scanTabs, closeScanTab, handleSessionSelect, placedObjects, cubes, userVolumes, focusVolume, undoBrush,
    physicsDiameterCm, physicsBounce, isAdmin: user?.role === 'admin', deleteVolume, sceneObjSel,
    segments, canManage, renameSession, createSession, setReference, renameSegment, renamePlaced, addLibraryItem,
    downloadSessionZip, pickSessionZip,
    tickets, ticketCounts, startTicket, setTicketStatus, deleteTicket, focusTicket, signedIn: !!user,
    commonPoints, commonFit, startCommonMark, otherScans,
    sabanaIsThisScan: !sabanaScan || !activeScanTab || sabanaScan === activeScanTab,
    handlePipelineCancel, pipelineRunning, eraseBoxSel, readouts,
    bimModels, hasBim, sabanaVisible, sabanaLoading, handleGenerateComparison, runComparison, handleToggleSabana,
    deleteSession, deleteSegment, deleteTsdfMesh, runGenrecon, applyFloorLevel,
    mergeSegments, eraseMarks, hasConfidence, unsegmentedVisible, handlePickVideo, handleSegment, openSegmentationManager,
    resumeDialog, resumeBusy, resumeRun, resumeCancel, runAutosegment, interactiveSessionId,
  })
  cmd.current = {
    connected, connectToServer, disconnect, sessions, activeSession, handleSessionLoad, handleUnload,
    projectScans, activeScanTab, activateScan, openFuse, layout, setLang, lang, pointSize, tsdfMeshes,
    openObjectLibrary, openAutosegment, handleReconstruct,
    scanTabs, closeScanTab, handleSessionSelect, placedObjects, cubes, userVolumes, focusVolume, undoBrush,
    physicsDiameterCm, physicsBounce, isAdmin: user?.role === 'admin', deleteVolume, sceneObjSel,
    segments, canManage, renameSession, createSession, setReference, renameSegment, renamePlaced, addLibraryItem,
    downloadSessionZip, pickSessionZip,
    tickets, ticketCounts, startTicket, setTicketStatus, deleteTicket, focusTicket, signedIn: !!user,
    commonPoints, commonFit, startCommonMark, otherScans,
    sabanaIsThisScan: !sabanaScan || !activeScanTab || sabanaScan === activeScanTab,
    handlePipelineCancel, pipelineRunning, eraseBoxSel, readouts,
    bimModels, hasBim, sabanaVisible, sabanaLoading, handleGenerateComparison, runComparison, handleToggleSabana,
    deleteSession, deleteSegment, deleteTsdfMesh, runGenrecon, applyFloorLevel,
    mergeSegments, eraseMarks, hasConfidence, unsegmentedVisible, handlePickVideo, handleSegment, openSegmentationManager,
    resumeDialog, resumeBusy, resumeRun, resumeCancel, runAutosegment, interactiveSessionId,
  }
  /** what the interface says of itself with every question to STAC (the model needs the
   *  sessions' names to open one) */
  const getUiState = useCallback(() => {
    const c = cmd.current
    return {
      connected: c.connected, session: c.activeSession, scan: c.activeScanTab,
      sessions: c.sessions.map(x => x.name),
      scans: c.projectScans.map((sc: any) => (sc.kind === 'fused' ? String(sc.label) : `${sc.date} ${sc.label}`)),
      fullscreen: !!document.fullscreenElement, lang: c.lang,
    }
  }, [])
  useEffect(() => {
    type AppCommandId = Exclude<UiCommandId, PanelCommandId | ViewportCommandId | FlythroughCommandId | CalibrationCommandId | BimCommandId
      | EvaluationCommandId | ReportCommandId | TeamCommandId | CallCommandId | AdminCommandId
      | ManagerCommandId | FuseCommandId | ExportCommandId>
    const done: Outcome = { ok: true }
    const noSession: Outcome = { ok: false, reason: 'no_session' }
    const open = () => cmd.current.activeSession
    const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
    /** wait (bounded) for the app's state to follow an action: the ref is rewritten at each render */
    const until = async (test: () => boolean, ms: number) => {
      const end = Date.now() + ms
      while (!test() && Date.now() < end) await new Promise(r => setTimeout(r, 40))
      return test()
    }
    const ensureConnected = async () => {
      if (cmd.current.connected) return true
      await cmd.current.connectToServer()
      return until(() => cmd.current.connected, 4000)
    }
    const HEX_COLOUR = /^#[0-9a-fA-F]{6}$/
    /** a placed object by its id or by what the user called it */
    const placedBy = (id: number | string): { id: number; name: string } | Outcome => {
      if (!open()) return noSession
      const all = cmd.current.placedObjects
      if (!all.length) return { ok: false, reason: 'nothing_to_do' }
      const byId = typeof id === 'number' || /^\d+$/.test(String(id)) ? all.find(o => o.id === Number(id)) : undefined
      if (byId) return byId
      const found = findByName(all, String(id), o => [o.name])
      if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(o => o.name).join(', ') }
      return found.item ?? { ok: false, reason: 'not_found', detail: String(id) }
    }
    const notAllowed: Outcome = { ok: false, reason: 'not_allowed' }
    const ticketBy = (number: number): Ticket | Outcome =>
      cmd.current.tickets.find(x => x.number === Number(number)) ?? { ok: false, reason: 'not_found', detail: String(number) }
    /** a session of the server by what the user called it */
    const sessionBy = (spoken: string): { id: string; name: string } | Outcome => {
      const found = findByName(cmd.current.sessions, spoken, x => [x.id, x.name])
      if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(x => x.name).join(', ') }
      return found.item ?? { ok: false, reason: 'not_found', detail: spoken }
    }
    /** an object of the segmentation by its id or its label */
    const segmentBy = (id: number | string): SegmentInstance | Outcome => {
      if (!open()) return noSession
      const all = cmd.current.segments
      if (!all.length) return { ok: false, reason: 'nothing_to_do' }
      const byId = typeof id === 'number' || /^\d+$/.test(String(id)) ? all.find(x => x.id === Number(id)) : undefined
      if (byId) return byId
      const found = findByName(all, String(id), x => [x.label])
      if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.slice(0, 8).map(x => `${x.label} (${x.id})`).join(', ') }
      return found.item ?? { ok: false, reason: 'not_found', detail: String(id) }
    }
    const vec3 = (v: unknown): [number, number, number] | null =>
      Array.isArray(v) && v.length === 3 && v.every(x => typeof x === 'number' && Number.isFinite(x)) ? (v as [number, number, number]) : null
    /** the session's pipeline job that can still be cancelled */
    const liveJob = (): Outcome => {
      const job = cmd.current.pipelineRunning
      if (!job || ['done', 'failed', 'cancelled'].includes(job.status)) return { ok: false, reason: 'nothing_to_do' }
      return { ok: true, detail: job.session_id || open() || '' }
    }
    /** the BIM comparison needs a model and a segmentation */
    const comparable = (): Outcome => {
      if (!open()) return noSession
      return cmd.current.hasBim && cmd.current.segments.length > 0 ? done : { ok: false, reason: 'nothing_to_do' }
    }
    const meshBy = (mesh: string): MeshListItem | Outcome => {
      if (!open()) return noSession
      const all = cmd.current.tsdfMeshes
      if (!all.length) return { ok: false, reason: 'nothing_to_do' }
      const found = findByName(all, mesh, m => [m.folder, m.label])
      if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(m => m.label || m.folder).join(', ') }
      return found.item ?? { ok: false, reason: 'not_found', detail: mesh }
    }
    /** a command with confirmation over one found item: `prepare` names it, `run` acts on it */
    const onFound = <A, T>(find: (a: A) => T | Outcome, name: (x: T) => string, act: (x: T, a: A) => Promise<unknown> | unknown) => ({
      prepare: (a: A): Outcome => { const x = find(a); return isOutcome(x) ? x : { ok: true, detail: name(x) } },
      run: async (a: A): Promise<Outcome> => {
        const x = find(a)
        if (isOutcome(x)) return x
        const r = await act(x, a)
        return r === false || typeof r === 'string' ? { ok: false, reason: 'failed', detail: typeof r === 'string' ? r : name(x) } : { ok: true, detail: name(x) }
      },
    })
    const isOutcome = (x: unknown): x is Outcome => typeof x === 'object' && x !== null && 'ok' in x && typeof (x as { ok: unknown }).ok === 'boolean'
    const visibleIds = () => cmd.current.segments.filter(x => x.visible).map(x => x.id)
    /** the scans of a session (read from the server: a session that is not open has none here) */
    const scansOf = async (sid: string): Promise<any[]> => {
      try { const r = await fetch(`/sessions/${sid}/scans`); return r.ok ? ((await r.json()).scans || []).filter((sc: any) => sc.kind !== 'fused') : [] } catch { return [] }
    }
    /** scan keys by how the user called them; every scan when none is named */
    const keysOf = (all: any[], named: string[] | undefined): string[] | Outcome => {
      if (!all.length) return { ok: false, reason: 'nothing_to_do' }
      if (!named || !named.length) return all.map(sc => String(sc.key))
      const keys: string[] = []
      for (const n of named) {
        const found = findByName(all, n, scanNames)
        if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map((sc: any) => `${sc.date} ${sc.label}`).join(', ') }
        if (!found.item) return { ok: false, reason: 'not_found', detail: n }
        if (!keys.includes(String(found.item.key))) keys.push(String(found.item.key))
      }
      return keys
    }
    /** what a reconstruction order is, resolved: the session, the scans, replace, what is segmented after */
    const reconstruction = async (a: { session?: string; scans?: string[]; replace: boolean; segment?: string[] }) => {
      if (!(await ensureConnected())) return { ok: false, reason: 'server_down' } as Outcome
      const sn = a.session ? sessionBy(a.session) : (open() ? { id: open()!, name: open()! } : noSession)
      if (isOutcome(sn)) return sn
      const all = await scansOf(sn.id)
      const scans = keysOf(all, a.scans)
      if (isOutcome(scans)) return scans
      const segment = a.segment && a.segment.length ? keysOf(all, a.segment) : []
      if (isOutcome(segment)) return segment
      return { sid: sn.id, scans, segment: segment.filter(k => scans.includes(k)),
               detail: `${sn.name}: ${scans.join(', ')}${segment.length ? ` (+ ${segment.join(', ')})` : ''}` }
    }
    const autosegStages = (st: Record<string, unknown> | undefined) => ({
      vlm: typeof st?.vlm === 'boolean' ? st.vlm : true, sam3: typeof st?.sam3 === 'boolean' ? st.sam3 : true,
      certify: st?.certify === true, captions: st?.captions === true, genrecon: false,
    })
    /** the scans an autosegment order runs on: the named ones, else the open scan */
    const autosegScansOf = (named: string[] | undefined): string[] | Outcome => {
      if (!open()) return noSession
      if (!named || !named.length) return cmd.current.activeScanTab ? [cmd.current.activeScanTab] : { ok: false, reason: 'nothing_to_do' }
      return keysOf((cmd.current.projectScans as any[]).filter(sc => sc.kind !== 'fused'), named)
    }
    const interrupted = (): Outcome => {
      const r = cmd.current.resumeDialog
      return !r ? { ok: false, reason: 'nothing_to_do' } : cmd.current.resumeBusy ? { ok: false, reason: 'unavailable' } : { ok: true, detail: `${r.session} (${r.incomplete.length})` }
    }
    const TOOL: Record<string, Tool> = {
      navigate: 'navigate', measure_distance: 'measure-distance', measure_angle: 'measure-angle',
      section_box: 'section-box', brush: 'erase', align: 'align',
    }
    const scanNames = (sc: any): string[] => {
      const date = String(sc.date || '')
      const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date)
      // a scan is called by its date as people say it too: 2026-08-24 is "2408", "24/08"
      return [String(sc.key), date, String(sc.label || ''), `${date} ${sc.label || ''}`, ...(m ? [`${m[3]}${m[2]}`, `${m[3]}/${m[2]}`, `${m[3]} ${m[2]}`] : [])]
    }
    const executors: Executors<AppCommandId> = {
      'app.connect': async () => ((await ensureConnected()) ? done : { ok: false, reason: 'server_down' }),
      'app.disconnect': () => { cmd.current.disconnect(false); return done },
      'app.fullscreen': async ({ on }) => {
        const is = !!document.fullscreenElement
        const want = on ?? !is
        if (want !== is) {
          // the browser allows it only shortly after a click or a key (the microphone's press counts)
          try { if (want) await document.documentElement.requestFullscreen(); else await document.exitFullscreen() } catch { return { ok: false, reason: 'needs_gesture' } }
        }
        return { ok: true, state: want }
      },
      'app.open_settings': () => { setSettingsOpen(true); return done },
      'app.open_command_palette': () => { setPaletteOpen(true); return done },
      'app.set_language': ({ lang: l }) => { cmd.current.setLang(l); return done },
      'app.set_density': ({ density }) => { cmd.current.layout.setDensity(density); return done },
      'layout.show_panel': ({ panel }) => {
        if ((panel === 'instances' || panel === 'scans' || panel === 'bim') && !open()) return noSession
        cmd.current.layout.setLeftTab(panel); return done
      },
      'layout.hide_side_panel': () => { cmd.current.layout.setLeftTab(null); return done },
      'layout.show_inspector': ({ tab }) => { cmd.current.layout.openInspector(tab); return done },
      'layout.hide_inspector': () => { cmd.current.layout.setInspectorOpen(false); return done },
      'layout.show_dock': ({ tab }) => { if (tab === 'report') setActivePanel('analysis'); else cmd.current.layout.openDock(tab); return done },   // (the report lives in the BIM panel)
      'layout.hide_dock': () => { cmd.current.layout.setDockOpen(false); return done },
      'sessions.open': async ({ session }) => {
        if (!(await ensureConnected())) return { ok: false, reason: 'server_down' }
        await until(() => cmd.current.sessions.length > 0, 2000)
        const found = findByName(cmd.current.sessions, session, x => [x.id, x.name])
        if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(x => x.name).join(', ') }
        if (!found.item) return { ok: false, reason: 'not_found', detail: session }
        cmd.current.handleSessionLoad(found.item.id)
        return { ok: true, detail: found.item.name }
      },
      'sessions.close': () => { if (!open()) return noSession; cmd.current.handleUnload(); return done },
      'sessions.list': async () => {
        if (!(await ensureConnected())) return { ok: false, reason: 'server_down' }
        await until(() => cmd.current.sessions.length > 0, 2000)
        const names = cmd.current.sessions.map(x => x.name)
        return names.length ? { ok: true, detail: names.join(', ') } : { ok: false, reason: 'nothing_to_do' }
      },
      'scans.open': ({ scan }) => {
        const sid = open()
        if (!sid) return noSession
        const found = findByName(cmd.current.projectScans as any[], scan, scanNames)
        if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map((sc: any) => `${sc.date} ${sc.label}`).join(', ') }
        if (!found.item) return { ok: false, reason: 'not_found', detail: scan }
        const sc: any = found.item
        cmd.current.activateScan(sid, { key: sc.key, label: sc.label, date: sc.date, kind: (sc.kind || 'scan') as 'scan' | 'fused' })
        return { ok: true, detail: `${sc.date} ${sc.label}` }
      },
      'scans.list': () => {
        if (!open()) return noSession
        const names = (cmd.current.projectScans as any[]).map(sc => (sc.kind === 'fused' ? String(sc.label) : `${sc.date} ${sc.label}`))
        return names.length ? { ok: true, detail: names.join(', ') } : { ok: false, reason: 'nothing_to_do' }
      },
      'scans.open_fuse': () => {
        const sid = open()
        if (!sid) return noSession
        if ((cmd.current.projectScans as any[]).filter(sc => sc.kind !== 'fused').length < 2) return { ok: false, reason: 'nothing_to_do' }
        cmd.current.openFuse(sid); return done
      },
      'viewer.set_tool': ({ tool }) => { if (!open()) return noSession; setActiveTool(TOOL[tool]); return done },
      'viewer.clear_measurements': () => { if (!open()) return noSession; viewportRef.current?.clearMeasurements(); return done },
      'viewer.remove_section_box': () => { if (!open()) return noSession; viewportRef.current?.resetSectionBox(); setActiveTool('navigate'); return done },
      'viewer.show_unsegmented': ({ on }) => { if (!open()) return noSession; setUnsegmentedVisible(on); viewportRef.current?.setSegmentVisibility(0, on); return { ok: true, state: on } },
      'display.shadows': ({ on }) => { setShadowsOn(on); return { ok: true, state: on } },
      'display.axes': ({ on }) => { setShowAxes(on); return { ok: true, state: on } },
      'display.grid': ({ on }) => { setShowGrid(on); return { ok: true, state: on } },
      'display.camera_poses': ({ on }) => { if (!open()) return noSession; setShowCameraPoses(on); return { ok: true, state: on } },
      'display.points_as_cubes': ({ on }) => { setCubesOn(on); return { ok: true, state: on } },
      'display.point_size': ({ size, change }) => {
        if (!open()) return noSession
        // "larger" / "smaller": one step of the size, as a turn of the slider
        const now = cmd.current.pointSize
        const v = clamp(size ?? (change === 'larger' ? now * 1.5 : change === 'smaller' ? now / 1.5 : now), 0.01, 5)
        setPointSize(v)
        return { ok: true, detail: String(Math.round(v * 100) / 100) }
      },
      'display.point_opacity': ({ opacity }) => { if (!open()) return noSession; setPointOpacity(clamp(opacity, 0, 1)); return done },
      'display.light': ({ intensity }) => { if (!open()) return noSession; setLightIntensity(clamp(intensity, 0, 2)); return done },
      'display.scene_look': () => { if (!open()) return noSession; setSceneLookOpen(true); return done },
      'meshes.show': ({ on, mesh }) => {
        if (!open()) return noSession
        const all = cmd.current.tsdfMeshes
        if (!all.length) return { ok: false, reason: 'nothing_to_do' }
        let targets = all
        if (mesh) {
          const found = findByName(all, mesh, m => [m.folder, m.label])
          if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(m => m.label || m.folder).join(', ') }
          if (!found.item) return { ok: false, reason: 'not_found', detail: mesh }
          targets = [found.item]
        }
        const folders = new Set(targets.map(m => m.folder))
        setTsdfMeshes(prev => prev.map(x => (folders.has(x.folder) ? { ...x, visible: on } : x)))
        folders.forEach(f => viewportRef.current?.setTsdfVisibility(f, on))
        return { ok: true, state: on }
      },
      'meshes.wireframe': ({ on }) => {
        if (!open()) return noSession
        const all = cmd.current.tsdfMeshes
        if (!all.length) return { ok: false, reason: 'nothing_to_do' }
        setTsdfMeshes(prev => prev.map(x => ({ ...x, wireframe: on })))
        all.forEach(m => viewportRef.current?.setMeshWireframe('tsdf', m.folder, on))
        return { ok: true, state: on }
      },
      'meshes.open_genrecon': () => { if (!open()) return noSession; setGenreconOpen(true); return done },
      'export.open': () => { const sid = open(); if (!sid) return noSession; openDownload(sid, 'export'); return done },
      // ── common points: the same point marked on two scans, and what they give between them ──
      'scans.common_points_open': () => {
        if (!open()) return noSession
        if (!cmd.current.otherScans.length) return { ok: false, reason: 'failed', detail: tt('commonPoints.needsTwoScans') }
        setCommonOpen(true); return done
      },
      // (a NEW point, or the named one; the POINT itself is the user's next click on the model)
      'scans.common_point_mark': async ({ name }) => {
        if (!open()) return noSession
        const wanted = String(name ?? '').trim()
        const existing = wanted ? cmd.current.commonPoints.find(x => x.name.toLowerCase() === wanted.toLowerCase()) : undefined
        if (wanted && !existing) return { ok: false, reason: 'not_found', detail: wanted }
        const r = await cmd.current.startCommonMark(existing ? existing.id : null)
        return r === true ? { ok: true, detail: existing ? existing.name : '' } : { ok: false, reason: 'failed', detail: r }
      },
      'scans.common_points_factor': () => {
        if (!open()) return noSession
        setCommonOpen(true)
        const f = cmd.current.commonFit
        return { ok: true, detail: f ? tt('commonPoints.factorSpoken', { scale: f.scale.toFixed(4), yaw: f.yaw_deg.toFixed(1), rms: (f.rms_m * 1000).toFixed(0), n: f.pairs })
                                    : tt('commonPoints.noFit') }
      },
      // ── tickets: a point of the model marked as a review item or a non-conformity ──
      'tickets.open': () => { if (!open()) return noSession; cmd.current.layout.setLeftTab('tickets'); return done },
      // (the kind and the title are taken; the POINT is the user's next click on the model)
      'tickets.create': ({ kind, title }) => {
        if (!open()) return noSession
        if (!cmd.current.signedIn) return notAllowed
        const v = String(title ?? '').trim()
        if (!v) return { ok: false, reason: 'failed', detail: tt('tickets.needsTitle') }
        cmd.current.startTicket({ kind, title: v, description: '' })
        return { ok: true, detail: v }
      },
      'tickets.list': () => {
        if (!open()) return noSession
        cmd.current.layout.setLeftTab('tickets')
        const c = cmd.current.ticketCounts ?? { open: 0, resolved: 0, review: 0, non_conformity: 0 }
        return { ok: true, detail: tt('tickets.countsSpoken', { open: c.open, issues: c.non_conformity, reviews: c.review, resolved: c.resolved }) }
      },
      'tickets.focus': ({ number }) => {
        if (!open()) return noSession
        const tk = ticketBy(number)
        if ('ok' in tk) return tk
        cmd.current.layout.setLeftTab('tickets'); cmd.current.focusTicket(tk)
        return { ok: true, detail: `${tk.number}, ${tk.title}` }
      },
      'tickets.resolve': async ({ number }) => {
        if (!open()) return noSession
        const tk = ticketBy(number)
        if ('ok' in tk) return tk
        const r = await cmd.current.setTicketStatus(tk, 'resolved')
        return r === true ? { ok: true, detail: String(tk.number) } : { ok: false, reason: 'failed', detail: r }
      },
      'tickets.reopen': async ({ number }) => {
        if (!open()) return noSession
        const tk = ticketBy(number)
        if ('ok' in tk) return tk
        const r = await cmd.current.setTicketStatus(tk, 'open')
        return r === true ? { ok: true, detail: String(tk.number) } : { ok: false, reason: 'failed', detail: r }
      },
      // (confirm: true — `prepare` changes nothing and names what `run` will remove)
      'tickets.delete': {
        prepare: ({ number }) => { if (!open()) return noSession; const tk = ticketBy(number); return 'ok' in tk ? tk : { ok: true, detail: `${tk.number}, ${tk.title}` } },
        run: async ({ number }) => {
          if (!open()) return noSession
          const tk = ticketBy(number)
          if ('ok' in tk) return tk
          const r = await cmd.current.deleteTicket(tk, true)
          return r === true ? { ok: true, detail: String(tk.number) } : { ok: false, reason: 'failed', detail: r }
        },
      },
      'calibration.measure_distance': () => {
        if (!open()) return noSession
        setCalibrating('distance'); setActiveTool('measure-distance'); setStatusMessage(tt('calibration.measureStatus')); return done
      },
      'calibration.measure_plane': () => {
        if (!open()) return noSession
        setCalibrating('plane'); setActiveTool('measure-plane'); setStatusMessage(tt('calibration.planeStatus')); return done
      },
      'calibration.open': () => { if (!open()) return noSession; setCalibrationDraft(null); setCalibrationOpen(true); return done },
      'objects.open_library': () => { if (!open()) return noSession; void cmd.current.openObjectLibrary(); return done },
      'physics.panel': ({ on }) => { if (!open()) return noSession; setPhysicsOpen(on); return { ok: true, state: on } },
      'segmentation.open_autosegment': () => { if (!open()) return noSession; void cmd.current.openAutosegment(); return done },
      'pipeline.open': async ({ session }) => {
        let sid = open()
        if (session) {
          if (!(await ensureConnected())) return { ok: false, reason: 'server_down' }
          const found = findByName(cmd.current.sessions, session, x => [x.id, x.name])
          if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(x => x.name).join(', ') }
          if (!found.item) return { ok: false, reason: 'not_found', detail: session }
          sid = found.item.id
        }
        if (!sid) return noSession
        void cmd.current.handleReconstruct(sid)
        return done
      },
      'flythrough.open': () => { const sid = open(); if (!sid) return noSession; setFlythroughOpen(sid); return done },
      'flythrough.close': () => { setFlythroughOpen(null); return done },
      // ── the second set (2026-11-14): what was a simple control of the interface ──
      'app.logout': () => { cmd.current.disconnect(true); return done },
      'admin.open': () => { if (!cmd.current.isAdmin) return { ok: false, reason: 'unavailable' }; setAdminOpen(true); return done },
      'calibration.calibrate_readout': ({ readout_id }) => {
        if (!open()) return noSession
        const distances = cmd.current.readouts.filter(r => r.kind === 'distance' && !r.tag)
        const id = readout_id ?? distances[distances.length - 1]?.id
        const d = id ? viewportRef.current?.getDistance(id) : null
        if (!id || !d) return readout_id ? { ok: false, reason: 'not_found', detail: readout_id } : { ok: false, reason: 'nothing_to_do' }
        setCalibrationDraft({ kind: 'distance', readoutId: id, ...d }); setCalibrationOpen(true)
        return { ok: true, detail: `${d.metres.toFixed(3)} m` }
      },
      'calibration.close': () => { setCalibrationOpen(false); setCalibrationDraft(null); return done },
      'sessions.select': async ({ session }) => {
        if (!(await ensureConnected())) return { ok: false, reason: 'server_down' }
        const found = findByName(cmd.current.sessions, session, x => [x.id, x.name])
        if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(x => x.name).join(', ') }
        if (!found.item) return { ok: false, reason: 'not_found', detail: session }
        cmd.current.handleSessionSelect(found.item.id); cmd.current.layout.setLeftTab('sessions')
        return { ok: true, detail: found.item.name }
      },
      'scans.close_tab': ({ scan }) => {
        const tabs = cmd.current.scanTabs
        if (!open() || !tabs.length) return noSession
        let key = cmd.current.activeScanTab
        if (scan) {
          const found = findByName(tabs, scan, scanNames)
          if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(x => `${x.date} ${x.label}`).join(', ') }
          if (!found.item) return { ok: false, reason: 'not_found', detail: scan }
          key = found.item.key
        }
        if (!key) return { ok: false, reason: 'nothing_to_do' }
        cmd.current.closeScanTab(key); return done
      },
      'scans.cycle_tab': ({ direction }) => {
        const sid = open(), tabs = cmd.current.scanTabs
        if (!sid) return noSession
        if (tabs.length < 2) return { ok: false, reason: 'nothing_to_do' }
        const i = tabs.findIndex(x => x.key === cmd.current.activeScanTab)
        const next = tabs[(i + (direction === 'prev' ? tabs.length - 1 : 1)) % tabs.length]
        cmd.current.activateScan(sid, next)
        return { ok: true, detail: `${next.date} ${next.label}` }
      },
      'display.set_background': ({ kind, color }) => {
        if (!open()) return noSession
        setSceneLook(prev => ({ ...prev, background: { kind, color: color && HEX_COLOUR.test(color) ? color : prev.background.color } }))
        return done
      },
      'display.set_grid_style': ({ cell_m, major_every, color }) => {
        if (!open()) return noSession
        setSceneLook(prev => ({ ...prev, grid: { cellM: cell_m ?? prev.grid.cellM, majorEvery: major_every ?? prev.grid.majorEvery, color: color && HEX_COLOUR.test(color) ? color : prev.grid.color } }))
        return done
      },
      'display.reset_scene_look': () => { if (!open()) return noSession; setSceneLook(DEFAULT_LOOK); return done },
      'display.set_point_budget': ({ millions }) => {
        if (!open()) return noSession
        const m = clamp(millions, 2, 40); setPointBudget(m * 1e6)
        return { ok: true, detail: String(Math.round(m * 10) / 10) }
      },
      'display.set_confidence_threshold': ({ threshold }) => {
        if (!open()) return noSession
        const v = clamp(threshold > 1 ? threshold / 100 : threshold, 0, 1); setConfidenceThreshold(v)   // "30" is 30 %
        return { ok: true, detail: `${Math.round(v * 100)} %` }
      },
      'brush.set_shape': ({ shape }) => { if (!open()) return noSession; setEraseShape(shape); return done },
      'brush.set_size': ({ radius_m }) => {
        if (!open()) return noSession
        const r = clamp(radius_m, 0.03, 1.5); setEraseRadius(r)
        return { ok: true, detail: String(Math.round(r * 100) / 100) }
      },
      'brush.set_rotation': ({ yaw_deg }) => {
        if (!open()) return noSession
        const a = clamp(yaw_deg, 0, 90); setEraseYawDeg(a)
        return { ok: true, detail: String(Math.round(a)) }
      },
      'brush.preview_confidence': ({ threshold }) => {
        if (!open()) return noSession
        const v = clamp(threshold > 1 ? threshold / 100 : threshold, 0, 1); viewportRef.current?.setConfHighlight(v)
        return { ok: true, detail: `${Math.round(v * 100)} %` }
      },
      'brush.cancel_confidence_preview': () => { if (!open()) return noSession; viewportRef.current?.setConfHighlight(null); return done },
      'brush.clear_marks': () => { if (!open()) return noSession; viewportRef.current?.clearEraseMarks(); return done },
      'brush.undo': () => { if (!open()) return noSession; void cmd.current.undoBrush(); return done },
      'objects.focus': ({ id }) => {
        const o = placedBy(id)
        if ('ok' in o) return o
        return viewportRef.current?.flyToObject('placed', o.id) ? { ok: true, detail: o.name } : { ok: false, reason: 'unavailable' }
      },
      'objects.set_visible': ({ id, on }) => {
        const o = placedBy(id)
        if ('ok' in o) return o
        viewportRef.current?.setSceneObjectVisible(o.id, on)
        return { ok: true, state: on, detail: o.name }
      },
      'objects.set_obb': ({ id, on }) => {
        const o = placedBy(id)
        if ('ok' in o) return o
        togglePlacedObb(o.id, on)
        return { ok: true, state: on, detail: o.name }
      },
      'objects.set_gizmo_mode': ({ mode }) => { if (!open()) return noSession; viewportRef.current?.setSceneObjectMode(mode); return done },
      'objects.align': ({ op, target }) => { if (!open()) return noSession; viewportRef.current?.alignSceneObject(op, target); return done },
      'instances.cubes_set_visible': ({ id, on }) => {
        if (!open()) return noSession
        if (!cmd.current.cubes.some(c => c.id === id)) return { ok: false, reason: 'not_found', detail: String(id) }
        setCubeVisible(prev => { const n = new Set(prev); if (on) n.add(id); else n.delete(id); return n })
        viewportRef.current?.setCubeVisible(id, on)
        return { ok: true, state: on }
      },
      'instances.cubes_set_all_visible': ({ on }) => {
        if (!open()) return noSession
        const all = cmd.current.cubes
        if (!all.length) return { ok: false, reason: 'nothing_to_do' }
        setCubeVisible(on ? new Set(all.map(c => c.id)) : new Set())
        all.forEach(c => viewportRef.current?.setCubeVisible(c.id, on))
        return { ok: true, state: on }
      },
      'instances.cubes_focus': ({ id }) => {
        if (!open()) return noSession
        if (!cmd.current.cubes.some(c => c.id === id)) return { ok: false, reason: 'not_found', detail: String(id) }
        viewportRef.current?.focusCube(id); return done
      },
      'volumes.focus': ({ volume_id }) => {
        const v = cmd.current.userVolumes.find(x => x.volume_id === volume_id)
        if (!open()) return noSession
        if (!v) return { ok: false, reason: 'not_found', detail: String(volume_id) }
        cmd.current.focusVolume(volume_id); return { ok: true, detail: v.name }
      },
      // (confirm: true — `prepare` changes nothing and names what `run` will act on)
      'volumes.delete': (() => {
        const find = ({ volume_id }: { volume_id: number }): Outcome => {
          if (!open()) return noSession
          const v = cmd.current.userVolumes.find(x => x.volume_id === volume_id)
          return v ? { ok: true, detail: v.name || String(volume_id) } : { ok: false, reason: 'not_found', detail: String(volume_id) }
        }
        return { prepare: find, run: async a => { const o = find(a); if (o.ok) await cmd.current.deleteVolume(a.volume_id); return o } }
      })(),
      'objects.remove': {
        prepare: ({ id }) => { const o = placedBy(id); return 'ok' in o ? o : { ok: true, detail: o.name } },
        run: ({ id }) => {
          const o = placedBy(id)
          if ('ok' in o) return o
          viewportRef.current?.removeSceneObject(o.id)
          return { ok: true, detail: o.name }
        },
      },
      'objects.remove_selected': (() => {
        const selected = (): { id: number; name: string } | Outcome => {
          if (!open()) return noSession
          const id = cmd.current.sceneObjSel
          const o = id == null ? undefined : cmd.current.placedObjects.find(x => x.id === id)
          return o ?? { ok: false, reason: 'nothing_to_do' }
        }
        return {
          prepare: () => { const o = selected(); return 'ok' in o ? o : { ok: true, detail: o.name } },
          run: () => { const o = selected(); if ('ok' in o) return o; viewportRef.current?.removeSceneObject(o.id); return { ok: true, detail: o.name } },
        }
      })(),
      'sessions.create': async ({ name }) => {
        if (!cmd.current.canManage) return notAllowed
        if (!(await ensureConnected())) return { ok: false, reason: 'server_down' }
        const r = await cmd.current.createSession(name)
        return r === true ? done : { ok: false, reason: 'failed', detail: r }
      },
      'sessions.rename': async ({ session, name }) => {
        if (!cmd.current.canManage) return notAllowed
        if (!(await ensureConnected())) return { ok: false, reason: 'server_down' }
        const sn = sessionBy(session)
        if ('ok' in sn) return sn
        const r = await cmd.current.renameSession(sn.id, name)
        return r === true ? { ok: true, detail: sn.name } : { ok: false, reason: 'failed', detail: r }
      },
      'sessions.delete': onFound(
        ({ session }: { session: string }) => (cmd.current.canManage ? sessionBy(session) : notAllowed),
        sn => sn.name, sn => cmd.current.deleteSession(sn.id, true)),
      'instances.delete': onFound(({ id }: { id: number | string }) => segmentBy(id), seg => `${seg.label} (${seg.id})`, seg => cmd.current.deleteSegment(seg, true)),
      'instances.set_floor_level': onFound(({ id }: { id: number | string }) => segmentBy(id), seg => `${seg.label} (${seg.id})`,
        seg => cmd.current.applyFloorLevel(open()!, 'explicit', seg.id)),
      'meshes.delete': onFound(({ mesh }: { mesh: string }) => meshBy(mesh), m => m.label || m.folder, m => cmd.current.deleteTsdfMesh(m, true)),
      'meshes.run_genrecon': onFound(
        (_a: { confidence: number }) => { const sid = open(); return sid ? { sid, scan: cmd.current.activeScanTab } : noSession },
        x => `${x.sid}${x.scan ? ` ${x.scan}` : ''}`, (_x, a) => cmd.current.runGenrecon(a.confidence)),
      'deviation.open_compare': () => { const c = comparable(); if (c.ok) cmd.current.handleGenerateComparison(); return c },
      'deviation.run_comparison': onFound(
        (_a: { registration: 'auto' | 'manual' }) => { const c = comparable(); return !c.ok ? c : cmd.current.sabanaLoading ? { ok: false as const, reason: 'unavailable' as const } : { sid: open()! } },
        x => x.sid, (_x, a) => { setUseManualAlignment(a.registration === 'manual'); void cmd.current.runComparison(a.registration) }),
      'deviation.toggle_view': ({ on }) => {
        const sid = open()
        if (!sid) return noSession
        if (!cmd.current.sessions.find(x => x.id === sid)?.hasSabana || !cmd.current.sabanaIsThisScan) return { ok: false, reason: 'nothing_to_do' }
        if (on !== cmd.current.sabanaVisible) cmd.current.handleToggleSabana()
        return { ok: true, state: on }
      },
      'sessions.download_zip': async ({ session }) => {
        if (!cmd.current.canManage) return notAllowed
        if (!(await ensureConnected())) return { ok: false, reason: 'server_down' }
        const sn = sessionBy(session)
        if ('ok' in sn) return sn
        const r = await cmd.current.downloadSessionZip(sn.id)
        return r === true ? { ok: true, detail: sn.name } : { ok: false, reason: 'failed', detail: r }
      },
      // (the ZIP is picked by hand: the file window opens; the upload, the check and the extraction follow)
      'sessions.upload_zip': async () => {
        if (!cmd.current.canManage) return notAllowed
        if (!(await ensureConnected())) return { ok: false, reason: 'server_down' }
        cmd.current.pickSessionZip()
        return done
      },
      // (the file itself is picked by hand: the browser's file window opens; the upload and the
      // frame extraction start once a video is chosen)
      'sessions.upload_video': onFound(
        ({ session }: { session: string }) => (cmd.current.canManage ? sessionBy(session) : notAllowed),
        sn => sn.name, sn => cmd.current.handlePickVideo(sn.id)),
      'sessions.segment_auto': onFound(
        ({ session }: { session?: string }) => {
          const sid = open()
          if (!sid) return noSession
          if (!session) return { id: sid, name: sid }
          const sn = sessionBy(session)
          // (the button segments the LOADED session: another one has to be opened first)
          return isOutcome(sn) ? sn : sn.id === sid ? sn : { ok: false as const, reason: 'unavailable' as const }
        },
        sn => sn.name, sn => cmd.current.handleSegment(sn.id)),
      'pipeline.run': {
        prepare: async a => { const r = await reconstruction(a); return isOutcome(r) ? r : { ok: true, detail: r.detail } },
        run: async a => {
          const r = await reconstruction(a)
          if (isOutcome(r)) return r
          try {
            const res = await fetch('/api/pipeline/run', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                                         body: JSON.stringify({ session_id: r.sid, replace: a.replace, scans: r.scans, segment: r.segment }) })
            const d = await res.json().catch(() => ({}))
            if (!res.ok || !d.ok) return { ok: false, reason: 'failed', detail: String(d.detail || d.error || `HTTP ${res.status}`) }
            setPipelineRunning({ session_id: r.sid, status: 'queued', current_stage_idx: -1, stages: [], scans: r.scans })
            setStatusMessage(tt('pipeline.started', { session: r.sid, n: r.scans.length }))
            return { ok: true, detail: r.detail }
          } catch (e) { return { ok: false, reason: 'failed', detail: e instanceof Error ? e.message : String(e) } }
        },
      },
      'segmentation.open_manager': onFound(
        ({ session }: { session?: string }) => {
          const sid = open()
          if (!sid) return noSession
          if (cmd.current.interactiveSessionId) return { ok: false as const, reason: 'nothing_to_do' as const }
          if (!session) return { id: sid, name: sid }
          const sn = sessionBy(session)
          return isOutcome(sn) ? sn : sn.id === sid ? sn : { ok: false as const, reason: 'unavailable' as const }
        },
        sn => sn.name, sn => cmd.current.openSegmentationManager(sn.id)),
      'segmentation.resume_run': { prepare: interrupted, run: () => { const o = interrupted(); if (o.ok) void cmd.current.resumeRun(); return o } },
      'segmentation.resume_cancel_delete': { prepare: interrupted, run: () => { const o = interrupted(); if (o.ok) void cmd.current.resumeCancel(); return o } },
      'segmentation.run_autosegment': {
        prepare: ({ scans }) => { const k = autosegScansOf(scans); return isOutcome(k) ? k : { ok: true, detail: `${open()}: ${k.join(', ')}` } },
        run: async ({ scans, vlm_prompt, sam3_prompts, stages }) => {
          const k = autosegScansOf(scans)
          if (isOutcome(k)) return k
          let prompt = vlm_prompt, list = sam3_prompts
          if (prompt === undefined || list === undefined) {
            // the prompts not given are the scan's saved ones
            try {
              const r = await fetch(`/api/autosegment/${open()}?scan=${encodeURIComponent(k[0])}`)
              const d = await r.json()
              if (!r.ok || !d.ok) return { ok: false, reason: 'failed', detail: String(d.detail || d.error || `HTTP ${r.status}`) }
              prompt = prompt ?? String(d.vlm_prompt ?? ''); list = list ?? (Array.isArray(d.sam3_prompts) ? d.sam3_prompts.map(String) : [])
            } catch (e) { return { ok: false, reason: 'failed', detail: e instanceof Error ? e.message : String(e) } }
          }
          const r = await cmd.current.runAutosegment(prompt ?? '', list ?? [], autosegStages(stages), k)
          return r === true ? { ok: true, detail: `${open()}: ${k.join(', ')}` } : { ok: false, reason: 'failed', detail: r }
        },
      },
      'brush.apply_confidence_filter': onFound(
        (_a: { threshold: number }) => (!open() ? noSession : !cmd.current.hasConfidence ? { ok: false as const, reason: 'unavailable' as const } : { sid: open()! }),
        x => x.sid, async (_x, a) => { await viewportRef.current?.applyConfidenceFilter(a.threshold, visibleIds(), cmd.current.unsegmentedVisible); setEraseConfThr(a.threshold); setEraseConfArmed(false) }),
      'brush.erase_marked': onFound(
        (_a: Record<string, never>) => (!open() ? noSession : cmd.current.eraseMarks > 0 ? { n: cmd.current.eraseMarks } : { ok: false as const, reason: 'nothing_to_do' as const }),
        x => String(x.n), () => viewportRef.current?.commitErase(null, undefined, visibleIds())),
      'brush.assign_marked': onFound(
        ({ target, name }: { target: number | string; name?: string }) => {
          if (!open()) return noSession
          if (cmd.current.eraseMarks <= 0) return { ok: false as const, reason: 'nothing_to_do' as const }
          if (String(target).toLowerCase() === 'new') return name && name.trim() ? { fresh: name.trim() } : { ok: false as const, reason: 'failed' as const, detail: 'name' }
          const seg = segmentBy(target)
          return isOutcome(seg) ? seg : { seg }
        },
        x => ('fresh' in x ? x.fresh! : `${x.seg.label} (${x.seg.id})`),
        async x => { await viewportRef.current?.commitErase('fresh' in x ? null : x.seg.id, 'fresh' in x ? x.fresh : undefined, visibleIds(), cmd.current.unsegmentedVisible); setEraseTarget('') }),
      'brush.merge_segments': onFound(
        ({ target, sources }: { target: number | string; sources: number[] }) => {
          const seg = segmentBy(target)
          if (isOutcome(seg)) return seg
          const ids = [...new Set(sources)].filter(id => id !== seg.id)
          const gone = ids.filter(id => !cmd.current.segments.some(x => x.id === id))
          if (gone.length) return { ok: false as const, reason: 'not_found' as const, detail: gone.join(', ') }
          return ids.length ? { seg, ids } : { ok: false as const, reason: 'nothing_to_do' as const }
        },
        x => `${x.ids.join(', ')} → ${x.seg.label} (${x.seg.id})`, x => cmd.current.mergeSegments(x.seg.id, x.ids)),
      'sessions.filter': ({ text }) => { cmd.current.layout.setLeftTab('sessions'); setSessionFilter(text); return done },
      'scans.set_reference': async ({ scan }) => {
        const sid = open()
        if (!sid) return noSession
        const found = findByName((cmd.current.projectScans as any[]).filter(sc => sc.kind !== 'fused'), scan, scanNames)
        if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map((sc: any) => `${sc.date} ${sc.label}`).join(', ') }
        if (!found.item) return { ok: false, reason: 'not_found', detail: scan }
        const sc: any = found.item
        if (sc.is_reference) return { ok: true, detail: `${sc.date} ${sc.label}` }
        return (await cmd.current.setReference(sid, sc)) ? { ok: true, detail: `${sc.date} ${sc.label}` } : { ok: false, reason: 'failed', detail: `${sc.date} ${sc.label}` }
      },
      'objects.add': async ({ name }) => {
        if (!open()) return noSession
        let items: Array<{ source: string; name: string; url: string }> = []
        try { const r = await fetch('/api/objects/library'); if (r.ok) items = (await r.json()).items || [] } catch { return { ok: false, reason: 'server_down' } }
        if (!items.length) return { ok: false, reason: 'nothing_to_do' }
        const found = findByName(items, name, it => [it.name, it.name.replace(/\.[a-z0-9]+$/i, '')])
        if (found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.slice(0, 8).map(it => it.name).join(', ') }
        if (!found.item) return { ok: false, reason: 'not_found', detail: name }
        return (await cmd.current.addLibraryItem(found.item)) ? { ok: true, detail: found.item.name } : { ok: false, reason: 'failed', detail: found.item.name }
      },
      'objects.rename': async ({ id, name }) => {
        const o = placedBy(id)
        if ('ok' in o) return o
        return (await cmd.current.renamePlaced(o.id, name)) ? { ok: true, detail: o.name } : { ok: false, reason: 'failed', detail: o.name }
      },
      'pipeline.cancel': { prepare: liveJob, run: () => { const o = liveJob(); if (o.ok) cmd.current.handlePipelineCancel(); return o } },
      'brush.set_box_gizmo_mode': ({ mode }) => { if (!cmd.current.eraseBoxSel) return { ok: false, reason: 'needs_selection' }; viewportRef.current?.setEraseBoxMode(mode); return done },
      'brush.remove_box': () => { if (!cmd.current.eraseBoxSel) return { ok: false, reason: 'needs_selection' }; viewportRef.current?.removeSelectedEraseBox(); return done },
      'instances.rename': async ({ id, label }) => {
        const seg = segmentBy(id)
        if ('ok' in seg) return seg
        const clean = label.trim()
        if (!clean) return { ok: false, reason: 'failed', detail: label }
        return (await cmd.current.renameSegment(seg, clean)) ? { ok: true, detail: `${seg.label} (${seg.id})` } : { ok: false, reason: 'failed', detail: seg.label }
      },
      'instances.filter': ({ text }) => { if (!open()) return noSession; cmd.current.layout.setLeftTab('instances'); setInstanceSearch(text); return done },
      'viewer.orient_view': ({ dir }) => {
        if (!open()) return noSession
        const d = vec3(dir)
        if (!d || Math.hypot(d[0], d[1], d[2]) === 0) return { ok: false, reason: 'failed', detail: JSON.stringify(dir) }
        viewportRef.current?.orientView(d); return done
      },
      'viewer.fly_to_point': ({ position, radius }) => {
        if (!open()) return noSession
        const p = vec3(position)
        if (!p) return { ok: false, reason: 'failed', detail: JSON.stringify(position) }
        // (no radius asked: 2 m of scene around the point — a framing, not a measurement)
        viewportRef.current?.flyToPoint(p, radius && radius > 0 ? radius : 2); return done
      },
      'viewer.frame_box': ({ min, max }) => {
        if (!open()) return noSession
        const lo = vec3(min), hi = vec3(max)
        if (!lo || !hi) return { ok: false, reason: 'failed', detail: JSON.stringify([min, max]) }
        viewportRef.current?.frameBox(lo.map((v, k) => Math.min(v, hi[k])), lo.map((v, k) => Math.max(v, hi[k]))); return done
      },
      'layout.resize_panel': async ({ panel, size_px }) => {
        const l = cmd.current.layout
        if (panel === 'left') l.setLeftWidth(size_px); else if (panel === 'inspector') l.setInspectorWidth(size_px); else l.setDockHeight(size_px)
        // (the layout clamps the size to its limits: what STAC says is what the panel took)
        await new Promise(r => setTimeout(r, 60))
        const st = cmd.current.layout.state
        return { ok: true, detail: String(Math.round(panel === 'left' ? st.leftWidth : panel === 'inspector' ? st.inspectorWidth : st.dockHeight)) }
      },
      'volumes.set_visible': ({ volume_id, on }) => {
        if (!open()) return noSession
        if (!cmd.current.userVolumes.some(x => x.volume_id === volume_id)) return { ok: false, reason: 'not_found', detail: String(volume_id) }
        toggleVolume(volume_id, on); return { ok: true, state: on }
      },
      'volumes.set_obb': ({ volume_id, on }) => {
        if (!open()) return noSession
        if (!cmd.current.userVolumes.some(x => x.volume_id === volume_id)) return { ok: false, reason: 'not_found', detail: String(volume_id) }
        toggleVolumeObb(volume_id, on); return { ok: true, state: on }
      },
      'meshes.focus': ({ mesh }) => {
        if (!open()) return noSession
        const all = cmd.current.tsdfMeshes
        if (!all.length) return { ok: false, reason: 'nothing_to_do' }
        const found = all.length === 1 ? { item: all[0] } : findByName(all, mesh, m => [m.folder, m.label])
        if ('ambiguous' in found && found.ambiguous) return { ok: false, reason: 'ambiguous', detail: found.ambiguous.map(m => m.label || m.folder).join(', ') }
        if (!found.item) return { ok: false, reason: 'not_found', detail: mesh }
        return viewportRef.current?.flyToObject('tsdf', found.item.folder) ? { ok: true, detail: found.item.label || found.item.folder } : { ok: false, reason: 'unavailable' }
      },
      'physics.set_ball': ({ diameter_cm, bounce }) => {
        if (!open()) return noSession
        const d = diameter_cm != null ? clamp(diameter_cm, 2, 100) : cmd.current.physicsDiameterCm
        const b = bounce != null ? clamp(bounce, 0, 1) : cmd.current.physicsBounce
        setPhysicsDiameterCm(d); setPhysicsBounce(b); setPhysicsOpen(true)
        return { ok: true, detail: `${Math.round(d)} cm, ${Math.round(b * 100)} %` }
      },
      'physics.toggle_placing': ({ on }) => { if (!open()) return noSession; setPhysicsOpen(true); setPhysicsPlacing(on); return { ok: true, state: on } },
      'physics.drop': () => {
        if (!open()) return noSession
        setPhysicsOpen(true); viewportRef.current?.physicsDrop(cmd.current.physicsDiameterCm / 100, cmd.current.physicsBounce); return done
      },
      'physics.clear': () => { if (!open()) return noSession; viewportRef.current?.physicsClear(); return done },
    }
    // the window each area's commands live in: opened first when one of them is asked for
    const withSession = (openIt: () => void) => () => { if (!open()) return false; openIt() }
    const unOpeners = registerOpeners({
      bim: withSession(() => cmd.current.layout.setLeftTab('bim')),
      evaluation: () => cmd.current.layout.openDock('evaluation'),
      team: () => cmd.current.layout.setLeftTab('team'),
      export: withSession(() => { const sid = cmd.current.activeSession; if (sid) openDownload(sid, 'export') }),
      tickets: withSession(() => cmd.current.layout.setLeftTab('tickets')),
      // (the Fuse window of the open session; the Segmentation manager is opened by its own
      // command, on a confirmation: it loads SAM3 on the card)
      scans: withSession(() => cmd.current.openFuse(open()!)),
      admin: () => { if (!cmd.current.isAdmin) return false; setAdminOpen(true) },
      reports: () => { if (!comparable().ok) return false; setActivePanel('analysis') },
      calibration: withSession(() => setCalibrationOpen(true)),
    })
    const unCommands = registerCommands(executors)
    return () => { unCommands(); unOpeners() }
  // (every value is read through `cmd`; the setters are stable)
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // ── Menus (File / View / Tools / Help) — the same actions as before ──
  const menus: HeaderMenu[] = [
    { id: 'file', label: t('menu.file'), entries: [
      { id: 'settings', label: t('menu.settings'), icon: <Settings aria-hidden />, shortcut: 'Mod+,', onSelect: () => setSettingsOpen(true) },
    ] },
    { id: 'view', label: t('menu.view'), entries: [
      { id: 'panel', label: layout.state.leftTab ? t('menu.hidePanel') : t('menu.showPanel'), icon: layout.state.leftTab ? <PanelLeftClose aria-hidden /> : <PanelLeftOpen aria-hidden />, shortcut: 'Mod+B', onSelect: () => layout.setLeftTab(layout.state.leftTab ? null : 'sessions') },
      { id: 'inspector', label: layout.state.inspectorOpen ? t('menu.hideInspector') : t('menu.showInspector'), icon: <Sparkles aria-hidden />, shortcut: 'Mod+J', onSelect: layout.toggleInspector },
      { type: 'separator', id: 's1' },
      { id: 'reset', label: t('menu.resetCamera'), icon: <Home aria-hidden />, shortcut: 'Home', disabled: !hasSession, onSelect: () => viewportRef.current?.resetCamera() },
      { id: 'fullscreen', label: t('toolbar.fullscreen'), icon: <Maximize aria-hidden />, shortcut: 'F11', onSelect: toggleFullscreen },
      { id: 'shadows', label: t('menu.shadows'), icon: <Sun aria-hidden />, checked: shadowsOn, onSelect: () => setShadowsOn(v => !v) },
      { id: 'cubes', label: t('menu.cubes'), icon: <Package aria-hidden />, checked: cubesOn, onSelect: () => setCubesOn(v => !v) },
      { type: 'separator', id: 's2' },
      { id: 'console', label: t('dock.console'), icon: <Monitor aria-hidden />, shortcut: 'Mod+`', checked: consoleOpen, onSelect: () => setConsoleOpen(!consoleOpen) },
      { id: 'jobs', label: t('dock.jobs'), icon: <ListTodo aria-hidden />, checked: layout.state.dockOpen && layout.state.dockTab === 'jobs', onSelect: () => layout.openDock('jobs') },
      { type: 'separator', id: 's3' },
      { id: 'axes', label: t('menu.axes'), icon: <Axis3D aria-hidden />, checked: showAxes, onSelect: () => setShowAxes(v => !v) },
      { id: 'grid', label: t('menu.grid'), icon: <Grid3X3 aria-hidden />, checked: showGrid, onSelect: () => setShowGrid(v => !v) },
      { id: 'sceneLook', label: t('menu.sceneLook'), icon: <Palette aria-hidden />, disabled: !hasSession, onSelect: () => setSceneLookOpen(true) },
      { id: 'density', label: t('settings.density'), icon: <SlidersHorizontal aria-hidden />, hint: t(`settings.${layout.state.density}`), onSelect: () => setSettingsOpen(true) },
    ] },
    { id: 'tools', label: t('menu.tools'), disabled: !hasSession, entries: [
      { id: 'navigate', label: t('toolbar.navigate'), icon: <RotateCcw aria-hidden />, shortcut: 'V', checked: activeTool === 'navigate', onSelect: () => setActiveTool('navigate') },
      { id: 'resetview', label: t('toolbar.resetView'), icon: <Home aria-hidden />, shortcut: 'Home', onSelect: () => viewportRef.current?.resetCamera() },
      { type: 'separator', id: 's1' },
      { id: 'distance', label: t('toolbar.measureDistance'), icon: <Ruler aria-hidden />, shortcut: 'M', checked: activeTool === 'measure-distance', onSelect: () => setActiveTool('measure-distance') },
      { id: 'angle', label: t('toolbar.measureAngle'), icon: <TriangleRight aria-hidden />, shortcut: 'A', checked: activeTool === 'measure-angle', onSelect: () => setActiveTool('measure-angle') },
      { id: 'clearm', label: t('toolbar.clearMeasurements'), icon: <Trash2 aria-hidden />, onSelect: () => viewportRef.current?.clearMeasurements() },
      { id: 'commonpoints', label: t('commonPoints.menu'), icon: <Waypoints aria-hidden />, disabled: !activeSession || otherScans.length === 0, checked: commonOpen, onSelect: () => setCommonOpen(v => !v) },
      { type: 'separator', id: 's2' },
      { id: 'brush', label: t('toolbar.brush'), icon: <Brush aria-hidden />, checked: activeTool === 'erase', onSelect: () => setActiveTool(activeTool === 'erase' ? 'navigate' : 'erase') },
      { id: 'undobrush', label: t('brush.undo'), icon: <Undo2 aria-hidden />, onSelect: undoBrush },
      { id: 'align', label: t('toolbar.alignCloud'), icon: <Move aria-hidden />, shortcut: 'G', disabled: sabanaVisible, checked: activeTool === 'align', onSelect: () => setActiveTool(activeTool === 'align' ? 'navigate' : 'align') },
      { id: 'addobj', label: t('toolbar.addObject'), icon: <Package aria-hidden />, onSelect: openObjectLibrary },
      { id: 'physics', label: t('physics.title'), icon: <Circle aria-hidden />, checked: physicsOpen, onSelect: () => setPhysicsOpen(v => !v) },
      { type: 'separator', id: 's3' },
      { id: 'section', label: t('toolbar.sectionBox'), icon: <Scissors aria-hidden />, shortcut: 'X', checked: activeTool === 'section-box', onSelect: () => setActiveTool('section-box') },
      { id: 'resetsection', label: t('toolbar.resetSection'), icon: <Unlock aria-hidden />, onSelect: () => { viewportRef.current?.resetSectionBox(); setActiveTool('navigate') } },
      { type: 'separator', id: 's4' },
      { id: 'segmentation', label: t('instances.segmentation'), icon: <Crosshair aria-hidden />, onSelect: () => activeSession && openSegmentationManager(activeSession) },
      { id: 'autosegment', label: t('instances.autosegment'), icon: <Wand2 aria-hidden />, disabled: !activeSession, onSelect: openAutosegment },
      { id: 'fuse', label: t('sessions.fuse'), icon: <Layers aria-hidden />, disabled: projectScans.filter(sc => sc.kind !== 'fused').length < 2, onSelect: () => activeSession && openFuse(activeSession) },
      ...(hasCameraPoses ? [{ id: 'poses', label: t('menu.cameraPoses'), icon: <Camera aria-hidden />, checked: showCameraPoses, onSelect: () => setShowCameraPoses(v => !v) } as MenuEntry] : []),
    ] },
    { id: 'help', label: t('menu.help'), entries: [
      { id: 'palette', label: t('palette.title'), icon: <Search aria-hidden />, shortcut: 'Mod+K', onSelect: () => setPaletteOpen(true) },
      { id: 'docs', label: t('menu.documentation'), icon: <BookOpen aria-hidden />, disabled: true, onSelect: () => {} },
      { id: 'shortcuts', label: t('menu.shortcuts'), icon: <Keyboard aria-hidden />, shortcut: 'Mod+/', disabled: true, onSelect: () => {} },
      { type: 'separator', id: 's1' },
      { id: 'about', label: t('menu.about'), icon: <Info aria-hidden />, disabled: true, onSelect: () => {} },
    ] },
  ]

  const userEntries: MenuEntry[] = [
    { type: 'header', id: 'who', label: `${user?.full_name || user?.username || ''} — ${t(`role.${user?.role || 'viewer'}`)}` },
    { type: 'separator', id: 's0' },
    ...(user?.role === 'admin' ? [{ id: 'admin', label: t('menu.userManagement'), icon: <Users aria-hidden />, onSelect: () => setAdminOpen(true) } as MenuEntry] : []),
    { id: 'settings', label: t('menu.settings'), icon: <Settings aria-hidden />, onSelect: () => setSettingsOpen(true) },
    { type: 'separator', id: 's1' },
    // (USER 2026-11-19: "en File esta la opcion disconnects, debe estar en las opciones del usuario … arriba de sign out")
    connected
      ? { id: 'disconnect', label: t('menu.disconnect'), icon: <ArrowUpFromLine aria-hidden />, onSelect: () => disconnect(false) }
      : { id: 'connect', label: t('menu.connect'), icon: <Plug aria-hidden />, onSelect: connectToServer },
    { id: 'logout', label: t('menu.logout'), icon: <LogOut aria-hidden />, onSelect: () => disconnect(true) },
  ]

  // ── Command palette: menus + navigation (§5) ──
  const commands: Command[] = [
    ...menus.flatMap(m => m.entries.filter((e): e is Extract<MenuEntry, { onSelect: () => void }> => !e.type || e.type === 'item')
      .map(e => ({ id: `${m.id}.${e.id}`, label: typeof e.label === 'string' ? e.label : e.id, group: m.label, icon: e.icon, shortcut: e.shortcut, disabled: e.disabled || m.disabled, run: e.onSelect }))),
    ...sessions.map(s => ({ id: `session:${s.id}`, label: s.name, group: t('sessions.title'), icon: <FolderOpen aria-hidden />, keywords: t('sessions.load'), disabled: !s.hasCloud, hint: s.id === activeSession ? t('sessions.loaded') : undefined, run: () => handleSessionLoad(s.id) })),
    ...segments.map(seg => ({ id: `segment:${seg.key}`, label: seg.label, group: t('instances.title'), icon: <Tag aria-hidden />, hint: fmt.integer(seg.totalPoints), run: () => { setSelectedSegmentId(seg.id); layout.setLeftTab('instances'); layout.openInspector('properties') } })),
    ...projectScans.map((sc: any) => ({ id: `scan:${sc.key}`, label: sc.kind === 'fused' ? sc.label : `${sc.date} ${sc.label}`, group: t('scans.title'), icon: <Layers aria-hidden />, run: () => activeSession && openScanFromTree(activeSession, sc) })),
    { id: 'nav.sessions', label: t('sessions.title'), group: t('palette.navigate'), icon: <FolderOpen aria-hidden />, run: () => layout.setLeftTab('sessions') },
    { id: 'nav.instances', label: t('instances.title'), group: t('palette.navigate'), icon: <Tag aria-hidden />, run: () => layout.setLeftTab('instances') },
    { id: 'nav.scans', label: t('scans.title'), group: t('palette.navigate'), icon: <Layers aria-hidden />, run: () => layout.setLeftTab('scans') },
    { id: 'nav.bim', label: t('bim.title'), group: t('palette.navigate'), icon: <Building2 aria-hidden />, run: () => layout.setLeftTab('bim') },
    { id: 'nav.team', label: t('team.title'), group: t('palette.navigate'), icon: <Users aria-hidden />, run: () => layout.setLeftTab('team') },
    { id: 'nav.assistant', label: t('assistant.title'), group: t('palette.navigate'), icon: <Sparkles aria-hidden />, run: () => layout.openInspector('assistant') },
    { id: 'nav.report', label: t('dock.report'), group: t('palette.navigate'), icon: <BarChart3 aria-hidden />, run: () => setActivePanel('analysis') },
    { id: 'nav.evaluation', label: t('dock.evaluation'), group: t('palette.navigate'), icon: <FlaskConical aria-hidden />, run: () => layout.openDock('evaluation') },
    { id: 'nav.timeline', label: t('dock.timeline'), group: t('palette.navigate'), icon: <Clock aria-hidden />, run: () => layout.openDock('timeline') },
  ]

  const activityItems: ActivityItem[] = [
    { id: 'sessions', icon: <FolderOpen aria-hidden />, label: t('sessions.title'), shortcut: 'Mod+B', badge: sessions.length || undefined, active: layout.state.leftTab === 'sessions', onClick: () => layout.toggleLeftTab('sessions') },
    { id: 'instances', icon: <Tag aria-hidden />, label: t('instances.title'), badge: segments.length || undefined, active: layout.state.leftTab === 'instances', disabled: !hasSession, onClick: () => layout.toggleLeftTab('instances') },
    { id: 'tickets', icon: <Flag aria-hidden />, label: t('tickets.title'), badge: ticketCounts?.open || undefined, active: layout.state.leftTab === 'tickets', disabled: !hasSession, onClick: () => layout.toggleLeftTab('tickets') },
    { id: 'scans', icon: <Layers aria-hidden />, label: t('scans.title'), badge: projectScans.length || undefined, active: layout.state.leftTab === 'scans', disabled: !hasSession, onClick: () => layout.toggleLeftTab('scans') },
    { id: 'bim', icon: <Building2 aria-hidden />, label: t('bim.title'), badge: (bimAvailable.length || bimModels.length) || undefined, active: layout.state.leftTab === 'bim', disabled: !hasSession, onClick: () => layout.toggleLeftTab('bim') },
    // (USER 2026-11-19: "al panel izquiero le vamos a agregar dos campos mas, uno es de docuemntacion … es un arbol
    //  completo, pero por el momento vacio, y otro campo mas que es el gantt")
    { id: 'docs', icon: <FileText aria-hidden />, label: t('docs.title'), active: layout.state.leftTab === 'docs', disabled: !hasSession, onClick: () => layout.toggleLeftTab('docs') },
    { id: 'gantt', icon: <ChartNoAxesGantt aria-hidden />, label: t('gantt.title'), active: layout.state.leftTab === 'gantt', disabled: !hasSession, onClick: () => layout.toggleLeftTab('gantt') },
    // (USER 2026-11-24: "en el panel izquierdo debe haber una opción con icono de mundo") — every work, with or
    //  without a session open
    { id: 'globe', icon: <Earth aria-hidden />, label: t('globe.title'), active: globeListOpen, onClick: () => layout.toggleLeftTab('globe') },
  ]
  // HOW MANY TASKS ARE RUNNING OR QUEUED (USER 2026-11-19: "en el icono de consola deberia figurar el numero de
  // tareas que se estan ejecutando o en cola"): every pipeline job — each scan's, running or waiting its turn —,
  // every server task (an export, a comparison, a fusion…) and every video being extracted
  const pipelineQueue = Object.entries(pipelineJobs).flatMap(([sid, g]) => {
    const scans = Object.entries(g.scans ?? {})
    return scans.length ? scans.map(([scan, s]) => ({ session: sid, scan: scan as string | undefined, status: s.status, position: s.queue_position }))
      : [{ session: sid, scan: g.scan_key, status: g.status, position: g.queue_position }]
  })
  const jobCount = pipelineQueue.length + activeTasks.length + Object.keys(extractingSessions).length + uploadsLive
  const activityBottom: ActivityItem[] = [
    { id: 'team', icon: <Users aria-hidden />, label: t('team.title'), active: layout.state.leftTab === 'team', onClick: () => layout.toggleLeftTab('team') },
    { id: 'console', icon: <Monitor aria-hidden />, label: t('dock.console'), shortcut: 'Mod+`', badge: jobCount || undefined, active: consoleOpen, onClick: () => setConsoleOpen(!consoleOpen) },
    { id: 'settings', icon: <Settings aria-hidden />, label: t('menu.settings'), onClick: () => setSettingsOpen(true) },
  ]

  const activeScanRow = projectScans.find((s: any) => s.key === activeScanTab)
  const pipelineActiveHere = !!(pipelineRunning && pipelineRunning.status === 'running' && pipelineRunning.session_id === activeSession)
  // USER 2026-11-05 (observatorio: "no muestra nada ni barra de herramientas ni nube" while the mask projection ran):
  // the cloud on disk is shown during any job that does not rebuild it — only a pending reconstruction / cloud stage
  // keeps the viewer from loading it
  const cloudRebuildingHere = pipelineActiveHere && (pipelineRunning?.stages || []).some(
    s => s.enabled && (s.id === 'reconstruction' || s.id === 'cloudcompy') && s.status !== 'done')
  // A cloud on screen is never covered: progress rides as a banner instead.
  const viewerHasCloud = pointCount > 0 || cloudEverShown
  // nor is a session that already PUBLISHED one (USER 2026-11-02: "ese panel debe ocultarse si ya hay épocas
  // publicadas, no puede quedar sobre la época"): a reload whose octree fetch was aborted mid-pipeline left
  // station's epoch 4 under the "Building the point cloud" splash for the whole GenRecon stage
  // epoch 0 is no proof of a cloud: after a Replace the session reports epoch 0 with output/ empty, and the
  // "!= null" test hid the progress panel for the whole reconstruction (USER 2026-11-08: "tiene que aparecer ahí")
  const sessionHasPublishedCloud = !!sessions.find(s => s.id === activeSession)?.hasCloud || (certifyState?.epoch ?? 0) > 0
  const loadingOverlay = sessionLoading && !pipelineActiveHere && !viewerHasCloud
  const pipelineStages: ProgressStage[] = (pipelineRunning?.stages || []).filter(s => s.enabled).map(s => ({ id: s.id, label: s.label, status: s.status, pct: s.pct, detail: s.message }))
  const currentStage = pipelineRunning?.stages[pipelineRunning.current_stage_idx]
  const epoch: number | null = certifyState?.epoch ?? null
  // how many OTHER epochs the session can be shown in — not a pending
  // verdict (USER 2026-09-16: nothing waits for approval any more)
  const storedEpochs: number = Math.max((certifyState?.epochs?.length ?? 0) - 1, 0)
  const selectedSegment = segments.find(s => s.id === selectedSegmentId) ?? null
  // the selected segment lights its OBB and shows H / W / D in the viewport (USER 2026-10-04)
  useEffect(() => { viewportRef.current?.setSelectedSegment(selectedSegment?.key ?? null) }, [selectedSegment?.key])
  // THE CALIBRATION'S STATE, BY THE SCAN'S NAME (USER 2026-11-13: "debe indicarse si la nube esta calibrada o no";
  // 2026-11-19, of the chip that said it in the viewer: "debe estar en realidad como un simbolo de exclamacion ese
  // triangulito amarillo sobre el nombre de la sesion … no hace falta cargar mas la pantalla"): a yellow triangle on
  // the scan's tab when it is not calibrated, a check when it is; what it says, and the calibration, on a click.
  const openCalibrationWindow = () => { setCalibrationDraft(null); setCalibrationOpen(true) }
  const calibrationMark = calibrationSummary ? (() => {
    const cs = calibrationSummary
    const title = [
      t(`calibration.state_${cs.state}`),
      cs.mode_used === 'axes' && cs.axes?.factors
        ? `X × ${fmt.number(cs.axes.factors.x, 4)} Y × ${fmt.number(cs.axes.factors.y, 4)} Z × ${fmt.number(cs.axes.factors.z, 4)}`
        : cs.scale_factor != null ? `× ${fmt.number(cs.scale_factor, 4)}` : '',
      cs.state === 'verified' && cs.verification?.worst_difference_m != null
        ? `${cs.verification.worst_difference_m >= 0 ? '+' : ''}${fmt.mm(cs.verification.worst_difference_m * 1000, 1)}` : '',
      t('calibration.open'),
    ].filter(Boolean).join(' · ')
    return (
      <span role="button" tabIndex={0} className={`stac-scantabs__cal stac-scantabs__cal--${cs.state}`} title={title} aria-label={title}
        onClick={e => { e.stopPropagation(); openCalibrationWindow() }}
        onKeyDown={e => { if (e.key === 'Enter') { e.stopPropagation(); openCalibrationWindow() } }}>
        {cs.state === 'uncalibrated' ? <TriangleAlert aria-hidden /> : <BadgeCheck aria-hidden />}
      </span>
    )
  })() : null
  const hasSabanaResult = !!sessions.find(s => s.id === activeSession)?.hasSabana
    && (!sabanaScan || !activeScanTab || sabanaScan === activeScanTab)

  // (a hook: before the early returns below — React counts hooks per render)
  // the Instances list's callbacks, stable (the list is memoized — see InstancesPanel)
  const instancesCb = useStableCallbacks({
    onFocusVolume: focusVolume,
    onToggleCube: (id: number, on: boolean) => {
                  setCubeVisible(prev => { const n = new Set(prev); if (on) n.add(id); else n.delete(id); return n })
                  viewportRef.current?.setCubeVisible(id, on)
                },
    onSetAllCubes: (on: boolean) => {
                  setCubeVisible(on ? new Set(cubes.map(c => c.id)) : new Set())
                  cubes.forEach(c => viewportRef.current?.setCubeVisible(c.id, on))
                },
    onFocusCube: (id: number) => viewportRef.current?.focusCube(id),
    onDeleteVolume: deleteVolume,
    onToggleObb: toggleObb,
    onTogglePlacedObb: togglePlacedObb,
    onToggleVolume: toggleVolume,
    onToggleVolumeObb: toggleVolumeObb,
    onSelectSegment: selectSegment,
    onSetAllVisible: (v: boolean, listed: ListedRows) => {
                  // every row the list shows (USER 2026-10-01): segments, Unsegmented, placed objects,
                  // generated objects, meshes
                  const keys = new Set(listed.segmentKeys)
                  setSegments(prev => prev.map(s => (keys.has(s.key) ? { ...s, visible: v } : s)))
                  segments.forEach(s => { if (keys.has(s.key)) { viewportRef.current?.toggleOBB(s.key, v && obbKeys.has(s.key)); viewportRef.current?.setSegmentVisibility(s.classId, v) } })
                  if (listed.unsegmented) { setUnsegmentedVisible(v); viewportRef.current?.setSegmentVisibility(0, v) }
                  listed.placedIds.forEach(id => viewportRef.current?.setSceneObjectVisible(id, v))
                  const tf = new Set(listed.tsdfFolders)
                  setTsdfMeshes(prev => prev.map(x => (tf.has(x.folder) ? { ...x, visible: v } : x)))
                  tsdfMeshes.forEach(m => { if (tf.has(m.folder)) viewportRef.current?.setTsdfVisibility(m.folder, v) })
                },
    onToggleSegment: (seg, vis) => { setSegments(prev => prev.map(s => (s.key === seg.key ? { ...s, visible: vis } : s))); viewportRef.current?.toggleOBB(seg.key, vis && obbKeys.has(seg.key)); viewportRef.current?.setSegmentVisibility(seg.classId, vis) },
    onRenameSegment: renameSegment,
    onDeleteSegment: deleteSegment,
    onToggleUnsegmented: v => { setUnsegmentedVisible(v); viewportRef.current?.setSegmentVisibility(0, v) },
    onFloorLevel: (iid: number) => { if (activeSession) applyFloorLevel(activeSession, 'explicit', iid) },
    onTogglePlaced: (id, v) => viewportRef.current?.setSceneObjectVisible(id, v),
    onRemovePlaced: id => viewportRef.current?.removeSceneObject(id),
    onToggleTsdf: (m, v) => { setTsdfMeshes(prev => prev.map(x => (x.folder === m.folder ? { ...x, visible: v } : x))); viewportRef.current?.setTsdfVisibility(m.folder, v) },
    onToggleTsdfWireframe: (m, on) => { setTsdfMeshes(prev => prev.map(x => (x.folder === m.folder ? { ...x, wireframe: on } : x))); viewportRef.current?.setMeshWireframe('tsdf', m.folder, on) },
    onDeleteTsdf: deleteTsdfMesh,
    onRenamePlaced: renamePlaced,
    onFocusItem: (kind, key, instanceId) => {
                  // the object's own bounds; a mesh not loaded yet → its instance's OBB
                  if (viewportRef.current?.flyToObject(kind, key)) return
                  const seg = instanceId != null ? segments.find(s => s.id === instanceId) : undefined
                  if (seg?.focus) viewportRef.current?.flyToPoint(seg.focus.center, seg.focus.radius)
                },
    onOpenSegmentation: () => { if (activeSession) openSegmentationManager(activeSession) },
    onOpenAutosegment: openAutosegment,
    onOpenGenrecon: () => { if (activeSession) setGenreconOpen(true) },
  })

  if (authLoading) {
    return (
      <div className="stac-login">
        <SplashOverlay title={t('app.name')} status={t('common.loading')} boot />
      </div>
    )
  }

  if (!user) return <LoginPage />


  return (
    <div
      className={`stac-app ${layout.state.leftTab ? '' : 'stac-app--left-closed'} ${layout.state.inspectorOpen ? '' : 'stac-app--inspector-closed'}`.trim()}
      style={{ '--left-w': `${layout.state.leftWidth}px`, '--inspector-w': `${layout.state.inspectorWidth}px`, '--dock-h': `${layout.state.dockHeight}px` } as React.CSSProperties}
    >
      <input ref={videoInputRef} type="file" className="stac-hidden"
        accept="video/mp4,video/x-msvideo,video/quicktime,video/x-matroska,.mp4,.avi,.mov,.mkv,.m4v"
        onChange={e => { const f = e.target.files?.[0]; if (f) handleVideoSelected(f) }} />
      <input ref={zipInputRef} type="file" className="stac-hidden" accept=".zip,application/zip,application/x-zip-compressed"
        onChange={e => { const f = e.target.files?.[0]; if (f) void handleSessionZipSelected(f) }} />

      <div className="stac-app__header">
        <AppHeader menus={menus} connected={connected}
          sessions={sessions.map(s => ({ id: s.id, name: s.name, loaded: s.id === activeSession, hasCloud: s.hasCloud, pipeline: pipelineJobs[s.id] }))}
          activeSession={activeSession} onSelectSession={handleSessionLoad}
          scans={projectScans.map((s: any) => ({ key: s.key, label: s.label, date: s.date, kind: s.kind || 'scan', isReference: !!s.is_reference }))}
          activeScan={activeScanTab} onSelectScan={key => { const sc = projectScans.find((s: any) => s.key === key); if (sc && activeSession) activateScan(activeSession, { key: sc.key, label: sc.label, date: sc.date, kind: sc.kind || 'scan' }) }}
          onOpenPalette={() => setPaletteOpen(true)} inspectorOpen={layout.state.inspectorOpen} onToggleInspector={layout.toggleInspector}
          vlmStatus={vlmStatus} userName={user.username} userEntries={userEntries} />
      </div>

      <div className="stac-app__activity">
        <ActivityBar items={activityItems} bottom={activityBottom} ariaLabel={t('layout.activityBar')} />
      </div>

      <div className="stac-app__left">
        {layout.state.leftTab && (
          <SidePanel>
            {layout.state.leftTab === 'sessions' && (
              <SessionsPanel placed={geoPlaced} onLocate={setLocating} filter={sessionFilter} onFilter={setSessionFilter} connected={connected} sessions={sessions} selectedSession={selectedSession} activeSession={activeSession}
                scansOf={sid => (sid === activeSession && projectScans.length ? projectScans : (allProjectScans[sid] || []))}
                activeScanKey={activeScanTab} pipelineJobs={pipelineJobs}
                extracting={extractingSessions} canManage={canManage}
                onConnect={connectToServer} onSelect={handleSessionSelect} onLoad={handleSessionLoad}
                onFlythrough={id => { if (activeSession !== id) handleSessionLoad(id); setFlythroughOpen(id) }}
                onReconstruct={handleReconstruct} onPickVideo={handlePickVideo} onOpenManager={openSegmentationManager}
                onUnload={handleUnload} onRename={renameSession} onDelete={deleteSession} onCreate={createSession}
                onDownloadZip={id => openDownload(id, 'session')} onPickZip={pickSessionZip} importing={sessionImport} onCancelImport={cancelSessionImport}
                onFuse={openFuse} onOpenScan={openScanFromTree} onSetReference={setReference} />
            )}
            {layout.state.leftTab === 'instances' && activeSession && (
              <InstancesPanel {...instancesCb} search={instanceSearch} onSearch={setInstanceSearch} cubes={cubes} cubeVisible={cubeVisible} volumes={userVolumes}   obbKeys={obbKeys}  placedObb={placedObb}  volumeHidden={volumeHidden} volumeObb={volumeObb}   segments={segments} unsegmentedVisible={unsegmentedVisible} unsegmentedCount={unsegmentedCount} absorbedCount={absorbedCount} floorLevel={floorLevel}
                placedObjects={placedObjects} tsdfMeshes={tsdfMeshes} selectedSegmentId={selectedSegmentId}
 />
            )}
            {layout.state.leftTab === 'scans' && (
              <ScansPanel sessionId={activeSession} scans={projectScans} activeScanKey={activeScanTab}
                onOpenScan={sc => activeSession && openScanFromTree(activeSession, sc)} onSetReference={sc => activeSession && setReference(activeSession, sc)} />
            )}
            {layout.state.leftTab === 'docs' && <DocumentationPanel />}
            {layout.state.leftTab === 'gantt' && <GanttPanel />}
            {globeListOpen && (
              <GlobePanel projects={geoProjects} loading={geoLoading} error={geoError} placing={locating} canEdit={!!token}
                onShow={showFromGlobeList} onRefresh={() => void refreshGeo()}
                onPlace={setLocating} onRemove={sid => void removePlace(sid)} />
            )}
            {layout.state.leftTab === 'tickets' && (
              <TicketsPanel sessionId={activeSession} scanKey={activeScanTab} tickets={tickets} counts={ticketCounts}
                userName={user?.username ?? null} canManage={canManage} selectedId={selectedTicket} hidden={hiddenTickets} loadError={ticketsError}
                onSelect={tk => { if (!tk.scan || !activeScanTab || tk.scan === activeScanTab) focusTicket(tk); else setSelectedTicket(tk.id) }}
                onSetHidden={(ids, hide) => setHiddenTickets(prev => { const next = new Set(prev); ids.forEach(id => { if (hide) next.add(id); else next.delete(id) }); return next })}
                onSetStatus={(tk, st) => { void setTicketStatus(tk, st) }} onDelete={tk => { void deleteTicket(tk) }} />
            )}
            {layout.state.leftTab === 'bim' && (
              <div className="stac-bimtab">
                <div className="stac-bimtab__switch">
                  <SegmentedControl<'model' | 'report'> ariaLabel={t('bim.title')} value={bimView} onChange={setBimView}
                    options={[{ value: 'model', label: t('bim.viewModel') }, { value: 'report', label: t('dock.report') }]} />
                </div>
                {bimView === 'report' ? (
                  activeSession && hasBim && segments.length > 0
                    ? <DeviationOverlay compact sessionId={activeSession} scanKey={activeScanTab} tolerance={deviationTolerance} onTolerance={setDeviationTolerance}
                        onRun={tol => { void runComparison(undefined, tol) }} running={sabanaLoading} report={deviationReport}
                        selectedInstanceId={selectedSegmentId}
                        onSelectInstance={id => { if (segments.some(sg => sg.id === id)) selectSegment(id, true) }} />
                    : <EmptyState compact icon={<BarChart3 aria-hidden />} title={t('report.emptyTitle')} description={t('report.emptyDesc')} />
                ) : (
                  <BIMNavigator models={bimModels} userRole={activeSession ? (user?.role || 'viewer') : 'viewer'}
                    available={bimAvailable.map(m => ({ name: m.name, loaded: bimModels.some(x => x.filename === m.name),
                      visible: !bimHidden.includes(m.name), loading: bimLoading.includes(m.name) }))}
                    onToggleModel={(name, on) => void toggleBimModel(name, on)}
                    onToggleVisibility={(names, v) => viewportRef.current?.toggleBIMVisibility(names, v)}
                    onSelectElement={names => viewportRef.current?.highlightBIMElement(names)}
                    onSetOpacity={(names, o) => viewportRef.current?.setBIMOpacity(names, o)}
                    onUploadIFC={file => startIfcUpload(file)}
                    uploads={uploads.filter(u => u.kind === 'ifc' && u.sessionId === activeSession)}
                    onCancelUpload={cancelUpload} onRetryUpload={retryUpload} onDismissUpload={dismissUpload}
                    onDeleteIFC={deleteIfc} />
                )}
              </div>
            )}
            {layout.state.leftTab === 'team' && <TeamPanel onCallUser={(userId, username) => setCallTarget({ userId, username })} />}
          </SidePanel>
        )}
      </div>

      <main className="stac-app__main">
        {activeSession && scanTabs.length > 0 && (
          <Tabs<string> className="stac-main__tabs" variant="chrome" size="sm" ariaLabel={t('scans.openTabs')}
            items={scanTabs.map(tab => {
              const sc = projectScans.find((s: any) => s.key === tab.key)
              return {
                id: tab.key, closable: true, title: `${tab.date} ${tab.label}${sc?.is_reference ? ` (${t('header.reference')})` : ''}`,
                icon: <>{sc?.is_reference ? <Star className="stac-scantabs__ref" aria-hidden /> : tab.kind === 'fused' ? <Layers aria-hidden /> : null}
                  {tab.key === activeScanTab ? calibrationMark : null}</>,
                label: tab.kind === 'fused' ? tab.label : `${tab.date} ${tab.label}`,
              }
            })}
            value={activeScanTab} onChange={key => { const tab = scanTabs.find(x => x.key === key); if (tab && tab.key !== activeScanTab) activateScan(activeSession, tab) }} onClose={closeScanTab} />
        )}

        {/* (no browser menu anywhere over the viewer — its own menus are the only ones: a right click on a ticket's
            pin, a button drawn over the canvas, opened the browser's. USER 2026-11-19: "no debe aparecer nada") */}
        <div className={`stac-main__viewport ${loadingOverlay ? 'stac-main__viewport--hidden' : ''} ${flythroughOpen ? 'stac-main__viewport--flythrough' : ''}`.trim()}
          onContextMenu={e => e.preventDefault()}>
          {globeOn && (
            // THE GLOBE over the viewer while its section is the current one, its list shown or hidden; the viewer
            // underneath keeps its state
            <Suspense fallback={<div className="stac-globe-fallback">{t('globe.loading')}</div>}>
              <MapView projects={geoProjects} focus={globeFocus} />
            </Suspense>
          )}
          {locating && (
            // THE LOCATION OF A WORK (features/globe/LocationDialog — its map is the globe's, loaded when first opened)
            <Suspense fallback={null}>
              <LocationDialog sessionId={locating} token={token} onClose={() => setLocating(null)}
                onSaved={() => void onLocated(locating)} />
            </Suspense>
          )}
          <Viewport
            ref={viewportRef}
            openScanKey={openScanKey}
            pointSize={pointSize}
            pointBudget={pointBudget}
            confidenceThreshold={sabanaVisible ? 0.0 : confidenceThreshold}
            activeSession={activeSession}
            activeTool={activeTool}
            eraseRadius={eraseRadius}
            eraseShape={eraseShape}
            eraseYawDeg={eraseYawDeg}
            onEraseRadiusChange={setEraseRadius}
            onEraseMarksChanged={setEraseMarks}
            onEraseBoxSelected={setEraseBoxSel}
            showAxes={showAxes}
            showGrid={showGrid}
            sceneLook={sceneLook}
            pipelineRunning={cloudRebuildingHere}
            onPointCount={n => { setPointCount(n); if (n > 0) { lastCloudLoadAtRef.current = Date.now(); setCloudEverShown(true) } }}
            onFps={setFps}
            onStatusMessage={setStatusMessage}
            onSegments={list => { setSegments(list); refreshUnsegmentedCount(activeSession) }}
            onEraseLedger={() => reloadSegments(activeSession)}
            onTsdfReady={(sid, stage) => { refreshTsdfMeshList(sid, stage === 'session-open') }}
            onSceneObjectsChanged={setPlacedObjects}
            onSceneObjectSelected={id => { setSceneObjSel(id); setAlignTarget(''); setAlignTargets(id != null ? (viewportRef.current?.getSceneAlignTargets() || []) : []) }}
            onPipelineProgress={handlePipelineProgress}
            onVolumeChanged={async params => {
              if (!activeSession) return
              try {
                await fetch('/api/scene/volumes/update', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: activeSession, ...params }) })
                const er = await fetch('/api/scene/volumes/evaluate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: activeSession, volume_id: params.volume_id }) })
                const ed = await er.json()
                const occ = 1 - (typeof ed.free_fraction === 'number' ? ed.free_fraction : 1)
                viewportRef.current?.setVolumeStatus(params.volume_id, occ < 0.02 ? 'free' : occ < 0.12 ? 'touching' : 'colliding')
              } catch { /* non-fatal: the volume keeps its last colour */ }
            }}
            onVolumeDeleted={async volumeId => {
              if (!activeSession) return
              try { await fetch('/api/scene/volumes/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ session_id: activeSession, volume_id: volumeId }) }) } catch { /* ignore */ }
            }}
            onHasConfidence={setHasConfidence}
            onBimAvailable={onBimAvailable}   /* the project's IFC models, loaded in the background once the cloud is on screen, unticked (USER 2026-11-25); the grid and the axes stay as the user has them (USER 2026-11-19) */
            onBimCleared={() => { bimPending.current.clear(); setBimModels([]) }}
            onSabanaLoaded={nPts => { setSabanaLoading(false); setSessionLoading(null); setStatusMessage(t('deviation.loadedPoints', { n: fmt.integer(nPts ?? 0) })) }}
            showCameraPoses={showCameraPoses && !sabanaVisible}
            onCubes={setCubes}
            onHasCameraPoses={setHasCameraPoses}
            onCursor={setCursor}
            onReadouts={setReadouts}
            onDistanceMeasured={m => {
              // armed from the Calibration button: the distance just measured IS the calibration's draft
              if (calibratingRef.current !== 'distance') return
              setCalibrationDraft({ kind: 'distance', readoutId: m.id, a: m.a, b: m.b, metres: m.metres })
              setCalibrationOpen(true); setCalibrating(null); setActiveTool('navigate')
            }}
            onPlaneMeasured={pl => {
              // a plane is only ever marked for a calibration: the window opens with it as its draft
              setCalibrationDraft({ kind: 'plane', readoutId: pl.id, points: pl.points })
              setCalibrationOpen(true); setCalibrating(null); setActiveTool('navigate')
            }}
            tickets={commonPins.length ? [...ticketPins, ...commonPins] : ticketPins}
            onPointContext={(p, cls, at) => {
              // the object's menu: only on a point of THE SELECTED object
              if (!selectedSegment || cls == null || selectedSegment.classId !== cls) return false
              setObjectMenu({ x: at.x, y: at.y, point: [p.x, p.y, p.z], segmentId: selectedSegment.id })
              return true
            }}
            onPointPicked={(p, cls) => {
              // a click the user was asked for: a ticket being marked, or a common point
              if (ticketDraftRef.current) { void placeTicket(p, cls); return true }
              if (commonPlacingRef.current) { void placeCommonPoint(p); return true }
              return false
            }}
            onSegmentPicked={cls => {
              // a point of an object: select it (OBB + dimensions) and travel to it; a click on
              // nothing or on unsegmented points deselects (USER 2026-10-09)
              const seg = segments.find(s => s.classId === cls)
              if (seg) selectSegment(seg.id, true); else selectSegment(null)
            }}
            onViewScale={setMetersPerPixel}
          />

          {/* THE TOOLBAR IS ALWAYS THERE (USER 2026-11-18: "la barra debe estar siempre ahi"): never hidden by a
              load in course, a server task (a BIM comparison) or the deviation sheet */}
          {hasSession && (
            <FloatingToolbar
              activeTool={activeTool} onTool={setActiveTool} onResetCamera={() => viewportRef.current?.resetCamera()}
              onClearMeasurements={() => viewportRef.current?.clearMeasurements()} onAddObject={openObjectLibrary}
              calibrating={calibrating}
              onCalibration={kind => {
                if (kind === 'list') { setCalibrationDraft(null); setCalibrationOpen(true); return }
                setCalibrating(kind)
                setActiveTool(kind === 'distance' ? 'measure-distance' : 'measure-plane')
                setStatusMessage(tt(kind === 'distance' ? 'calibration.measureStatus' : 'calibration.planeStatus'))
              }}
              onResetSection={() => viewportRef.current?.resetSectionBox()} sabanaVisible={sabanaVisible}
              brush={{
                shape: eraseShape, onShape: setEraseShape, radiusM: eraseRadius, onRadiusM: setEraseRadius, yawDeg: eraseYawDeg, onYawDeg: setEraseYawDeg,
                hasConfidence, confThr: eraseConfThr, confArmed: eraseConfArmed,
                onConfThr: v => { setEraseConfThr(v); setEraseConfArmed(true); viewportRef.current?.setConfHighlight(v) },
                onApplyConf: async () => { await viewportRef.current?.applyConfidenceFilter(eraseConfThr, segments.filter(s => s.visible).map(s => s.id), unsegmentedVisible); setEraseConfArmed(false) },
                onCancelConf: () => { setEraseConfArmed(false); viewportRef.current?.setConfHighlight(null) },
                boxSelected: eraseBoxSel, onBoxMode: m => viewportRef.current?.setEraseBoxMode(m), onRemoveBox: () => viewportRef.current?.removeSelectedEraseBox(),
                marks: eraseMarks, onErase: () => viewportRef.current?.commitErase(null, undefined, segments.filter(s => s.visible).map(s => s.id)),
                targets: segments.map(s => ({ id: s.id, label: s.label })), target: eraseTarget, onTarget: setEraseTarget,
                onAssign: () => {
                  const visibles = segments.filter(s => s.visible).map(s => s.id)
                  if (eraseTarget === 'new') {
                    const name = window.prompt(t('brush.newSegmentPrompt'))
                    if (!name || !name.trim()) return
                    viewportRef.current?.commitErase(null, name.trim(), visibles, unsegmentedVisible)
                  } else viewportRef.current?.commitErase(Number(eraseTarget), undefined, visibles, unsegmentedVisible)
                  setEraseTarget('')
                },
                onClearMarks: () => viewportRef.current?.clearEraseMarks(), onUndo: undoBrush,
                onMerge: async (target, sources) => { await mergeSegments(target, sources) },
              }}
              display={{ pointSize, onPointSize: setPointSize, light: lightIntensity, onLight: setLightIntensity, pointOpacity, onPointOpacity: setPointOpacity, budgetM: pointBudget / 1_000_000, onBudgetM: v => setPointBudget(v * 1_000_000), hasConfidence, confidence: confidenceThreshold, onConfidence: setConfidenceThreshold }}
              view={{ hasCameraPoses, showCameraPoses, onToggleCameraPoses: () => setShowCameraPoses(v => !v), showGrid, onToggleGrid: () => setShowGrid(v => !v), showAxes, onToggleAxes: () => setShowAxes(v => !v), onFullscreen: toggleFullscreen }}
              compare={{
                available: hasBim && segments.length > 0, loading: sabanaLoading, hasResult: hasSabanaResult, showing: sabanaVisible,
                onRun: handleGenerateComparison, onToggle: handleToggleSabana,
                chip: sabanaMetrics ? t('deviation.elementsChip', { n: sabanaMetrics.elements?.filter((e: any) => e.status === 'evaluated').length || 0, total: sabanaMetrics.summary?.total_elements || 0 }) : undefined,
              }}
              placed={sceneObjSel != null ? {
                name: placedObjects.find(o => o.id === sceneObjSel)?.name || t('placed.fallbackName', { id: sceneObjSel }),
                onMode: m => viewportRef.current?.setSceneObjectMode(m), onAlign: (op, target) => viewportRef.current?.alignSceneObject(op, target),
                targets: alignTargets, target: alignTarget, onTarget: setAlignTarget, onRemove: () => viewportRef.current?.removeSelectedSceneObject(),
              } : null}
            />
          )}

          {hasSession && !sessionLoading && physicsOpen && (
            <PhysicsPanel diameterCm={physicsDiameterCm} onDiameterCm={setPhysicsDiameterCm} bounce={physicsBounce} onBounce={setPhysicsBounce} count={physicsCount}
              placing={physicsPlacing} onPlace={() => setPhysicsPlacing(v => !v)}
              onDrop={() => viewportRef.current?.physicsDrop(physicsDiameterCm / 100, physicsBounce)}
              onClear={() => viewportRef.current?.physicsClear()}
              onClose={() => { setPhysicsOpen(false); setPhysicsPlacing(false); viewportRef.current?.physicsClear() }} />
          )}

          {hasSession && !sessionLoading && (
            <ViewportHud onView={preset => viewportRef.current?.setStandardView(preset)} metersPerPixel={metersPerPixel}
              gridLabel={showGrid ? t('view.gridCell', { cell: gridLength(sceneLook.grid.cellM, fmt.number), major: gridLength(sceneLook.grid.cellM * sceneLook.grid.majorEvery, fmt.number) }) : null}
              getQuaternion={() => viewportRef.current?.getCameraQuaternion() ?? null}
              onOrient={dir => viewportRef.current?.orientView(dir)}
              onOrbit={(a, e) => viewportRef.current?.orbitBy(a, e)}
              onHome={() => viewportRef.current?.resetCamera()}
              colorMode={sabanaVisible ? 'deviation' : 'rgb'}
              deviationRange={sabanaVisible && sabanaMetrics ? { maxMm: (sabanaMetrics.tolerance_mm || 50) * 2, toleranceMm: sabanaMetrics.tolerance_mm || 50 } : null}
              showEdges={false} readouts={readouts}
              onCalibrate={id => { const d = viewportRef.current?.getDistance(id); if (d) { setCalibrationDraft({ kind: 'distance', readoutId: id, ...d }); setCalibrationOpen(true) } }}
              onOpenCalibration={() => { setCalibrationDraft(null); setCalibrationOpen(true) }}
              onOpenTicket={id => { if (id.startsWith('cp:')) setCommonOpen(true); else setSelectedTicket(id) }}
              banner={pipelineActiveHere && (viewerHasCloud || sessionHasPublishedCloud) && currentStage ? (
                <Banner glass compact tone="brand" title={t('pipeline.runningBanner', { stage: currentStage.label })} action={<Button size="sm" variant="ghost" onClick={handlePipelineCancel}>{t('common.cancel')}</Button>}>
                  {currentStage.message} {fmt.percent(currentStage.pct / 100)}
                </Banner>
              ) : undefined} />
          )}

          {flythroughOpen && <SyncPlayer sessionId={flythroughOpen} viewportRef={viewportRef} onClose={() => setFlythroughOpen(null)} />}

          {loadingOverlay && <SplashOverlay title={t('splash.loadingSession')} status={sessionLoading || undefined} />}
          {pipelineActiveHere && !viewerHasCloud && !sessionHasPublishedCloud && (
            <SplashOverlay title={t('splash.building')} status={currentStage ? `${currentStage.label}: ${currentStage.message}` : t('splash.initializing')} stages={pipelineStages} />
          )}
          {!hasSession && !sessionLoading && <WelcomeScreen connected={connected} sessionCount={sessions.length} onConnect={connectToServer} />}
        </div>

        {layout.state.dockOpen && (
          <div className="stac-main__dock">
            <BottomDock
              tabs={[
                { id: 'console', label: t('dock.console'), icon: <Terminal aria-hidden /> },
                { id: 'jobs', label: t('dock.jobs'), icon: <ListTodo aria-hidden />, badge: jobCount || undefined },
                { id: 'timeline', label: t('dock.timeline'), icon: <Clock aria-hidden /> },
                { id: 'evaluation', label: t('dock.evaluation'), icon: <FlaskConical aria-hidden /> },
              ]}
              panels={{
                console: <ConsolePanel logs={consoleLogs} />,
                jobs: <JobsPanel pipeline={pipelineRunning ? { session_id: pipelineRunning.session_id, status: pipelineRunning.status, stages: pipelineStages } : null} onCancelPipeline={handlePipelineCancel}
                  queue={pipelineQueue.filter(q => !(pipelineRunning && q.status === 'running' && q.session === pipelineRunning.session_id))}
                  resume={resumeBusy ? resumeProgress : null} extracting={extractingSessions} tasks={activeTasks} onCancelExport={cancelExport}
                  uploads={uploads} onCancelUpload={cancelUpload} onRetryUpload={retryUpload} onDismissUpload={dismissUpload} />,
                timeline: <ScansPanel variant="timeline" sessionId={activeSession} scans={projectScans} activeScanKey={activeScanTab}
                  onOpenScan={sc => activeSession && openScanFromTree(activeSession, sc)} onSetReference={sc => activeSession && setReference(activeSession, sc)} />,
                evaluation: <EvaluationPanel />,
              }} />
          </div>
        )}
      </main>

      <div className="stac-app__inspector">
        {layout.state.inspectorOpen && (
          <Inspector
            tabs={[
              { id: 'properties', label: t('inspector.properties') },
              { id: 'assistant', label: t('assistant.title') },
            ]}
            panels={{
              properties: <PropertiesPanel sessionId={activeSession} scanLabel={activeScanRow ? `${activeScanRow.date} ${activeScanRow.label}` : null} isReference={!!activeScanRow?.is_reference}
                pointCount={pointCount} fps={fps} epoch={epoch} storedEpochs={storedEpochs} segments={segments} selected={selectedSegment} unsegmentedCount={unsegmentedCount} bimCount={bimModels.length} hasSabana={hasSabanaResult} />,
              assistant: <AssistantPanel sessionId={activeSession} scanKey={activeScanTab} viewport={viewportRef} userKey={user?.username ?? null} getUiState={getUiState} onVlmStatus={setVlmStatus} onFocusObjects={focusSegments} onVolumesChanged={refreshVolumes} onViewerAction={runViewerAction} />,
            }} />
        )}
      </div>

      <div className="stac-app__status">
        <StatusBar serverAlive={serverAlive} connected={connected} sessionLabel={activeSession}
          scanLabel={activeScanRow ? `${activeScanRow.date} ${activeScanRow.label}` : null}
          message={statusMessage} epoch={epoch} storedEpochs={storedEpochs} cursor={cursor}
          job={pipelineActiveHere && currentStage ? currentStage.label : null}
          jobPct={pipelineActiveHere && currentStage ? currentStage.pct : null}
          points={pointCount} fps={fps} consoleOpen={consoleOpen} onToggleConsole={() => setConsoleOpen(!consoleOpen)} />
      </div>

      <PipelineDialog open={pipelineDialogOpen} sessionId={pipelineDialogSession} scans={scansList} selected={selectedScans}
        onToggleScan={(key, on) => setSelectedScans(prev => (on ? [...prev, key] : prev.filter(k => k !== key)))}
        replace={pipelineReplace} onReplace={setPipelineReplace}
        segment={pipelineSegment} onToggleSegment={(key, on) => setPipelineSegment(prev => (on ? [...prev.filter(k => k !== key), key] : prev.filter(k => k !== key)))}
        rebuildingKeys={(() => { const pr = pipelineRunning; const active = !!(pr && (pr.status === 'running' || pr.status === 'queued') && pr.session_id === pipelineDialogSession); return active ? (pr!.scans || scansList.map(s => s.key)) : [] })()}
        onCancel={() => setPipelineDialogOpen(false)} onRun={handlePipelineRun} />

      {adminOpen && <AdminPage onClose={() => setAdminOpen(false)} />}

      {(callTarget || incomingCall) && user && (
        <WebRTCCall wsRef={teamWsRef} userId={user.id} callTarget={callTarget} incomingCall={incomingCall}
          onClose={() => { setCallTarget(null); setIncomingCall(null) }} onIncomingHandled={() => setIncomingCall(null)} />
      )}

      {fuseSession && (
        <FuseScansModal project={fuseSession} scans={fuseSession === activeSession && projectScans.length ? projectScans : (allProjectScans[fuseSession] || [])}
          onClose={() => setFuseSession(null)} onStatus={setStatusMessage}
          onFused={async () => {
            const sid = fuseSession
            if (sid !== activeSession) { loadAllProjectScans([sid]); return }
            // the loaded project opens its new fused scan as a tab
            const scans = await loadProjectScans(sid)
            const fused = scans.filter(s => s.kind === 'fused').slice(-1)[0]
            if (fused) activateScan(sid, { key: fused.key, label: fused.label, date: fused.date, kind: 'fused' })
          }} />
      )}

      {resumeDialog && <ResumeDialog incomplete={resumeDialog.incomplete} complete={resumeDialog.complete} busy={resumeBusy} progress={resumeProgress} onResume={resumeRun} onCancelDelete={resumeCancel} />}

      {interactiveSessionId && (
        <SegmentationManager sessionId={interactiveSessionId} onClose={closeSegmentationManager}
          onUpdate={async () => { if (!activeSession) return; try { await reloadSegments(activeSession); viewportRef.current?.refreshSegmentOBBs(activeSession) } catch { /* silent */ } }}
          onSuccess={newInstances => { report(t('segmentation.propagated', { n: newInstances.length }), 'ok'); setInteractiveSessionId(null); if (activeSession) viewportRef.current?.sendCommand({ type: 'refresh_segments', session_id: activeSession }) }} />
      )}

      <Dialog open={compareDialogOpen} size="sm" title={t('deviation.compareTitle')} icon={<Scale aria-hidden />} tone="measure" onClose={() => setCompareDialogOpen(false)}
        footer={<><Button onClick={() => setCompareDialogOpen(false)}>{t('common.cancel')}</Button><Button variant="primary" onClick={runComparison} data-autofocus>{t('deviation.runComparison')}</Button></>}>
        <p className="stac-dialog__message">{t('deviation.compareDesc')}</p>
        <Field label={t('deviation.registration')} inline>
          <SegmentedControl<'auto' | 'manual'> ariaLabel={t('deviation.registration')} value={manualAlignmentChosen ? 'manual' : 'auto'} onChange={v => setUseManualAlignment(v === 'manual')}
            options={[{ value: 'auto', label: t('deviation.registrationAuto') }, { value: 'manual', label: t('deviation.registrationManual') }]} />
        </Field>
      </Dialog>

      <ObjectLibraryDialog open={showObjectLibrary} items={objectLibrary} onClose={() => setShowObjectLibrary(false)}
        onPick={addLibraryItem} />


      <AutosegmentDialog open={autosegOpen} sessionId={activeSession} state={autosegState} loading={autosegLoading}
        scans={projectScans.filter((sc: any) => sc.kind !== 'fused').map((sc: any) => ({ key: sc.key, label: `${sc.date} ${sc.label}` }))}
        selectedScans={autosegScansTicked}
        onToggleScan={(key, on) => setAutosegScans(prev => (on ? [...prev.filter(k => k !== key), key] : prev.filter(k => k !== key)))}
        onClose={() => setAutosegOpen(false)} onRun={async (vlm, sam3, stages) => { await runAutosegment(vlm, sam3, stages) }} />

      {downloadDialog && (
        <SessionDownloadDialog key={downloadDialog.n} open sessionId={downloadDialog.session} initialSection={downloadDialog.section}
          canManage={canManage} token={token}
          activeScanKey={downloadDialog.session === activeSession ? activeScanTab : null}
          defaultConfidence={downloadDialog.session === activeSession ? confidenceThreshold : 0}
          onDownloadSession={downloadSessionZip} onExportLaunched={watchExport} onCancelExport={cancelExport}
          onClose={() => setDownloadDialog(null)} />
      )}

      {/* THE SELECTED OBJECT'S MENU (a right click on one of its points) and the modal a ticket is written in */}
      <Menu open={!!objectMenu} onClose={() => setObjectMenu(null)} anchor={objectMenu ? { x: objectMenu.x, y: objectMenu.y } : null}
        ariaLabel={selectedSegment ? objectName({ instance_id: selectedSegment.id, label: selectedSegment.label }) : t('tickets.one')}
        entries={[
          { type: 'header', id: 'object', label: selectedSegment ? objectName({ instance_id: selectedSegment.id, label: selectedSegment.label }) : t('tickets.one') },
          { id: 'ticket', label: t('tickets.newTitle'), icon: <Flag aria-hidden />, disabled: !user,
            onSelect: () => { if (objectMenu) { setTicketFormError(null); setTicketForm({ point: objectMenu.point, segmentId: objectMenu.segmentId }) } } },
        ]} />
      <TicketCreateDialog key={ticketForm ? ticketForm.point.join(',') : 'none'} open={!!ticketForm}
        objectLabel={(() => { const sg = ticketForm ? segments.find(x => x.id === ticketForm.segmentId) : null; return sg ? objectName({ instance_id: sg.id, label: sg.label }) : null })()}
        busy={ticketSaving} error={ticketFormError} onCreate={draft => { void createTicketAt(draft) }}
        onClose={() => { if (!ticketSaving) { setTicketForm(null); setTicketFormError(null) } }} />

      <CommonPointsDialog open={commonOpen && !!activeSession} sessionId={activeSession} scanKey={activeScanTab} others={otherScans}
        other={commonOther} onOther={setCommonOther} points={commonPoints} placing={commonPlacing} fit={commonFit} fitNote={commonNote}
        loadError={commonError} givenScale={commonScale} onGivenScale={setCommonScale}
        onNewPoint={() => { void startCommonMark(null) }} onMark={id => { void startCommonMark(id) }} onCancelMark={() => setCommonPlacing(null)}
        onUnmark={id => { if (activeScanTab) void commonChange('DELETE', `/${id}/marks?scan=${encodeURIComponent(activeScanTab)}`) }}
        onDelete={id => { void commonChange('DELETE', `/${id}`) }}
        onFocus={pt => { const m = activeScanTab ? pt.marks[activeScanTab] : undefined; if (m) viewportRef.current?.flyToPoint(m.position, 1.5) }}
        onClose={() => { setCommonOpen(false); setCommonPlacing(null) }} />

      <GenreconDialog open={genreconOpen} sessionId={activeSession} scanLabel={activeScanTab} defaultConfidence={confidenceThreshold}
        onClose={() => setGenreconOpen(false)} onRun={async c => { await runGenrecon(c) }} />

      {activeSession && (
        <CalibrationDialog open={calibrationOpen} sessionId={activeSession} scanKey={activeScanTab} draft={calibrationDraft}
          otherScans={projectScans.filter((sc: any) => sc.key !== activeScanTab && sc.kind !== 'fused').map((sc: any) => ({ key: sc.key, label: sc.label || sc.key }))}
          onClose={() => {
            // a draft that was not stored leaves the scene with the window
            if (calibrationDraft?.kind === 'plane') viewportRef.current?.removeDistance(calibrationDraft.readoutId)
            setCalibrationOpen(false); setCalibrationDraft(null)
          }}
          onMeasure={kind => {
            setCalibrationOpen(false); setCalibrationDraft(null); setCalibrating(kind)
            setActiveTool(kind === 'distance' ? 'measure-distance' : 'measure-plane')
            setStatusMessage(tt(kind === 'distance' ? 'calibration.measureStatus' : 'calibration.planeStatus'))
          }}
          onChanged={drawCalibrationMarks}
          marksShown={calibrationMarksOn} onShowMarks={setCalibrationMarksOn}
          onStored={id => { viewportRef.current?.removeDistance(id); setCalibrationDraft(null) }}
          onFrame={pts => {
            const lo = [0, 1, 2].map(k => Math.min(...pts.map(q => q[k]))), hi = [0, 1, 2].map(k => Math.max(...pts.map(q => q[k])))
            const pad = Math.max(0.3, 0.5 * Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
            viewportRef.current?.frameBox(lo.map(v => v - pad), hi.map(v => v + pad))
          }} />
      )}

      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} commands={commands} />
      <SettingsDialog open={settingsOpen} onClose={() => setSettingsOpen(false)} />
      <SceneLookDialog open={sceneLookOpen} onClose={() => setSceneLookOpen(false)} look={sceneLook} onChange={setSceneLook} />
      {appDialog}
    </div>
  )
}

export default App
