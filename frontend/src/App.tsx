import { useEffect, useMemo, useRef, useState } from 'react'
import type { ChangeEvent, DragEvent } from 'react'
import './App.css'

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '')
const MAX_FILE_SIZE = 25 * 1024 * 1024

type DemoSample = {
  title: string
  category: string
  caption: string
  filename: string
  audio_url: string
  image_url: string | null
}

type FoldResult = {
  fold: number
  accuracy: number
  f1_macro: number
}

type Metrics = {
  mean_accuracy: number
  mean_f1_macro: number
  unique_test_samples: number
  test_samples_appear_once: boolean
  evaluation_protocol: string
  fold_results: FoldResult[]
}

type Prediction = {
  label: string
  confidence: number
  processed_seconds: number
  image_url: string | null
  top_predictions: { label: string; probability: number }[]
  audioset_predictions?: { label: string; score: number }[]
  speech_candidates?: { label: string; score: number }[]
  voice_estimate?: {
    label: string
    score: number
    margin_percentage_points: number
    uncertain: boolean
    disclaimer: string
  } | null
}

type InvestigationWindow = {
  start_seconds: number
  end_seconds: number
  svm_prediction: Prediction
  audioset_predictions: { label: string; score: number }[]
  speech_candidates: { label: string; score: number }[]
  speech_detected: boolean
  primary_speech: { label: string; score: number } | null
  voice_estimate: Prediction['voice_estimate']
  primary_candidate: {
    label: string
    confidence: number
    source: string
    image_url: string | null
  }
  needs_review: boolean
  review_reasons: string[]
}

type InvestigationEvent = {
  label: string
  start_seconds: number
  end_seconds: number
  confidence: number
  needs_review: boolean
  image_url: string | null
  source?: string
}

type Investigation = {
  filename: string
  duration_seconds: number
  windows: InvestigationWindow[]
  events: InvestigationEvent[]
  recommendations: string[]
  trace: { step: string; detail: string }[]
  review_count: number
}

type InvestigationReport = {
  investigations: Investigation[]
  summary: {
    file_count: number
    window_count: number
    event_count: number
    review_count: number
  }
}

type Health = {
  status: string
  model: string
  model_bundle_available: boolean
}

type HistoryItem = {
  id: number
  filename: string
  label: string
  confidence: number
}

function apiUrl(path: string) {
  return `${API_BASE}${path}`
}

function prettyLabel(label: string) {
  return label.replaceAll('_', ' ')
}

function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [metrics, setMetrics] = useState<Metrics | null>(null)
  const [demos, setDemos] = useState<DemoSample[]>([])
  const [mode, setMode] = useState<'upload' | 'demo'>('upload')
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [selectedDemo, setSelectedDemo] = useState<DemoSample | null>(null)
  const [fileUrl, setFileUrl] = useState<string | null>(null)
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>([])
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const [serviceError, setServiceError] = useState('')
  const [investigationFiles, setInvestigationFiles] = useState<File[]>([])
  const [investigation, setInvestigation] = useState<InvestigationReport | null>(null)
  const [investigationLoading, setInvestigationLoading] = useState(false)
  const [isRecording, setIsRecording] = useState(false)
  const [recordSeconds, setRecordSeconds] = useState(0)
  const [theme, setTheme] = useState<'night' | 'day'>(() =>
    localStorage.getItem('neurosound-theme') === 'day' ? 'day' : 'night',
  )
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const mediaStreamRef = useRef<MediaStream | null>(null)
  const recordTimerRef = useRef<number | null>(null)

  useEffect(() => {
    let cancelled = false

    async function loadDashboard() {
      try {
        const [healthResponse, metricsResponse, demosResponse] =
          await Promise.all([
            fetch(apiUrl('/api/health')),
            fetch(apiUrl('/api/metrics')),
            fetch(apiUrl('/api/demos')),
          ])

        if (!healthResponse.ok || !metricsResponse.ok || !demosResponse.ok) {
          throw new Error('The audio service returned an error.')
        }

        const [healthData, metricsData, demoData] = await Promise.all([
          healthResponse.json() as Promise<Health>,
          metricsResponse.json() as Promise<Metrics>,
          demosResponse.json() as Promise<DemoSample[]>,
        ])

        if (!cancelled) {
          setHealth(healthData)
          setMetrics(metricsData)
          setDemos(demoData)
          setServiceError('')
        }
      } catch {
        if (!cancelled) {
          setServiceError(
            'The API is not reachable. Start the FastAPI backend and refresh this page.',
          )
        }
      }
    }

    void loadDashboard()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!fileUrl) return
    return () => {
      URL.revokeObjectURL(fileUrl)
    }
  }, [fileUrl])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem('neurosound-theme', theme)
  }, [theme])

  const audioUrl = useMemo(() => {
    if (selectedFile) return fileUrl
    if (selectedDemo) return apiUrl(selectedDemo.audio_url)
    return null
  }, [fileUrl, selectedDemo, selectedFile])

  const modelReady = Boolean(health?.status === 'online' && health.model_bundle_available)

  function resetResult() {
    setPrediction(null)
    setError('')
  }

  function chooseFile(file: File | undefined) {
    if (!file) return
    if (!file.name.toLowerCase().endsWith('.wav')) {
      setError('Please choose a WAV audio file.')
      return
    }
    if (file.size > MAX_FILE_SIZE) {
      setError('The file is larger than 25 MB. Choose a smaller WAV file.')
      return
    }

    setError('')
    setSelectedDemo(null)
    setSelectedFile(file)
    setFileUrl(URL.createObjectURL(file))
    resetResult()
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    chooseFile(event.currentTarget.files?.[0])
    event.currentTarget.value = ''
  }

  function handleDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    setDragging(false)
    chooseFile(event.dataTransfer.files[0])
  }

  function chooseDemo(sample: DemoSample) {
    setMode('demo')
    setSelectedFile(null)
    setFileUrl(null)
    setSelectedDemo(sample)
    resetResult()
  }

  async function analyzeAudio() {
    if (!modelReady || (!selectedFile && !selectedDemo)) return

    setLoading(true)
    setError('')
    const controller = new AbortController()
    const timeoutId = window.setTimeout(() => controller.abort(), 180_000)

    try {
      let file = selectedFile
      if (!file && selectedDemo) {
        const sampleResponse = await fetch(apiUrl(selectedDemo.audio_url))
        if (!sampleResponse.ok) {
          throw new Error('Could not load the selected demo audio.')
        }
        const sampleBlob = await sampleResponse.blob()
        file = new File([sampleBlob], selectedDemo.filename, {
          type: 'audio/wav',
        })
      }
      if (!file) return

      const formData = new FormData()
      formData.append('file', file)
      const response = await fetch(apiUrl('/api/predict'), {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      })
      if (response.status === 502) {
        throw new Error(
          'The hosted backend could not complete PANNs inference. Render likely needs more memory.',
        )
      }
      const result = (await response.json()) as Prediction & { detail?: string }
      if (!response.ok) {
        throw new Error(result.detail ?? 'Could not analyze this audio.')
      }

      setPrediction(result)
      setHistory((previous) =>
        [
          {
            id: Date.now(),
            filename: file.name,
            label: result.label,
            confidence: result.confidence,
          },
          ...previous,
        ].slice(0, 4),
      )
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === 'AbortError') {
        setError('Analysis timed out after 3 minutes. The hosted PANNs service needs more memory.')
      } else {
        setError(
          caught instanceof Error
            ? caught.message
            : 'Something went wrong while analyzing the audio.',
        )
      }
    } finally {
      window.clearTimeout(timeoutId)
      setLoading(false)
    }
  }

  function chooseInvestigationFiles(files: FileList | null) {
    if (!files) return
    const selected = Array.from(files).slice(0, 3)
    const invalid = selected.find(
      (file) =>
        !file.name.toLowerCase().endsWith('.wav') ||
        file.size > MAX_FILE_SIZE,
    )
    if (invalid) {
      setError(
        !invalid.name.toLowerCase().endsWith('.wav')
          ? 'Investigation files must be WAV recordings.'
          : 'Each investigation file must be 25 MB or smaller.',
      )
      return
    }
    setError('')
    setInvestigationFiles(selected)
    setInvestigation(null)
  }

  function encodeWav(audioBuffer: AudioBuffer) {
    const channels = Math.min(audioBuffer.numberOfChannels, 1)
    const sampleRate = audioBuffer.sampleRate
    const samples = audioBuffer.getChannelData(0)
    const buffer = new ArrayBuffer(44 + samples.length * 2)
    const view = new DataView(buffer)
    const writeText = (offset: number, text: string) => {
      for (let index = 0; index < text.length; index += 1) {
        view.setUint8(offset + index, text.charCodeAt(index))
      }
    }
    writeText(0, 'RIFF')
    view.setUint32(4, 36 + samples.length * 2, true)
    writeText(8, 'WAVE')
    writeText(12, 'fmt ')
    view.setUint32(16, 16, true)
    view.setUint16(20, 1, true)
    view.setUint16(22, channels, true)
    view.setUint32(24, sampleRate, true)
    view.setUint32(28, sampleRate * channels * 2, true)
    view.setUint16(32, channels * 2, true)
    view.setUint16(34, 16, true)
    writeText(36, 'data')
    view.setUint32(40, samples.length * 2, true)
    let offset = 44
    for (let index = 0; index < samples.length; index += 1) {
      const value = Math.max(-1, Math.min(1, samples[index]))
      view.setInt16(offset, value < 0 ? value * 0x8000 : value * 0x7fff, true)
      offset += 2
    }
    return new Blob([buffer], { type: 'audio/wav' })
  }

  async function startRecording() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Microphone recording is not supported by this browser.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      mediaStreamRef.current = stream
      const preferredTypes = ['audio/webm', 'audio/ogg']
      const mimeType = preferredTypes.find((type) => MediaRecorder.isTypeSupported(type))
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)
      mediaRecorderRef.current = recorder
      const chunks: Blob[] = []
      recorder.ondataavailable = (event) => {
        if (event.data.size) chunks.push(event.data)
      }
      recorder.onstop = async () => {
        try {
          const blob = new Blob(chunks, { type: recorder.mimeType })
          const audioContext = new AudioContext()
          const decoded = await audioContext.decodeAudioData(await blob.arrayBuffer())
          const wavBlob = encodeWav(decoded)
          await audioContext.close()
          const recordedFile = new File(
            [wavBlob],
            `microphone-recording-${Date.now()}.wav`,
            { type: 'audio/wav' },
          )
          setInvestigationFiles((previous) =>
            [...previous, recordedFile].slice(0, 3),
          )
        } catch {
          setError('The recording could not be converted to WAV.')
        }
        setRecordSeconds(0)
        stream.getTracks().forEach((track) => track.stop())
      }
      recorder.start()
      setIsRecording(true)
      setRecordSeconds(0)
      recordTimerRef.current = window.setInterval(() => {
        setRecordSeconds((seconds) => {
          if (seconds + 1 >= 30) {
            recorder.stop()
            setIsRecording(false)
            if (recordTimerRef.current) window.clearInterval(recordTimerRef.current)
            return 30
          }
          return seconds + 1
        })
      }, 1000)
    } catch {
      setError('Microphone access was denied or unavailable.')
    }
  }

  function stopRecording() {
    if (mediaRecorderRef.current?.state === 'recording') {
      mediaRecorderRef.current.stop()
    }
    if (recordTimerRef.current) window.clearInterval(recordTimerRef.current)
    setIsRecording(false)
  }

  async function runInvestigation() {
    if (!investigationFiles.length) return
    setInvestigationLoading(true)
    setError('')
    setInvestigation(null)
    const controller = new AbortController()
    const timeoutId = window.setTimeout(() => controller.abort(), 180_000)
    try {
      const formData = new FormData()
      investigationFiles.forEach((file) => formData.append('files', file))
      const response = await fetch(apiUrl('/api/investigate'), {
        method: 'POST',
        body: formData,
        signal: controller.signal,
      })
      if (response.status === 502) {
        throw new Error(
          'The hosted backend could not complete PANNs inference. Render likely needs more memory.',
        )
      }
      const data = await response.json() as InvestigationReport & { detail?: string }
      if (!response.ok) throw new Error(data.detail ?? 'Investigation failed.')
      setInvestigation(data)
    } catch (caught) {
      if (caught instanceof DOMException && caught.name === 'AbortError') {
        setError('Investigation timed out after 3 minutes. The hosted PANNs service needs more memory.')
      } else {
        setError(caught instanceof Error ? caught.message : 'Investigation failed.')
      }
    } finally {
      window.clearTimeout(timeoutId)
      setInvestigationLoading(false)
    }
  }

  function downloadCsv() {
    if (!investigation) return
    const rows = [
      ['file', 'start_seconds', 'end_seconds', 'candidate', 'confidence', 'needs_review'],
    ]
    investigation.investigations.forEach((item) => {
      item.events.forEach((event) => {
        rows.push([
          item.filename,
          event.start_seconds.toFixed(1),
          event.end_seconds.toFixed(1),
          event.label,
          event.confidence.toFixed(2),
          event.needs_review ? 'yes' : 'no',
        ])
      })
    })
    const csv = rows.map((row) => row.map((value) => `"${String(value).replaceAll('"', '""')}"`).join(',')).join('\n')
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = 'neurosound-investigation.csv'
    link.click()
    URL.revokeObjectURL(url)
  }

  async function downloadPdf() {
    if (!investigation) return
    const { jsPDF } = await import('jspdf')
    const documentPdf = new jsPDF()
    documentPdf.setFontSize(16)
    documentPdf.text('NeuroSound Investigation Report', 14, 18)
    documentPdf.setFontSize(10)
    documentPdf.text(
      `${investigation.summary.file_count} files · ${investigation.summary.event_count} events · ${investigation.summary.review_count} windows requiring review`,
      14,
      28,
    )
    let y = 38
    investigation.investigations.forEach((item) => {
      documentPdf.setFontSize(12)
      documentPdf.text(item.filename, 14, y)
      y += 7
      documentPdf.setFontSize(10)
      item.events.forEach((event) => {
        const line = `${event.start_seconds.toFixed(1)}-${event.end_seconds.toFixed(1)}s  ${prettyLabel(event.label)}  ${event.confidence.toFixed(1)}%${event.needs_review ? '  REVIEW' : ''}`
        documentPdf.text(line, 14, y)
        y += 6
        if (y > 280) {
          documentPdf.addPage()
          y = 18
        }
      })
      y += 4
    })
    documentPdf.save('neurosound-investigation.pdf')
  }

  const activeName = selectedFile?.name ?? selectedDemo?.title ?? ''

  const investigationFileUrls = useMemo(
    () =>
      investigationFiles.map((file) => ({
        file,
        url: URL.createObjectURL(file),
      })),
    [investigationFiles],
  )

  useEffect(() => {
    return () => {
      investigationFileUrls.forEach(({ url }) => URL.revokeObjectURL(url))
    }
  }, [investigationFileUrls])

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="NeuroSound home">
          <span className="brand-mark" aria-hidden="true">
            <svg viewBox="0 0 36 36">
              <path d="M5 19h4l3-9 5 17 4-13 3 8h7" />
            </svg>
          </span>
          <span className="brand-copy">
            <strong>Neuro<span>Sound</span></strong>
            <small>ACOUSTIC MONITORING &amp; SURVEILLANCE</small>
          </span>
        </a>

        <nav className="topnav" aria-label="Main navigation">
          <a href="#analyze">Analyze audio</a>
          <a href="#performance">Model performance</a>
        </nav>

        <div className="topbar-actions">
          <div className="theme-toggle" role="group" aria-label="Color theme">
            <button
              type="button"
              className={theme === 'day' ? 'active' : ''}
              aria-pressed={theme === 'day'}
              onClick={() => setTheme('day')}
            >
              <span aria-hidden="true">☀</span> Day
            </button>
            <button
              type="button"
              className={theme === 'night' ? 'active' : ''}
              aria-pressed={theme === 'night'}
              onClick={() => setTheme('night')}
            >
              <span aria-hidden="true">☾</span> Night
            </button>
          </div>
          <div
            className={`service-status ${modelReady ? 'is-online' : 'is-offline'}`}
            role="status"
          >
            <span className="status-dot" />
            {modelReady ? 'PANNs service online' : 'Connecting to model'}
          </div>
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow">
              <span className="eyebrow-line" />
              SOUND AWARENESS, REIMAGINED
            </div>
            <h1>
              Hear the world
              <br />
              <em>more clearly.</em>
            </h1>
            <p>
              Explore environmental sounds with an AudioSet-pretrained PANNs
              model and an interactive, five-model classifier.
            </p>
            <a className="text-link" href="#analyze">
              Start analyzing <span aria-hidden="true">↓</span>
            </a>
          </div>
          <div className="hero-visual" aria-hidden="true">
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="sound-core">
              <span />
              <span />
              <span />
              <span />
              <span />
            </div>
            <div className="visual-caption">
              <span>LIVE SOUND</span>
              <strong>50 environmental classes</strong>
            </div>
          </div>
        </section>

        <section className="metrics-strip" id="performance">
          <div className="metric-card primary-metric">
            <span className="metric-label">5-FOLD CV ACCURACY</span>
            <strong>{metrics ? `${metrics.mean_accuracy.toFixed(2)}%` : '—'}</strong>
            <span className="metric-footnote">Official ESC-50 evaluation</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">MEAN MACRO F1</span>
            <strong>{metrics ? `${metrics.mean_f1_macro.toFixed(2)}%` : '—'}</strong>
            <span className="metric-footnote">Balanced across 50 classes</span>
          </div>
          <div className="metric-card">
            <span className="metric-label">TEST CLIPS</span>
            <strong>{metrics?.unique_test_samples.toLocaleString() ?? '—'}</strong>
            <span className="metric-footnote">
              Each clip tested once
            </span>
          </div>
          <div className="metric-note">
            <span className="note-icon" aria-hidden="true">i</span>
            <p>
              These are mean scores from five held-out folds. The live
              probability-averaged ensemble has not been evaluated separately.
            </p>
          </div>
        </section>

        {serviceError && (
          <div className="service-error" role="alert">
            <strong>Audio service unavailable</strong>
            <span>{serviceError}</span>
          </div>
        )}

        {health && !health.model_bundle_available && (
          <div className="service-error" role="alert">
            <strong>PANNs model bundle not found</strong>
            <span>Check that the backend can access the models folder.</span>
          </div>
        )}

        <section className="workspace-grid" id="analyze">
          <div className="panel analyzer-panel">
            <div className="panel-heading">
              <div>
                <span className="section-index">01 / AUDIO INPUT</span>
                <h2>Give the model a sound</h2>
                <p>Upload a WAV clip or start with one of the prepared samples.</p>
              </div>
              <span className="duration-chip">5 SEC ANALYSIS WINDOW</span>
            </div>

            <div className="mode-tabs" role="tablist" aria-label="Audio source">
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'upload'}
                className={mode === 'upload' ? 'active' : ''}
                onClick={() => {
                  setMode('upload')
                  setSelectedDemo(null)
                  setFileUrl(null)
                  resetResult()
                }}
              >
                Upload a clip
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === 'demo'}
                className={mode === 'demo' ? 'active' : ''}
                onClick={() => {
                  setMode('demo')
                  setSelectedFile(null)
                  setFileUrl(null)
                  resetResult()
                }}
              >
                Try a demo
              </button>
            </div>

            {mode === 'upload' ? (
              <label
                className={`drop-zone ${dragging ? 'is-dragging' : ''}`}
                onDragOver={(event) => {
                  event.preventDefault()
                  setDragging(true)
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
              >
                <input
                  type="file"
                  accept=".wav,audio/wav"
                  onChange={handleFileChange}
                />
                <span className="upload-glyph" aria-hidden="true">
                  <svg viewBox="0 0 24 24">
                    <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v4h16v-4" />
                  </svg>
                </span>
                <strong>
                  {selectedFile ? selectedFile.name : 'Drop your WAV file here'}
                </strong>
                <span>
                  {selectedFile
                    ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · Ready to analyze`
                    : 'or click to browse · WAV only · up to 25 MB'}
                </span>
                <span className="browse-button">
                  {selectedFile ? 'Choose another file' : 'Browse files'}
                </span>
              </label>
            ) : (
              <div className="demo-area">
                <div className="demo-toolbar">
                  <span>CHOOSE A PREPARED ESC-50 CLIP</span>
                  <span>{demos.length} samples</span>
                </div>
                <div className="demo-grid">
                  {demos.map((sample) => (
                    <button
                      type="button"
                      className={`demo-card ${selectedDemo?.filename === sample.filename ? 'selected' : ''}`}
                      key={sample.filename}
                      onClick={() => chooseDemo(sample)}
                    >
                      {sample.image_url ? (
                        <img
                          src={apiUrl(sample.image_url)}
                          alt={`${prettyLabel(sample.category)} example`}
                        />
                      ) : (
                        <span className="demo-image-placeholder" aria-hidden="true">♪</span>
                      )}
                      <span className="demo-card-copy">
                        <strong>{prettyLabel(sample.category)}</strong>
                        <small>{sample.title}</small>
                      </span>
                      <span className="demo-play" aria-hidden="true">▶</span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {audioUrl && (
              <div className="audio-preview">
                <div className="preview-label">
                  <span className="playing-bars" aria-hidden="true"><i /><i /><i /></span>
                  <span>PREVIEWING <strong>{activeName}</strong></span>
                </div>
                <audio controls src={audioUrl} aria-label="Selected audio preview" />
              </div>
            )}

            {error && <div className="error-message" role="alert">{error}</div>}

            <div className="analyze-row">
              <span className="privacy-note">
                Audio is analyzed by the project API; only the first 5 seconds are used.
              </span>
              <button
                type="button"
                className="analyze-button"
                onClick={() => void analyzeAudio()}
                disabled={!modelReady || (!selectedFile && !selectedDemo) || loading}
              >
                {loading ? (
                  <>
                    <span className="spinner" />
                    Analyzing…
                  </>
                ) : (
                  <>
                    Analyze sound <span aria-hidden="true">↗</span>
                  </>
                )}
              </button>
            </div>
          </div>

          <aside className="panel result-panel" aria-live="polite">
            <div className="panel-heading result-heading">
              <div>
                <span className="section-index">02 / MODEL OUTPUT</span>
                <h2>Sound intelligence</h2>
                <p>Your prediction and the closest alternatives.</p>
              </div>
              <span className="result-symbol" aria-hidden="true">⌁</span>
            </div>

            {prediction ? (
              <div className="prediction-result">
                {prediction.image_url && (
                  <img
                    className="result-image"
                    src={apiUrl(prediction.image_url)}
                    alt={`${prettyLabel(prediction.label)} sound category`}
                  />
                )}
                <span className="result-kicker">DETECTED SOUND</span>
                <h3>{prettyLabel(prediction.label)}</h3>
                <div className="confidence-line">
                  <span>Top model score</span>
                  <strong>{prediction.confidence.toFixed(1)}%</strong>
                </div>
                <div className="probability-list">
                  {prediction.top_predictions.map((item, index) => (
                    <div className="probability-item" key={item.label}>
                      <div className="probability-copy">
                        <span><b>{String(index + 1).padStart(2, '0')}</b> {prettyLabel(item.label)}</span>
                        <strong>{item.probability.toFixed(1)}%</strong>
                      </div>
                      <div className="probability-track">
                        <span style={{ width: `${Math.min(item.probability, 100)}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
                <p className="result-disclaimer">
                  Scores are model probabilities, not calibrated safety alerts.
                </p>
                {prediction.audioset_predictions && (
                  <div className="audioset-list">
                    <span>PANNs AudioSet candidates</span>
                    {prediction.audioset_predictions.slice(0, 5).map((item) => (
                      <small key={item.label}>{item.label}: {item.score.toFixed(1)}%</small>
                    ))}
                  </div>
                )}
                {prediction.speech_candidates && prediction.speech_candidates.length > 0 && (
                  <div className="audioset-list">
                    <span>Human speech candidates</span>
                    {prediction.speech_candidates.slice(0, 5).map((item) => (
                      <small key={item.label}>{item.label}: {item.score.toFixed(1)}%</small>
                    ))}
                  </div>
                )}
                {prediction.voice_estimate && (
                  <div className="audioset-list">
                    <span>Voice estimate</span>
                    <small>
                      {prettyLabel(prediction.voice_estimate.label)}: {prediction.voice_estimate.score.toFixed(1)}%
                    </small>
                    <small>
                      {prediction.voice_estimate.uncertain
                        ? 'Close male/female/child scores - verify manually.'
                        : 'AudioSet estimate, not confirmed speaker identity.'}
                    </small>
                  </div>
                )}
              </div>
            ) : (
              <div className="empty-result">
                <div className="empty-wave" aria-hidden="true">
                  <span /><span /><span /><span /><span /><span /><span />
                </div>
                <strong>Waiting for a sound</strong>
                <p>Choose an audio clip, then run the analysis to see the model output here.</p>
              </div>
            )}
          </aside>
        </section>

        <section className="panel investigation-panel" id="investigate">
          <div className="panel-heading investigation-heading">
            <div>
              <span className="section-index">05 / Bounded investigation</span>
              <h2>Investigate up to three recordings</h2>
              <p>Five-second windows, candidate grouping, uncertainty flags, and a deterministic action trace.</p>
            </div>
            {investigation && (
              <div className="report-actions">
                <button type="button" onClick={downloadCsv}>Download CSV</button>
                <button type="button" onClick={() => void downloadPdf()}>Download PDF</button>
              </div>
            )}
          </div>

          <div className="investigation-controls">
            <label className="investigation-upload">
              <input
                type="file"
                accept=".wav,audio/wav"
                multiple
                onChange={(event) => chooseInvestigationFiles(event.currentTarget.files)}
              />
              <strong>{investigationFiles.length ? `${investigationFiles.length} file(s) selected` : 'Choose up to 3 WAV files'}</strong>
              <span>Maximum 30 seconds and 25 MB per file</span>
            </label>
            <button
              type="button"
              className={`record-button ${isRecording ? 'is-recording' : ''}`}
              onClick={() => isRecording ? stopRecording() : void startRecording()}
            >
              <span aria-hidden="true" />
              {isRecording ? `Stop recording · ${recordSeconds}s / 30s` : 'Record from microphone'}
            </button>
            <button
              type="button"
              className="investigate-button"
              onClick={() => void runInvestigation()}
              disabled={!investigationFiles.length || investigationLoading || isRecording}
            >
              {investigationLoading ? 'Investigating…' : 'Run investigation'}
            </button>
          </div>

          {investigationFiles.length > 0 && (
            <div className="selected-investigation-files">
              {investigationFileUrls.map(({ file, url }) => (
                <div className="selected-investigation-file" key={`${file.name}-${file.size}`}>
                  <div className="selected-file-heading">
                    <strong>{file.name}</strong>
                    <button
                      type="button"
                      aria-label={`Remove ${file.name}`}
                      onClick={() =>
                        setInvestigationFiles((files) =>
                          files.filter((candidate) => candidate !== file),
                        )
                      }
                    >
                      ×
                    </button>
                  </div>
                  <audio controls src={url} aria-label={`Preview ${file.name}`} />
                </div>
              ))}
            </div>
          )}

          {investigation ? (
            <>
              <div className="investigation-summary">
                <div><span>Files</span><strong>{investigation.summary.file_count}</strong></div>
                <div><span>5-sec windows</span><strong>{investigation.summary.window_count}</strong></div>
                <div><span>Candidate events</span><strong>{investigation.summary.event_count}</strong></div>
                <div><span>Human review</span><strong>{investigation.summary.review_count}</strong></div>
              </div>

              {investigation.investigations.map((item) => (
                <article className="investigation-file" key={item.filename}>
                  <div className="investigation-file-heading">
                    <div>
                      <span>{item.filename}</span>
                      <strong>{item.duration_seconds.toFixed(1)} seconds</strong>
                    </div>
                    {item.review_count > 0 && (
                      <b className="review-badge">{item.review_count} review flag(s)</b>
                    )}
                  </div>

                  <div className="event-grid">
                    {item.events.map((event, index) => (
                      <div className={`event-card ${event.needs_review ? 'needs-review' : ''}`} key={`${event.label}-${event.start_seconds}-${index}`}>
                        {event.image_url && (
                          <img src={apiUrl(event.image_url)} alt="" />
                        )}
                        {!event.image_url && (
                          <span className="event-image-placeholder" aria-hidden="true">♪</span>
                        )}
                        <div>
                          <span>{event.start_seconds.toFixed(1)}–{event.end_seconds.toFixed(1)} s</span>
                          <strong>{prettyLabel(event.label)}</strong>
                          <small>{event.confidence.toFixed(1)}% · {event.needs_review ? 'Human review' : 'Candidate'}</small>
                          {event.source && <small>{event.source}</small>}
                        </div>
                      </div>
                    ))}
                  </div>

                  <div className="trace-grid">
                    <div>
                      <h3>Agent-style trace</h3>
                      <details open>
                        <summary>Processing steps</summary>
                        <ol>
                          {item.trace.map((trace) => (
                            <li key={trace.step}>
                              <strong>{trace.step.replaceAll('_', ' ')}</strong>
                              <span>{trace.detail}</span>
                            </li>
                          ))}
                        </ol>
                      </details>
                    </div>
                    <div>
                      <h3>Recommendations</h3>
                      <div className="recommendation-list">
                        {item.recommendations.map((recommendation, index) => (
                          <div key={recommendation}>
                            <span>{String(index + 1).padStart(2, '0')}</span>
                            <p>{recommendation}</p>
                          </div>
                        ))}
                      </div>
                      <h3>Window review</h3>
                      <div className="window-review-grid">
                      {item.windows.map((window) => (
                        <article className="window-row" key={window.start_seconds}>
                          <div className="window-row-heading">
                            {window.primary_candidate.image_url && (
                              <img
                                src={apiUrl(window.primary_candidate.image_url)}
                                alt=""
                              />
                            )}
                            {!window.primary_candidate.image_url && (
                              <span className="window-image-placeholder" aria-hidden="true">♪</span>
                            )}
                            <div>
                              <span>{window.start_seconds.toFixed(1)}–{window.end_seconds.toFixed(1)} s</span>
                              <strong>
                                {prettyLabel(window.primary_candidate.label)} · {window.primary_candidate.confidence.toFixed(1)}%
                              </strong>
                              <small>{window.primary_candidate.source}</small>
                            </div>
                          </div>
                          {window.needs_review && <small>{window.review_reasons.join(' ')}</small>}
                          <small>
                            ESC-50 alternative: {prettyLabel(window.svm_prediction.label)} · {window.svm_prediction.confidence.toFixed(1)}%
                          </small>
                          <details className="window-score-details">
                            <summary>View confidence scores</summary>
                            <div className="window-candidate-scores">
                              <span>PANNs candidates</span>
                              {window.audioset_predictions.slice(0, 5).map((candidate) => (
                                <small key={candidate.label}>
                                  {candidate.label}: {candidate.score.toFixed(1)}%
                                </small>
                              ))}
                            </div>
                            <div className="window-candidate-scores">
                              <span>ESC-50 candidates</span>
                              {window.svm_prediction.top_predictions.map((candidate) => (
                                <small key={candidate.label}>
                                  {prettyLabel(candidate.label)}: {candidate.probability.toFixed(1)}%
                                </small>
                              ))}
                            </div>
                          </details>
                        </article>
                      ))}
                      </div>
                    </div>
                  </div>
                </article>
              ))}
            </>
          ) : (
            <div className="investigation-empty">
              Add recordings to start a bounded, traceable investigation.
            </div>
          )}
        </section>

        <section className="lower-grid">
          <div className="panel folds-panel">
            <div className="panel-heading compact-heading">
              <div>
                <span className="section-index">03 / EVALUATION</span>
                <h2>Across five test folds</h2>
              </div>
              <span className="fold-protocol">ESC-50 OFFICIAL SPLIT</span>
            </div>
            <div className="fold-list">
              {metrics?.fold_results.map((fold) => (
                <div className="fold-row" key={fold.fold}>
                  <span>Fold {fold.fold}</span>
                  <div className="fold-track">
                    <span style={{ width: `${fold.accuracy}%` }} />
                  </div>
                  <strong>{fold.accuracy.toFixed(1)}%</strong>
                </div>
              ))}
            </div>
            <p className="fold-caption">
              Each of the 2,000 ESC-50 clips appears in exactly one held-out test fold.
            </p>
          </div>

          <div className="panel history-panel">
            <div className="panel-heading compact-heading">
              <div>
                <span className="section-index">04 / THIS SESSION</span>
                <h2>Recent analyses</h2>
              </div>
              <span className="history-count">{history.length} / 4</span>
            </div>
            {history.length ? (
              <ul className="history-list">
                {history.map((item) => (
                  <li key={item.id}>
                    <span className="history-wave" aria-hidden="true">〰</span>
                    <span className="history-copy">
                      <strong>{prettyLabel(item.label)}</strong>
                      <small>{item.filename}</small>
                    </span>
                    <b>{item.confidence.toFixed(1)}%</b>
                  </li>
                ))}
              </ul>
            ) : (
              <div className="history-empty">
                Your latest predictions will appear here during this session.
              </div>
            )}
          </div>
        </section>
      </main>

      <footer className="footer">
        <a className="footer-brand" href="https://github.com/nidhikumari244/environmental-audio-recognition" target="_blank" rel="noreferrer">
          NeuroSound <span>↗</span>
        </a>
        <span>Research prototype · ESC-50 · PANNs CNN14 + SVM</span>
        <a href="https://github.com/nidhikumari244/environmental-audio-recognition" target="_blank" rel="noreferrer">
          View source code
        </a>
      </footer>
    </div>
  )
}

export default App
