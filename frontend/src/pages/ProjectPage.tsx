import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, ImageInfo, ModelInfo, PrelabelStatus, Project, TrainStatus } from "../api";

export default function ProjectPage() {
  const pid = Number(useParams().pid);
  const nav = useNavigate();
  const [project, setProject] = useState<Project | null>(null);
  const [images, setImages] = useState<ImageInfo[]>([]);
  const [stats, setStats] = useState<Record<string, Record<string, number>>>({});
  const [busy, setBusy] = useState("");
  const [msg, setMsg] = useState("");
  const [drag, setDrag] = useState(false);
  const [labelsText, setLabelsText] = useState("");
  const [format, setFormat] = useState("coco");
  const [onlyDone, setOnlyDone] = useState(true);
  const [job, setJob] = useState<PrelabelStatus | null>(null);
  const [train, setTrain] = useState<TrainStatus | null>(null);
  const [models, setModels] = useState<{ default: string; models: { weights: string; info: ModelInfo | null }[] } | null>(null);
  const [epochs, setEpochs] = useState(30);
  const [noFlip, setNoFlip] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    const [p, ims, st] = await Promise.all([api.project(pid), api.images(pid), api.stats(pid)]);
    setProject(p);
    setLabelsText(p.labels.join(", "));
    setImages(ims);
    setStats(st);
  }, [pid]);

  // batch pre-labelling: show status, poll while it runs, refresh when it ends
  useEffect(() => {
    api.prelabelStatus(pid).then(setJob).catch(() => {});
  }, [pid]);
  useEffect(() => {
    if (!job?.running) return;
    const t = setInterval(() => {
      api.prelabelStatus(pid).then((j) => {
        setJob(j);
        if (!j.running) load().catch(() => {});
      }).catch(() => {});
    }, 1000);
    return () => clearInterval(t);
  }, [job?.running, pid, load]);

  // train on my labels: status, polling while it runs, the models a project can use
  const loadModels = useCallback(() => {
    api.models().then(setModels).catch(() => {});
    api.trainStatus(pid).then(setTrain).catch(() => {});
  }, [pid]);
  useEffect(() => { loadModels(); }, [loadModels]);
  useEffect(() => {
    if (!train?.running) return;
    const t = setInterval(() => {
      api.trainStatus(pid).then((j) => {
        setTrain(j);
        if (!j.running) {
          load().catch(() => {});
          loadModels();
          if (j.weights) setMsg(`Training finished: suggestions in this project now come from ${j.weights}.`);
        }
      }).catch(() => {});
    }, 2000);
    return () => clearInterval(t);
  }, [train?.running, pid, load, loadModels]);

  async function startTraining() {
    setMsg("");
    try {
      setTrain(await api.train(pid, { epochs, imgsz: 640, fliplr: !noFlip }));
    } catch (e) {
      setMsg((e as Error).message);
    }
  }

  async function chooseModel(weights: string) {
    try {
      const p = await api.updateProject(pid, { detector: weights });
      setProject({ ...project!, ...p });
      await load();
      setMsg(weights ? `This project now uses ${weights}.` : "This project now uses the generic detector.");
    } catch (e) {
      setMsg((e as Error).message);
    }
  }

  async function startPrelabel() {
    setMsg("");
    let conf = 0.3;
    try {
      const v = localStorage.getItem("la.conf");
      if (v) conf = JSON.parse(v);
    } catch {
      /* storage unavailable */
    }
    try {
      setJob(await api.prelabel(pid, conf));
    } catch (e) {
      setMsg((e as Error).message);
    }
  }

  useEffect(() => {
    load().catch((e) => setMsg(e.message));
  }, [load]);

  async function upload(files: File[]) {
    if (!files.length) return;
    setBusy(`Uploading ${files.length} file(s)…`);
    setMsg("");
    try {
      // upload in chunks so large folders don't hit request limits
      let created = 0;
      const skipped: string[] = [];
      for (let i = 0; i < files.length; i += 25) {
        const r = await api.upload(pid, files.slice(i, i + 25));
        created += r.created.length;
        skipped.push(...r.skipped.map((s) => `${s.file} (${s.reason})`));
        setBusy(`Uploading… ${Math.min(i + 25, files.length)}/${files.length}`);
      }
      setMsg(`Added ${created} image(s).` + (skipped.length ? ` Skipped: ${skipped.join(", ")}` : ""));
      await load();
    } catch (e) {
      setMsg((e as Error).message);
    } finally {
      setBusy("");
    }
  }

  async function saveLabels() {
    const p = await api.updateProject(pid, {
      labels: labelsText.split(",").map((s) => s.trim()).filter(Boolean),
    });
    setProject(p);
    setMsg("Labels updated.");
  }

  async function toggleMode() {
    if (!project) return;
    const p = await api.updateProject(pid, { mode: project.mode === "assisted" ? "manual" : "assisted" });
    setProject(p);
  }

  async function remove() {
    if (!project || !confirm(`Delete project "${project.name}" and all its images?`)) return;
    await api.deleteProject(pid);
    nav("/");
  }

  if (!project) return <main className="page"><p className="muted">{msg || "Loading…"}</p></main>;

  const done = images.filter((i) => i.status === "done").length;
  const firstOpen = images.find((i) => i.status !== "done") ?? images[0];

  return (
    <main className="page">
      <section className="panel">
        <div className="row between">
          <div>
            <Link to="/" className="muted small">← all projects</Link>
            <h1>
              {project.name} <span className={`pill ${project.mode}`}>{project.mode}</span>
            </h1>
            <p className="muted mono">{done}/{images.length} images done</p>
          </div>
          <div className="row gap">
            {firstOpen && (
              <Link className="btn primary" to={`/annotate/${firstOpen.id}`}>
                {done ? "Continue annotating" : "Start annotating"} →
              </Link>
            )}
          </div>
        </div>
        <div className="progress"><div style={{ width: `${images.length ? (100 * done) / images.length : 0}%` }} /></div>
      </section>

      <section
        className={`panel dropzone ${drag ? "drag" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); upload(Array.from(e.dataTransfer.files)); }}
        onClick={() => fileInput.current?.click()}
      >
        <input
          ref={fileInput}
          type="file"
          accept="image/*"
          multiple
          hidden
          onChange={(e) => { upload(Array.from(e.target.files ?? [])); e.target.value = ""; }}
        />
        <p><b>Drop images here</b> or click to choose files</p>
        <p className="muted small">JPG, PNG, BMP, WEBP, TIFF</p>
        {busy && <p className="mono">{busy}</p>}
      </section>
      {msg && <p className="note">{msg}</p>}

      <section className="panel">
        <h2>Images</h2>
        {images.length === 0 ? (
          <p className="muted">No images yet.</p>
        ) : (
          <div className="grid">
            {images.map((im) => (
              <Link key={im.id} to={`/annotate/${im.id}`} className={`thumb ${im.status}`}>
                <img src={im.url} loading="lazy" alt={im.filename} />
                <span className="thumb-meta mono">
                  {im.status === "done" ? "✓ " : ""}{im.n_annotations} · {im.filename}
                </span>
              </Link>
            ))}
          </div>
        )}
      </section>

      {project.mode === "assisted" && images.length > 0 && (
        <section className="panel">
          <h2>AI pre-label</h2>
          <p className="muted">
            Runs the detector over every unfinished image in the background, so each image opens with its
            suggestions already in place. You then only review: <b>A</b> to accept, fix, <b>Enter</b>.
          </p>
          <div className="row gap">
            <button className="btn primary" disabled={!!job?.running} onClick={startPrelabel}>
              {job?.running ? "Pre-labelling…" : "Pre-label all images"}
            </button>
            {job?.running && (
              <button className="btn" onClick={() => api.cancelPrelabel(pid)}>Stop</button>
            )}
            <span className="mono muted small">
              {job?.running
                ? `${job.done}/${job.total} images · ${job.boxes} boxes`
                : job && job.total > 0
                  ? `last run: ${job.done}/${job.total} images · ${job.boxes} boxes`
                  : ""}
              {job?.images_with_suggestions ? ` · ${job.images_with_suggestions} image(s) waiting for review` : ""}
            </span>
          </div>
          {job?.running && job.total > 0 && (
            <div className="progress"><div style={{ width: `${(100 * job.done) / job.total}%` }} /></div>
          )}
          {job?.error && <p className="error">{job.error}</p>}
        </section>
      )}

      {project.mode === "assisted" && (
        <section className="panel">
          <h2>AI model for this project</h2>
          <p className="muted">
            Suggestions for labels the model below knows come from it; any other label is detected zero-shot from
            its name. Zero-shot works for everyday objects but not for specialised classes, so once some images are
            labelled, <b>train a model on your own labels</b>: it learns this project's image type and classes.
          </p>
          <div className="form">
            <label>
              Detector
              <select value={project.detector ?? ""} onChange={(e) => chooseModel(e.target.value)} disabled={!!train?.running}>
                <option value="">Generic: {models?.default ?? "COCO-pretrained"} (80 everyday classes)</option>
                {models?.models.filter((m) => m.weights !== models.default).map((m) => (
                  <option key={m.weights} value={m.weights}>
                    {m.weights}
                    {m.info ? ` · trained here on ${m.info.n_train + m.info.n_val} images · ${m.info.names.length} labels` +
                      (m.info.best_map50 != null ? ` · val mAP50 ${m.info.best_map50.toFixed(2)}` : "") : ""}
                  </option>
                ))}
              </select>
            </label>
            {project.model_info && (
              <p className="muted small mono">
                Trained {project.model_info.trained_at} on {project.model_info.n_train} images (validated on{" "}
                {project.model_info.n_val}, {project.model_info.n_boxes} boxes) · labels{" "}
                {project.model_info.names.join(", ")}
                {project.model_info.best_map50 != null && ` · validation mAP50 ${project.model_info.best_map50.toFixed(2)}`}
              </p>
            )}
          </div>
          <h3>Train on my labels</h3>
          <p className="muted small">
            Uses every image marked done ({train?.n_done ?? done} so far, at least {train?.min_images ?? 8}); 20% are
            held out to measure the model. A few minutes on a CPU for ~100 images, much faster on a GPU. You can keep
            annotating meanwhile.
          </p>
          <div className="row gap">
            <label className="check">
              Epochs{" "}
              <input type="number" min={1} max={300} value={epochs} style={{ width: 70 }}
                onChange={(e) => setEpochs(Math.max(1, Number(e.target.value) || 1))} />
            </label>
            <label className="check">
              <input type="checkbox" checked={noFlip} onChange={(e) => setNoFlip(e.target.checked)} />
              Labels depend on left/right (no mirror augmentation)
            </label>
          </div>
          <div className="row gap">
            <button className="btn primary" onClick={startTraining}
              disabled={!!train?.running || (train ? train.n_done < train.min_images : done < 8)}>
              {train?.running ? "Training…" : "Train a model on my labels"}
            </button>
            {train?.running && <button className="btn" onClick={() => api.cancelTrain(pid)}>Stop</button>}
            <span className="mono muted small">
              {train?.running
                ? `epoch ${train.epoch}/${train.epochs} · ${train.n_train} train / ${train.n_val} val images` +
                  (train.map50 != null ? ` · val mAP50 ${train.map50.toFixed(2)}` : "")
                : train?.weights
                  ? `last run: ${train.epoch} epochs · best val mAP50 ${train.best_map50?.toFixed(2) ?? "–"} → ${train.weights}`
                  : ""}
            </span>
          </div>
          {train?.running && !!train.epochs && (
            <div className="progress"><div style={{ width: `${(100 * (train.epoch ?? 0)) / train.epochs}%` }} /></div>
          )}
          {train?.error && <p className="error">{train.error}</p>}
        </section>
      )}

      <div className="two-col">
        <section className="panel">
          <h2>Export</h2>
          <div className="form">
            <label>
              Format
              <select value={format} onChange={(e) => setFormat(e.target.value)}>
                <option value="coco">COCO JSON (boxes + polygons)</option>
                <option value="yolo">YOLO detection (txt)</option>
                <option value="yolo-seg">YOLO segmentation (txt)</option>
              </select>
            </label>
            <label className="check">
              <input type="checkbox" checked={onlyDone} onChange={(e) => setOnlyDone(e.target.checked)} />
              Only images marked done
            </label>
            <a className="btn" href={api.exportUrl(pid, format, onlyDone)}>Download .zip</a>
          </div>
        </section>

        <section className="panel">
          <h2>Effort log</h2>
          {Object.keys(stats).length === 0 ? (
            <p className="muted">Time and actions are recorded each time you save an image.</p>
          ) : (
            <table className="table mono">
              <thead>
                <tr><th>mode</th><th>images</th><th>s / image</th><th>s / object</th><th>actions / image</th></tr>
              </thead>
              <tbody>
                {Object.entries(stats).map(([m, s]) => (
                  <tr key={m}>
                    <td>{m}</td><td>{s.images}</td><td>{s.seconds_per_image}</td>
                    <td>{s.seconds_per_object}</td><td>{s.actions_per_image}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      </div>

      <section className="panel">
        <h2>Settings</h2>
        <div className="form">
          <label>
            Labels
            <input value={labelsText} onChange={(e) => setLabelsText(e.target.value)} />
          </label>
          <div className="row gap">
            <button className="btn" onClick={saveLabels}>Save labels</button>
            <button className="btn" onClick={toggleMode}>
              Switch to {project.mode === "assisted" ? "manual" : "assisted"} mode
            </button>
            <button className="btn danger" onClick={remove}>Delete project</button>
          </div>
        </div>
      </section>
    </main>
  );
}
