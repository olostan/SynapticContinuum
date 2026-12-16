package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

type apiControlRequest struct {
	IndividualID string         `json:"individual_id"`
	Type         string         `json:"type"`
	Payload      map[string]any `json:"payload"`
	CmdID        string         `json:"cmd_id,omitempty"`
	TTLSec       float64        `json:"ttl_sec,omitempty"`
	Wait         bool           `json:"wait,omitempty"`
	TimeoutSec   float64        `json:"timeout_sec,omitempty"`
}

func writeHTTPJSON(w http.ResponseWriter, statusCode int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(statusCode)
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

func newLabBenchHandler(root string) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		_, _ = w.Write([]byte(labBenchHTML))
	})

	mux.HandleFunc("/api/individuals", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeHTTPJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		ids, err := discoverIndividualIDs(root)
		if err != nil {
			writeHTTPJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}
		items := make([]InspectReport, 0, len(ids))
		for _, id := range ids {
			rep, err := collectInspectReport(root, id, 40)
			if err != nil {
				continue
			}
			items = append(items, rep)
		}
		writeHTTPJSON(w, http.StatusOK, map[string]any{
			"root":        root,
			"updated_utc": utcNowISO(),
			"count":       len(items),
			"individuals": items,
		})
	})

	mux.HandleFunc("/api/individual", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeHTTPJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		id := strings.TrimSpace(r.URL.Query().Get("id"))
		if id == "" {
			writeHTTPJSON(w, http.StatusBadRequest, map[string]string{"error": "missing ?id=<individual_id>"})
			return
		}
		rep, err := collectInspectReport(root, id, 60)
		if err != nil {
			writeHTTPJSON(w, http.StatusNotFound, map[string]string{"error": err.Error()})
			return
		}
		writeHTTPJSON(w, http.StatusOK, rep)
	})

	mux.HandleFunc("/api/lineage", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			writeHTTPJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
			return
		}
		ids, err := discoverIndividualIDs(root)
		if err != nil {
			writeHTTPJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
			return
		}
		nodes := make([]map[string]any, 0, len(ids))
		edges := make([]map[string]any, 0)
		for _, id := range ids {
			indDir := filepath.Join(root, id)
			meta, _ := readJSONFile[Meta](filepath.Join(indDir, "meta.json"))
			st := collectIndividualStatus(root, id)
			nodes = append(nodes, map[string]any{
				"id":                   id,
				"root_id":              meta.RootID,
				"parent_individual_id": meta.ParentIndividualID,
				"parent_ckpt_id":       meta.ParentCkptID,
				"role":                 meta.Role,
				"state":                st.EffectiveState,
				"health":               st.Health,
				"tick":                 st.Tick,
			})
			if meta.ParentIndividualID != nil && *meta.ParentIndividualID != "" {
				edges = append(edges, map[string]any{
					"from":    *meta.ParentIndividualID,
					"to":      id,
					"ckpt_id": meta.ParentCkptID,
				})
			}
		}
		writeHTTPJSON(w, http.StatusOK, map[string]any{
			"root":  root,
			"nodes": nodes,
			"edges": edges,
		})
	})

	mux.HandleFunc("/api/control", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			writeHTTPJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "POST required"})
			return
		}
		var req apiControlRequest
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&req); err != nil {
			writeHTTPJSON(w, http.StatusBadRequest, map[string]string{"error": "invalid JSON body: " + err.Error()})
			return
		}
		if err := validateIndividualID(req.IndividualID); err != nil {
			writeHTTPJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		meta, err := readJSONFile[Meta](filepath.Join(root, req.IndividualID, "meta.json"))
		if err != nil {
			writeHTTPJSON(w, http.StatusNotFound, map[string]string{"error": fmt.Sprintf("individual %q not found", req.IndividualID)})
			return
		}
		// Strictly fork-only interactive controls in HTTP lab bench
		if meta.Role == "reference" {
			writeHTTPJSON(w, http.StatusForbidden, map[string]string{
				"error": fmt.Sprintf("SAFETY GUARD: HTTP lab bench controls are strictly fork-only; reference individual %q cannot be mutated via UI", req.IndividualID),
			})
			return
		}
		ttl := req.TTLSec
		if ttl <= 0 {
			ttl = 300.0
		}
		timeout := req.TimeoutSec
		if math.IsNaN(timeout) || timeout <= 0 {
			timeout = 5.0
		} else if timeout > 60.0 {
			timeout = 60.0
		}
		out, err := dispatchControlCommandContext(r.Context(), root, req.IndividualID, req.Type, req.Payload, req.CmdID, ttl, req.Wait, timeout, false)
		if err != nil {
			writeHTTPJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
			return
		}
		writeHTTPJSON(w, http.StatusOK, out)
	})

	return mux
}

func runUI(globalRoot string, args []string) error {
	fs := flag.NewFlagSet("ui", flag.ContinueOnError)
	rootArg := globalRoot
	addRootFlag(fs, &rootArg)
	var addr string
	fs.StringVar(&addr, "addr", "127.0.0.1:8765", "HTTP listen address")
	if err := fs.Parse(args); err != nil {
		return err
	}
	root, err := resolveRoot(rootArg)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(root, 0o755); err != nil {
		return err
	}

	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", addr, err)
	}
	srv := &http.Server{
		Handler:           newLabBenchHandler(root),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       15 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	errCh := make(chan error, 1)
	go func() {
		fmt.Printf("Vivarium v2 Lab Bench listening on http://%s (root=%s)\n", ln.Addr().String(), root)
		if err := srv.Serve(ln); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	select {
	case <-sigCh:
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
		return nil
	case err := <-errCh:
		return err
	}
}

const labBenchHTML = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SynapticContinuum — Vivarium v2 Lab Bench</title>
<style>
  :root {
    --bg: #0b1016;
    --panel: #131b24;
    --panel2: #192330;
    --border: #253344;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --bad: #f87171;
    --ref: #a78bfa;
    --rose: #fb7185;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; background: var(--bg); color: var(--text); font-size: 13px; }
  header { padding: 14px 20px; border-bottom: 1px solid var(--border); background: var(--panel); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  h1 { margin: 0; font-size: 16px; color: var(--accent); letter-spacing: 0.4px; }
  .sub { color: var(--muted); font-size: 12px; }
  main { padding: 16px 20px; max-width: 1560px; margin: 0 auto; }
  .section-title { font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin: 18px 0 10px; }
  .lineage-box { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(520px, 1fr)); gap: 16px; }
  @media (max-width: 600px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
  .id-title { font-size: 15px; font-weight: 700; color: #fff; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; }
  .badge { padding: 2px 7px; border-radius: 999px; font-size: 11px; border: 1px solid var(--border); background: var(--panel2); }
  .badge.ok { color: var(--ok); border-color: rgba(52,211,153,.4); }
  .badge.bad { color: var(--bad); border-color: rgba(248,113,113,.4); }
  .badge.ref { color: var(--ref); border-color: rgba(167,139,250,.4); }
  .badge.fork { color: var(--accent); border-color: rgba(56,189,248,.4); }
  .badge.warn { color: var(--warn); border-color: rgba(251,191,36,.4); }
  .kv-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px 10px; background: var(--panel2); padding: 8px 10px; border-radius: 6px; }
  .kv-grid.four { grid-template-columns: repeat(4, 1fr); }
  .kv .k { color: var(--muted); font-size: 11px; }
  .kv .v { color: var(--text); font-weight: 600; }
  .sparks { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .spark-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
  .spark-hdr { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  svg.spark { width: 100%; height: 36px; display: block; }
  .cc-panel { background: var(--panel2); border: 1px solid var(--border); border-radius: 6px; padding: 9px 10px; display: flex; flex-direction: column; gap: 7px; }
  .cc-hdr { display: flex; justify-content: space-between; align-items: center; font-size: 11px; text-transform: uppercase; letter-spacing: 0.7px; color: var(--accent); border-bottom: 1px solid rgba(37,51,68,.7); padding-bottom: 4px; }
  .cc-sub { font-size: 11px; color: var(--muted); }
  table.cc-tbl { width: 100%; border-collapse: collapse; font-size: 11px; }
  table.cc-tbl th, table.cc-tbl td { text-align: left; padding: 3px 5px; border-bottom: 1px solid rgba(37,51,68,.55); }
  table.cc-tbl th { color: var(--muted); font-weight: 600; }
  .reg-row { display: flex; flex-direction: column; gap: 3px; padding: 4px 0; border-bottom: 1px solid rgba(37,51,68,.45); }
  .reg-row:last-child { border-bottom: none; }
  .reg-meta { display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 11px; }
  .law-bar { display: flex; height: 10px; width: 100%; border-radius: 4px; overflow: hidden; background: var(--bg); border: 1px solid var(--border); }
  .law-seg { height: 100%; }
  .law-legend { display: flex; flex-wrap: wrap; gap: 8px; font-size: 10px; color: var(--muted); }
  .dot { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 3px; vertical-align: middle; }
  .mod-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px 10px; }
  .mod-item { display: flex; flex-direction: column; gap: 2px; }
  .mod-lbl { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); }
  .mod-track { height: 7px; background: var(--bg); border: 1px solid var(--border); border-radius: 4px; overflow: hidden; }
  .mod-fill { height: 100%; background: var(--accent); }
  .remap-list { display: flex; flex-wrap: wrap; gap: 5px; font-size: 11px; }
  .remap-chip { background: var(--bg); border: 1px solid var(--border); border-radius: 4px; padding: 2px 6px; color: var(--muted); }
  .ctrl-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 6px; padding: 10px; }
  .ctrl-locked { color: var(--ref); font-size: 12px; }
  .ctrl-row { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; margin-top: 6px; }
  select, input, button { background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 4px; padding: 5px 8px; font-family: inherit; font-size: 12px; }
  button { background: #1d4ed8; border-color: #2563eb; color: #fff; cursor: pointer; }
  button:hover { background: #2563eb; }
  .msg { font-size: 11px; margin-top: 6px; color: var(--ok); word-break: break-word; }
  .msg.err { color: var(--bad); }
  .tree-row { display: flex; align-items: center; gap: 10px; padding: 4px 0; }
</style>
</head>
<body>
<header>
  <div>
    <h1>SynapticContinuum — Vivarium v2 Live Lab Bench</h1>
    <div class="sub" id="metaLine">Loading...</div>
  </div>
  <div class="ctrl-row" style="margin:0;">
    <button onclick="refreshAll()">Refresh Now</button>
  </div>
</header>
<main>
  <div class="section-title">Fork Lineage Tree</div>
  <div class="lineage-box" id="lineageBox">Loading lineage...</div>

  <div class="section-title">Developing Individuals &amp; Fork-Only Controls</div>
  <div class="grid" id="cardsGrid">Loading individuals...</div>
</main>
<script>
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmtNum(v, d=3) {
  return (v === null || v === undefined || Number.isNaN(v)) ? '-' : Number(v).toFixed(d);
}
function sparkSVG(vals, stroke) {
  if (!vals || vals.length === 0) return '<svg class="spark"></svg>';
  const w = 180, h = 36, pad = 3;
  let min = Math.min(...vals), max = Math.max(...vals);
  if (min === max) { min -= 0.5; max += 0.5; }
  const pts = vals.map((v, i) => {
    const x = vals.length === 1 ? w/2 : pad + (i / (vals.length - 1)) * (w - 2*pad);
    const y = h - pad - ((v - min) / (max - min)) * (h - 2*pad);
    return x.toFixed(1) + ',' + y.toFixed(1);
  }).join(' ');
  return '<svg class="spark" viewBox="0 0 ' + w + ' ' + h + '" preserveAspectRatio="none"><polyline fill="none" stroke="' + stroke + '" stroke-width="1.8" points="' + pts + '"/></svg>';
}

function renderLineage(lin) {
  const nodes = lin.nodes || [];
  if (nodes.length === 0) return '<span class="sub">No individuals registered.</span>';
  const byParent = {};
  const roots = [];
  for (const n of nodes) {
    if (!n.parent_individual_id) roots.push(n);
    else {
      byParent[n.parent_individual_id] = byParent[n.parent_individual_id] || [];
      byParent[n.parent_individual_id].push(n);
    }
  }
  function walk(n, depth) {
    const indent = '&nbsp;&nbsp;'.repeat(depth * 2) + (depth > 0 ? '└─ ' : '');
    const ck = n.parent_ckpt_id ? ' <span class="sub">(from ' + esc(n.parent_ckpt_id) + ')</span>' : '';
    const roleCls = n.role === 'reference' ? 'ref' : 'fork';
    const healthCls = n.health === 'ok' ? 'ok' : 'bad';
    let html = '<div class="tree-row">' + indent + '<strong>' + esc(n.id) + '</strong> ' +
      '<span class="badge ' + roleCls + '">' + esc(n.role || '-') + '</span> ' +
      '<span class="badge ' + healthCls + '">' + esc(n.state) + '</span> ' +
      '<span class="sub">tick=' + esc(n.tick ?? '-') + '</span>' + ck + '</div>';
    for (const ch of (byParent[n.id] || [])) html += walk(ch, depth + 1);
    return html;
  }
  return roots.map(r => walk(r, 0)).join('');
}

const DEFAULT_PAYLOADS = {
  set_law: '{"law":"oja_bcm"}',
  blend_law: '{"target_law":"predictive_hebb","alpha":0.35}',
  set_modulation: '{"gain":1.25,"bias":0.0}',
  set_tempo_vs_tau: '{"tempo_vs_tau":1.5}',
  freeze_plasticity: '{"frozen":true}',
  freeze_morphology: '{"frozen":true}',
  attach_organ: '{"role":"associative","name":"assoc_v2"}',
  detach_organ: '{"port_id":1}',
  inspect_summary: '{}'
};

const ctrlDrafts = {};
function saveCtrlDraft(id) {
  const sel = document.getElementById('ctype_' + id);
  const inp = document.getElementById('cpay_' + id);
  const msg = document.getElementById('cmsg_' + id);
  if (sel && inp) {
    ctrlDrafts[id] = {
      type: sel.value,
      pay: inp.value,
      msgText: msg ? msg.textContent : '',
      msgCls: msg ? msg.className : 'msg'
    };
  }
}

function onCtrlTypeChange(id) {
  const sel = document.getElementById('ctype_' + id);
  const inp = document.getElementById('cpay_' + id);
  if (sel && inp && DEFAULT_PAYLOADS[sel.value] !== undefined) inp.value = DEFAULT_PAYLOADS[sel.value];
  saveCtrlDraft(id);
}

async function sendForkControl(id) {
  const sel = document.getElementById('ctype_' + id);
  const inp = document.getElementById('cpay_' + id);
  const msg = document.getElementById('cmsg_' + id);
  let payload = {};
  try {
    payload = JSON.parse(inp.value || '{}');
  } catch (e) {
    msg.className = 'msg err';
    msg.textContent = 'Invalid JSON payload: ' + e.message;
    saveCtrlDraft(id);
    return;
  }
  try {
    const res = await fetch('/api/control', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({individual_id: id, type: sel.value, payload})
    });
    const data = await res.json();
    if (!res.ok) {
      msg.className = 'msg err';
      msg.textContent = data.error || ('HTTP ' + res.status);
    } else {
      msg.className = 'msg';
      msg.textContent = 'Enqueued ' + data.cmd_id + ' (' + sel.value + ')';
    }
  } catch (e) {
    msg.className = 'msg err';
    msg.textContent = e.message;
  }
  saveCtrlDraft(id);
}

const TRAJ_STATUS_NAMES = ['EMPTY', 'ACTIVE', 'INTERRUPTED', 'CONVERGED', 'DORMANT', 'CONSOLIDATED', 'DEAD_END'];
function fmtTrajStatus(st) {
  if (typeof st === 'number') return TRAJ_STATUS_NAMES[st] || String(st);
  return String(st || '-');
}
const ORGAN_ROLE_NAMES = ['none', 'sensory', 'associative', 'expressive'];
function fmtOrganRole(r) {
  if (typeof r === 'number') return ORGAN_ROLE_NAMES[r] || String(r);
  return String(r || 'none').toLowerCase();
}
const LAW_META = [
  { key: 'L0', label: 'L0 FAST_SENS', color: '#38bdf8' },
  { key: 'L1', label: 'L1 PHASE_BIND', color: '#a78bfa' },
  { key: 'L2', label: 'L2 PRED_CODE', color: '#34d399' },
  { key: 'L3', label: 'L3 CONSOL_SLOW', color: '#fbbf24' },
  { key: 'L4', label: 'L4 RETRO_CREDIT', color: '#fb7185' }
];
const MOD_KEYS = [
  { key: 'surprise', color: '#f87171' },
  { key: 'novelty', color: '#38bdf8' },
  { key: 'salience', color: '#fbbf24' },
  { key: 'consol_drive', color: '#34d399' },
  { key: 'uncertainty', color: '#a78bfa' },
  { key: 'habituation', color: '#fb7185' }
];

function renderContinuumPanels(snap) {
  if (!snap || typeof snap !== 'object') return '';
  const m = snap.metrics || snap;
  const trajs = (snap.trajectories || snap.recent_trajectories || []).slice(0, 8);
  const remaps = (snap.remaps || snap.recent_remaps || []).slice(-6).reverse();
  const regions = (snap.regions || []).slice(0, 4);
  const organsRaw = snap.organs || [];
  const organs = organsRaw.filter(o => o && (o.attached === true || (o.attached !== false && (o.name || (o.role && o.role !== 'NONE' && o.role !== 0)))));
  const gmRaw = snap.global_mod || [];
  const gmVals = Array.isArray(gmRaw)
    ? MOD_KEYS.map((_, i) => Number(gmRaw[i] ?? 0))
    : MOD_KEYS.map(mk => Number(gmRaw[mk.key] ?? 0));

  const trajRows = trajs.length
    ? trajs.map(t => {
        const rev = t.revisions ?? t.revision_count ?? 0;
        const br = t.branched_from ?? t.branched_from_act_id ?? 0;
        return '<tr><td>#' + esc(t.traj_id ?? '-') + '</td><td>' + esc(fmtTrajStatus(t.status)) + '</td><td>' + esc(t.length ?? 0) + '</td><td>' + esc(rev) + '</td><td>' + esc(br) + '</td></tr>';
      }).join('')
    : '<tr><td colspan="5" class="cc-sub">No active trajectories recorded.</td></tr>';

  const trajPanel =
    '<div class="cc-panel">' +
      '<div class="cc-hdr"><span>Trajectory DAG &amp; Retrospective</span><span class="cc-sub">acts=' + esc(m.total_activations ?? 0) + '</span></div>' +
      '<div class="kv-grid four">' +
        '<div class="kv"><div class="k">Active / Int</div><div class="v">' + esc(m.active_trajectories ?? 0) + ' / ' + esc(m.interrupted_trajectories ?? 0) + '</div></div>' +
        '<div class="kv"><div class="k">React / Conv</div><div class="v">' + esc(m.reactivated_trajectories ?? 0) + ' / ' + esc(m.converged_trajectories ?? 0) + '</div></div>' +
        '<div class="kv"><div class="k">Retro Rev / Alt</div><div class="v">' + esc(m.retrospective_revisions ?? 0) + ' / ' + esc(m.alternative_branches ?? 0) + '</div></div>' +
        '<div class="kv"><div class="k">Quiet Recomb</div><div class="v">' + esc(m.quiet_recombinations ?? 0) + '</div></div>' +
      '</div>' +
      '<table class="cc-tbl"><thead><tr><th>traj_id</th><th>status</th><th>length</th><th>revisions</th><th>branched_from</th></tr></thead><tbody>' + trajRows + '</tbody></table>' +
    '</div>';

  const remapHTML = remaps.length
    ? remaps.map(rm => '<span class="remap-chip">n' + esc(rm.old_node_id ?? '?') + '→n' + esc(rm.new_node_id ?? '?') + ' (g' + esc(rm.from_geom_version ?? '?') + '→' + esc(rm.to_geom_version ?? '?') + ' @t' + esc(rm.tick ?? '?') + ')</span>').join('')
    : '<span class="cc-sub">No NodeRemap tombstones.</span>';

  const segSent = m.seg_messages_sent ?? 0;
  const segDeliv = m.seg_messages_delivered ?? 0;
  const segQ = snap.seg_q_count ?? snap.seg_queue_depth ?? snap.pending_seg_messages ?? (snap.seg_messages ? snap.seg_messages.length : 0);

  const morphoPanel =
    '<div class="cc-panel">' +
      '<div class="cc-hdr"><span>Morphology, Geometry &amp; Remaps</span><span class="cc-sub">seg_msg ' + esc(segSent) + '/' + esc(segDeliv) + ' (q=' + esc(segQ) + ')</span></div>' +
      '<div class="kv-grid four">' +
        '<div class="kv"><div class="k">Act / Tent</div><div class="v">' + esc(m.active_nodes ?? 0) + ' / ' + esc(m.tentative_nodes ?? 0) + '</div></div>' +
        '<div class="kv"><div class="k">Dorm / Tomb</div><div class="v">' + esc(m.dormant_nodes ?? 0) + ' / ' + esc(m.tombstone_nodes ?? 0) + '</div></div>' +
        '<div class="kv"><div class="k">Spl / Mrg / Prn</div><div class="v">' + esc(m.splits ?? 0) + ' / ' + esc(m.merges ?? 0) + ' / ' + esc(m.prunes ?? 0) + '</div></div>' +
        '<div class="kv"><div class="k">DimExp</div><div class="v">' + esc(m.dim_expansions ?? 0) + '</div></div>' +
        '<div class="kv"><div class="k">Mean Local Dim</div><div class="v">' + fmtNum(m.mean_local_dim, 2) + '</div></div>' +
        '<div class="kv"><div class="k">Effective Rank</div><div class="v">' + fmtNum(m.effective_rank, 2) + '</div></div>' +
        '<div class="kv"><div class="k">Diversity Ent</div><div class="v">' + fmtNum(m.diversity_entropy, 3) + '</div></div>' +
        '<div class="kv"><div class="k">Active Edges</div><div class="v">' + esc(m.active_edges ?? 0) + '</div></div>' +
      '</div>' +
      '<div class="remap-list"><span class="cc-sub" style="align-self:center;">NodeRemaps:</span>' + remapHTML + '</div>' +
    '</div>';

  const regRows = regions.length
    ? regions.map((reg, idx) => {
        const rid = reg.region_id ?? idx;
        const isFixed = Boolean(reg.investigator_fixed || reg.mode === 'fixed');
        const modeCls = isFixed ? 'warn' : 'ok';
        const modeTxt = isFixed ? 'fixed' : 'learned';
        const mix = Array.isArray(reg.law_mix) ? reg.law_mix : [0,0,0,0,0];
        const sumMix = mix.reduce((a, b) => a + Math.max(0, Number(b || 0)), 0) || 1;
        const bars = LAW_META.map((lm, i) => {
          const val = Math.max(0, Number(mix[i] ?? 0));
          const pct = (val / sumMix) * 100;
          return '<div class="law-seg" title="' + lm.label + ': ' + fmtNum(val, 3) + '" style="width:' + pct.toFixed(1) + '%;background:' + lm.color + ';"></div>';
        }).join('');
        const mixNums = LAW_META.map((lm, i) => lm.key + ':' + fmtNum(mix[i] ?? 0, 2)).join(' ');
        return '<div class="reg-row">' +
          '<div class="reg-meta">' +
            '<span><strong>R' + esc(rid) + '</strong> <span class="badge ' + modeCls + '">' + modeTxt + '</span></span>' +
            '<span class="cc-sub">omega=' + fmtNum(reg.omega, 2) + ' | tau_sens=' + fmtNum(reg.tau_sens, 2) + ' | ' + mixNums + '</span>' +
          '</div>' +
          '<div class="law-bar">' + bars + '</div>' +
        '</div>';
      }).join('')
    : '<div class="cc-sub">No region telemetry in snapshot.</div>';

  const legendHTML = '<div class="law-legend">' + LAW_META.map(lm => '<span><i class="dot" style="background:' + lm.color + ';"></i>' + lm.label + '</span>').join('') + '</div>';
  const regionPanel =
    '<div class="cc-panel">' +
      '<div class="cc-hdr"><span>Overlapping Regions &amp; Local Laws</span>' + legendHTML + '</div>' +
      regRows +
    '</div>';

  const modBars = MOD_KEYS.map((mk, i) => {
    const v = Math.max(0, gmVals[i] || 0);
    const pct = Math.min(100, (v / 2.0) * 100);
    return '<div class="mod-item">' +
      '<div class="mod-lbl"><span>' + mk.key + '</span><span>' + fmtNum(v, 3) + '</span></div>' +
      '<div class="mod-track"><div class="mod-fill" style="width:' + pct.toFixed(1) + '%;background:' + mk.color + ';"></div></div>' +
    '</div>';
  }).join('');

  const organRows = organs.length
    ? organs.map(o => '<tr>' +
        '<td>' + esc(fmtOrganRole(o.role)) + '</td>' +
        '<td>' + esc(o.name || '-') + '</td>' +
        '<td>' + fmtNum(o.trust_weight, 3) + '</td>' +
        '<td>' + esc(o.emit_count ?? 0) + '</td>' +
        '<td>' + esc(o.consult_count ?? 0) + '</td>' +
        '<td>' + esc(o.quiet_ticks ?? 0) + '</td>' +
      '</tr>').join('')
    : '<tr><td colspan="6" class="cc-sub">No attached organ ports.</td></tr>';

  const modOrganPanel =
    '<div class="cc-panel">' +
      '<div class="cc-hdr"><span>6D Modulation &amp; Organ Ports</span><span class="cc-sub">attached=' + organs.length + '</span></div>' +
      '<div class="mod-grid">' + modBars + '</div>' +
      '<table class="cc-tbl"><thead><tr><th>role</th><th>name</th><th>trust</th><th>emits</th><th>consults</th><th>quiet_ticks</th></tr></thead><tbody>' + organRows + '</tbody></table>' +
    '</div>';

  return trajPanel + morphoPanel + regionPanel + modOrganPanel;
}

function renderCard(rep) {
  const st = rep.status || {};
  const ms = rep.morphology_stats || {};
  const ts = rep.telemetry_summary || {};
  const tail = rep.telemetry_tail || [];
  const meanAct = tail.map(r => r.mean_act);
  const maxAct = tail.map(r => r.max_abs_act);
  const nodesArr = tail.filter(r => r.num_nodes !== undefined && r.num_nodes !== null).map(r => r.num_nodes);
  const primArr = tail.filter(r => r.primary_metric !== undefined && r.primary_metric !== null).map(r => r.primary_metric);

  const isRef = (st.role === 'reference');
  const eid = esc(rep.individual_id);
  const draft = ctrlDrafts[rep.individual_id] || null;
  const selType = (draft && DEFAULT_PAYLOADS[draft.type] !== undefined) ? draft.type : 'set_law';
  const payVal = draft ? draft.pay : DEFAULT_PAYLOADS[selType];
  const opts = [
    'set_law', 'blend_law', 'set_modulation', 'set_tempo_vs_tau',
    'freeze_plasticity', 'freeze_morphology', 'attach_organ', 'detach_organ', 'inspect_summary'
  ].map(op => '<option value="' + op + '"' + (op === selType ? ' selected' : '') + '>' + op + '</option>').join('');

  const ctrlHTML = isRef
    ? '<div class="ctrl-locked">Reference Protection Active: interactive controls disabled on <code>role=reference</code>. Fork to experiment.</div>'
    : '<div class="ctrl-row">' +
      '<select id="ctype_' + eid + '" onchange="onCtrlTypeChange(\'' + eid + '\')">' + opts + '</select>' +
      '<input id="cpay_' + eid + '" oninput="saveCtrlDraft(\'' + eid + '\')" style="flex:1;min-width:170px;" value="' + esc(payVal) + '">' +
      '<button onclick="sendForkControl(\'' + eid + '\')">Dispatch</button>' +
      '</div><div class="' + esc(draft ? draft.msgCls : 'msg') + '" id="cmsg_' + eid + '">' + esc(draft ? draft.msgText : '') + '</div>';

  const roleCls = isRef ? 'ref' : 'fork';
  const healthCls = st.health === 'ok' ? 'ok' : 'bad';
  const lastNodes = nodesArr.length ? nodesArr[nodesArr.length - 1] : '-';
  const ccHTML = renderContinuumPanels(rep.continuum_snapshot);
  const ccBadge = rep.continuum_snapshot ? '<span class="badge ok">ContinuumCore</span>' : '';

  return '<div class="card">' +
    '<div class="card-head">' +
      '<span class="id-title">' + eid + '</span>' +
      '<div class="badges">' +
        ccBadge +
        '<span class="badge ' + roleCls + '">' + esc(st.role || '-') + '</span>' +
        '<span class="badge ' + healthCls + '">' + esc(st.effective_state || '-') + ' (' + esc(st.health || '-') + ')</span>' +
      '</div>' +
    '</div>' +
    '<div class="kv-grid">' +
      '<div class="kv"><div class="k">Tick</div><div class="v">' + esc(st.tick ?? '-') + '</div></div>' +
      '<div class="kv"><div class="k">Nodes / Edges</div><div class="v">' + esc(ms.node_count ?? '-') + ' / ' + esc(ms.edge_count ?? '-') + '</div></div>' +
      '<div class="kv"><div class="k">Eff Rank / Dim</div><div class="v">' + fmtNum(ms.effective_rank, 2) + ' / ' + fmtNum(ms.mean_local_dim, 2) + '</div></div>' +
      '<div class="kv"><div class="k">Active Law</div><div class="v">' + esc(ms.active_law || 'default') + '</div></div>' +
      '<div class="kv"><div class="k">Tempo/Tau | Mod</div><div class="v">' + fmtNum(ms.tempo_vs_tau, 2) + ' | ' + fmtNum(ms.modulation_gain, 2) + '</div></div>' +
      '<div class="kv"><div class="k">Drops / Chunks</div><div class="v">' + esc(ts.dropped_records ?? 0) + ' / ' + (rep.telemetry_chunks || []).length + '</div></div>' +
    '</div>' +
    '<div class="sparks">' +
      '<div class="spark-box"><div class="spark-hdr"><span>mean_act</span><span>' + fmtNum(meanAct[meanAct.length - 1], 4) + '</span></div>' + sparkSVG(meanAct, '#38bdf8') + '</div>' +
      '<div class="spark-box"><div class="spark-hdr"><span>max_abs_act</span><span>' + fmtNum(maxAct[maxAct.length - 1], 4) + '</span></div>' + sparkSVG(maxAct, '#fbbf24') + '</div>' +
      '<div class="spark-box"><div class="spark-hdr"><span>num_nodes</span><span>' + esc(lastNodes) + '</span></div>' + sparkSVG(nodesArr, '#34d399') + '</div>' +
      '<div class="spark-box"><div class="spark-hdr"><span>primary_metric</span><span>' + fmtNum(primArr[primArr.length - 1], 4) + '</span></div>' + sparkSVG(primArr, '#a78bfa') + '</div>' +
    '</div>' +
    ccHTML +
    '<div class="ctrl-box">' + ctrlHTML + '</div>' +
  '</div>';
}

let refreshing = false;
async function refreshAll() {
  if (refreshing) return;
  refreshing = true;
  try {
    const [indsRes, linRes] = await Promise.all([fetch('/api/individuals'), fetch('/api/lineage')]);
    const inds = await indsRes.json();
    const lin = await linRes.json();
    for (const ind of (inds.individuals || [])) saveCtrlDraft(ind.individual_id);
    document.getElementById('metaLine').textContent = 'Root: ' + inds.root + ' | Individuals: ' + inds.count + ' | Updated: ' + inds.updated_utc;
    document.getElementById('lineageBox').innerHTML = renderLineage(lin);
    document.getElementById('cardsGrid').innerHTML = (inds.individuals || []).length
      ? inds.individuals.map(renderCard).join('')
      : '<div class="sub">No individuals initialized yet.</div>';
  } catch (e) {
    document.getElementById('metaLine').textContent = 'Refresh error: ' + e.message;
  } finally {
    refreshing = false;
  }
}
refreshAll();
setInterval(refreshAll, 4000);
</script>
</body>
</html>
`
