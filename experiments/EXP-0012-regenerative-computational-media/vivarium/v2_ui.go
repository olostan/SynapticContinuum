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
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; background: var(--bg); color: var(--text); font-size: 13px; }
  header { padding: 14px 20px; border-bottom: 1px solid var(--border); background: var(--panel); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
  h1 { margin: 0; font-size: 16px; color: var(--accent); letter-spacing: 0.4px; }
  .sub { color: var(--muted); font-size: 12px; }
  main { padding: 16px 20px; max-width: 1440px; margin: 0 auto; }
  .section-title { font-size: 13px; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin: 18px 0 10px; }
  .lineage-box { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(430px, 1fr)); gap: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
  .id-title { font-size: 15px; font-weight: 700; color: #fff; }
  .badges { display: flex; gap: 6px; flex-wrap: wrap; }
  .badge { padding: 2px 7px; border-radius: 999px; font-size: 11px; border: 1px solid var(--border); background: var(--panel2); }
  .badge.ok { color: var(--ok); border-color: rgba(52,211,153,.4); }
  .badge.bad { color: var(--bad); border-color: rgba(248,113,113,.4); }
  .badge.ref { color: var(--ref); border-color: rgba(167,139,250,.4); }
  .badge.fork { color: var(--accent); border-color: rgba(56,189,248,.4); }
  .kv-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px 10px; background: var(--panel2); padding: 8px 10px; border-radius: 6px; }
  .kv .k { color: var(--muted); font-size: 11px; }
  .kv .v { color: var(--text); font-weight: 600; }
  .sparks { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .spark-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }
  .spark-hdr { display: flex; justify-content: space-between; font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  svg.spark { width: 100%; height: 36px; display: block; }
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
  freeze_morphology: '{"frozen":true}'
};

function onCtrlTypeChange(id) {
  const sel = document.getElementById('ctype_' + id);
  const inp = document.getElementById('cpay_' + id);
  if (sel && inp && DEFAULT_PAYLOADS[sel.value]) inp.value = DEFAULT_PAYLOADS[sel.value];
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
  const ctrlHTML = isRef
    ? '<div class="ctrl-locked">Reference Protection Active: interactive controls disabled on <code>role=reference</code>. Fork to experiment.</div>'
    : '<div class="ctrl-row">' +
      '<select id="ctype_' + eid + '" onchange="onCtrlTypeChange(\'' + eid + '\')">' +
      '<option value="set_law">set_law</option>' +
      '<option value="blend_law">blend_law</option>' +
      '<option value="set_modulation">set_modulation</option>' +
      '<option value="set_tempo_vs_tau">set_tempo_vs_tau</option>' +
      '<option value="freeze_plasticity">freeze_plasticity</option>' +
      '<option value="freeze_morphology">freeze_morphology</option>' +
      '</select>' +
      '<input id="cpay_' + eid + '" style="flex:1;min-width:170px;" value=\'{"law":"oja_bcm"}\'>' +
      '<button onclick="sendForkControl(\'' + eid + '\')">Dispatch</button>' +
      '</div><div class="msg" id="cmsg_' + eid + '"></div>';

  const roleCls = isRef ? 'ref' : 'fork';
  const healthCls = st.health === 'ok' ? 'ok' : 'bad';
  const lastNodes = nodesArr.length ? nodesArr[nodesArr.length - 1] : '-';
  return '<div class="card">' +
    '<div class="card-head">' +
      '<span class="id-title">' + eid + '</span>' +
      '<div class="badges">' +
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
