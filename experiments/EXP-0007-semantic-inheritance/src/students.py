"""Student architectures (S0, S1, S2, S3) and causal interventions (I0-I5) in MLX.

Zero calls to any pretrained LLM or feature extractor are allowed here.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional
import numpy as np
import mlx.core as mx
import mlx.nn as nn


NUM_OUTCOMES = 4
SENSOR_DIM = 8 + 6 + 3 + 2  # 19


def count_params(model: nn.Module) -> int:
    total = 0
    for _, v in model.parameters().items():
        if isinstance(v, mx.array):
            total += v.size
        elif isinstance(v, dict):
            for sv in v.values():
                if isinstance(sv, mx.array):
                    total += sv.size
        elif isinstance(v, list):
            for sv in v:
                if isinstance(sv, mx.array):
                    total += sv.size
    return total


def _flatten_params(tree) -> int:
    if isinstance(tree, mx.array):
        return int(tree.size)
    if isinstance(tree, dict):
        return sum(_flatten_params(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(_flatten_params(v) for v in tree)
    return 0


class ContextualLookupS0:
    """S0: Non-parametric cosine-similarity episodic / training lookup baseline."""

    def __init__(self, temperature: float = 0.2):
        self.temperature = temperature

    def predict_t1(
        self,
        train_feats: np.ndarray,
        train_labels: np.ndarray,
        eval_feats: np.ndarray,
    ) -> np.ndarray:
        """Return class probability matrix (N_eval, NUM_OUTCOMES) via cosine-weighted kNN."""
        tr_n = train_feats / (np.linalg.norm(train_feats, axis=1, keepdims=True) + 1e-8)
        ev_n = eval_feats / (np.linalg.norm(eval_feats, axis=1, keepdims=True) + 1e-8)
        sim = ev_n @ tr_n.T  # (N_eval, N_train)
        logits = sim / self.temperature
        logits = logits - logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w = w / (w.sum(axis=1, keepdims=True) + 1e-8)
        probs = np.zeros((len(eval_feats), NUM_OUTCOMES), dtype=np.float32)
        for c in range(NUM_OUTCOMES):
            mask = (train_labels == c).astype(np.float32)
            probs[:, c] = (w * mask[None, :]).sum(axis=1)
        return np.clip(probs, 1e-6, 1.0)

    def predict_t2_episode(
        self,
        ep_feats: np.ndarray,       # (T, D)
        ep_outcomes: np.ndarray,    # (T-1,) observed outcomes for phase1+phase2
        ep_dts: np.ndarray,         # (T,)
        recency_decay: float = 0.05,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Step-by-step causal episodic lookup. Returns (step_probs (T, C), probe_probs (C,))."""
        T = len(ep_feats)
        step_probs = np.full((T, NUM_OUTCOMES), 1.0 / NUM_OUTCOMES, dtype=np.float32)
        mem_k: List[np.ndarray] = []
        mem_v: List[int] = []
        mem_t: List[float] = []
        cur_t = 0.0
        for t in range(T):
            cur_t += float(ep_dts[t])
            q = ep_feats[t] / (np.linalg.norm(ep_feats[t]) + 1e-8)
            if mem_k:
                K = np.stack(mem_k, axis=0)
                sims = (K @ q) / self.temperature
                ages = cur_t - np.array(mem_t, dtype=np.float32)
                sims = sims - recency_decay * ages
                sims = sims - sims.max()
                w = np.exp(sims)
                w = w / (w.sum() + 1e-8)
                p = np.zeros(NUM_OUTCOMES, dtype=np.float32)
                for wi, vi in zip(w, mem_v):
                    p[vi] += wi
                step_probs[t] = np.clip(p, 1e-6, 1.0)
            if t < T - 1:
                mem_k.append(q)
                mem_v.append(int(ep_outcomes[t]))
                mem_t.append(cur_t)
        return step_probs, step_probs[-1]


class GRUCell(nn.Module):
    """Standard single-step GRU cell in MLX."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.x2h = nn.Linear(input_size, 3 * hidden_size)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size)

    def __call__(self, x: mx.array, h: mx.array) -> mx.array:
        gx = self.x2h(x)
        gh = self.h2h(h)
        H = self.hidden_size
        rx, zx, nx = gx[:, :H], gx[:, H : 2 * H], gx[:, 2 * H :]
        rh, zh, nh = gh[:, :H], gh[:, H : 2 * H], gh[:, 2 * H :]
        r = mx.sigmoid(rx + rh)
        z = mx.sigmoid(zx + zh)
        n = mx.tanh(nx + r * nh)
        return (1.0 - z) * n + z * h


class InputProjector(nn.Module):
    """Projects (optional frozen feature + sensor code) into compact d_proj space."""

    def __init__(self, feat_dim: int, sensor_dim: int, d_proj: int, use_feat: bool = True):
        super().__init__()
        self.use_feat = use_feat
        in_dim = (feat_dim + sensor_dim) if use_feat else sensor_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_proj),
            nn.LayerNorm(d_proj),
            nn.Tanh(),
        )

    def __call__(self, feat: mx.array, sensor: mx.array) -> mx.array:
        x = mx.concatenate([feat, sensor], axis=-1) if self.use_feat else sensor
        return self.net(x)


class TimeAwareGRUStudent(nn.Module):
    """S1: Time-aware GRU baseline with matched input projection and capacity."""

    def __init__(self, feat_dim: int, d_proj: int = 64, d_hidden: int = 64, use_feat: bool = True):
        super().__init__()
        self.d_hidden = d_hidden
        self.proj = InputProjector(feat_dim, SENSOR_DIM, d_proj, use_feat=use_feat)
        # Input to GRU: z_t (d_proj) + [dt, log(1+dt)] (2) + prev_outcome_onehot (5: 4 outcomes + none)
        gru_in = d_proj + 2 + (NUM_OUTCOMES + 1)
        self.gru = GRUCell(gru_in, d_hidden)
        self.head = nn.Linear(d_hidden, NUM_OUTCOMES)

    def forward_t1(self, feat: mx.array, sensor: mx.array) -> mx.array:
        B = sensor.shape[0]
        z = self.proj(feat, sensor)
        dt_feat = mx.zeros((B, 2))
        prev_y = mx.zeros((B, NUM_OUTCOMES + 1))
        prev_y = prev_y.at[:, NUM_OUTCOMES].add(1.0)  # "none" token
        h = mx.zeros((B, self.d_hidden))
        h = self.gru(mx.concatenate([z, dt_feat, prev_y], axis=-1), h)
        return self.head(h)

    def forward_t2_episode(
        self,
        feats: mx.array,       # (B, T, D)
        sensors: mx.array,     # (B, T, S)
        dts: mx.array,         # (B, T)
        outcomes: mx.array,    # (B, T-1) int32
    ) -> mx.array:
        """Returns logits of shape (B, T, NUM_OUTCOMES)."""
        B, T, _ = sensors.shape
        h = mx.zeros((B, self.d_hidden))
        logits_list = []
        prev_y = mx.zeros((B, NUM_OUTCOMES + 1))
        prev_y = prev_y.at[:, NUM_OUTCOMES].add(1.0)
        for t in range(T):
            z = self.proj(feats[:, t, :], sensors[:, t, :])
            dt = dts[:, t : t + 1]
            dt_feat = mx.concatenate([dt, mx.log1p(mx.maximum(dt, 0.0))], axis=-1)
            h = self.gru(mx.concatenate([z, dt_feat, prev_y], axis=-1), h)
            logits_list.append(self.head(h))
            if t < T - 1:
                y_idx = outcomes[:, t]
                one_hot = mx.zeros((B, NUM_OUTCOMES + 1))
                # build one-hot via equality
                cls_ids = mx.arange(NUM_OUTCOMES + 1)[None, :]
                prev_y = (y_idx[:, None] == cls_ids).astype(mx.float32)
        return mx.stack(logits_list, axis=1)


class PersistentAssociativeStudent(nn.Module):
    """S2 / S3: Persistent associative learner with multi-timescale trace & learned modulation.

    When `reciprocal_feedback=True` (S2):
      retrieved content `ret_t` updates BOTH `h_{t+1}` and `m_{t+1}` (and `m_t` gates retrieval).
    When `reciprocal_feedback=False` (S3 ablation):
      `ret_t` is only concatenated at readout, NOT fed back into `h` or `m`.
    """

    def __init__(
        self,
        feat_dim: int,
        d_proj: int = 64,
        d_hidden: int = 48,
        d_mod: int = 16,
        use_feat: bool = True,
        reciprocal_feedback: bool = True,
    ):
        super().__init__()
        self.d_proj = d_proj
        self.d_hidden = d_hidden
        self.d_mod = d_mod
        self.reciprocal_feedback = reciprocal_feedback
        self.proj = InputProjector(feat_dim, SENSOR_DIM, d_proj, use_feat=use_feat)

        # Multi-timescale trace decay rates (2 timescales per proj dim -> 2 * d_proj)
        self.log_tau = mx.array(np.log([1.5, 8.0]).astype(np.float32))
        self.ret_dim = d_proj + NUM_OUTCOMES + 1
        self.mem_val_proj = nn.Linear(d_proj + NUM_OUTCOMES + 1, self.ret_dim)

        # Modulator update: takes [m_t, h_t, z_t, prev_y, ret_in]
        mod_in = d_mod + d_hidden + d_proj + (NUM_OUTCOMES + 1) + self.ret_dim
        self.mod_cell = nn.Linear(mod_in, d_mod)
        # Retrieval temperature / salience gate from modulator
        self.mod_to_temp = nn.Linear(d_mod, 1)
        self.mod_to_gain = nn.Linear(d_mod, d_hidden)

        # State update: takes [z_t, r_fast, r_slow, dt_feat, prev_y, ret_in]
        state_in = d_proj + 2 * d_proj + 2 + (NUM_OUTCOMES + 1) + self.ret_dim
        self.state_gru = GRUCell(state_in, d_hidden)

        # Readout: [h_t, ret_t, m_t]
        self.head = nn.Linear(d_hidden + self.ret_dim + d_mod, NUM_OUTCOMES)

    def _retrieve(
        self,
        z: mx.array,             # (B, d_proj)
        mem_keys: List[mx.array],
        mem_vals: List[mx.array],
        m: mx.array,             # (B, d_mod)
    ) -> mx.array:
        B = z.shape[0]
        if not mem_keys:
            return mx.zeros((B, self.ret_dim))
        K = mx.stack(mem_keys, axis=1)  # (B, M, d_proj)
        V = mx.stack(mem_vals, axis=1)  # (B, M, ret_dim)
        # Cosine similarity
        z_n = z / (mx.linalg.norm(z, axis=-1, keepdims=True) + 1e-6)
        K_n = K / (mx.linalg.norm(K, axis=-1, keepdims=True) + 1e-6)
        sim = mx.sum(K_n * z_n[:, None, :], axis=-1)  # (B, M)
        # Modulator-controlled inverse temperature (bounded positive)
        beta = nn.softplus(self.mod_to_temp(m)) + 1.0  # (B, 1)
        attn = mx.softmax(sim * beta, axis=-1)         # (B, M)
        ret = mx.sum(attn[:, :, None] * V, axis=1)     # (B, ret_dim)
        return ret

    def forward_t1(self, feat: mx.array, sensor: mx.array) -> mx.array:
        B = sensor.shape[0]
        z = self.proj(feat, sensor)
        r_fast = z
        r_slow = z
        dt_feat = mx.zeros((B, 2))
        prev_y = mx.zeros((B, NUM_OUTCOMES + 1))
        prev_y = prev_y.at[:, NUM_OUTCOMES].add(1.0)
        h = mx.zeros((B, self.d_hidden))
        m = mx.zeros((B, self.d_mod))
        ret = mx.zeros((B, self.ret_dim))
        h = self.state_gru(mx.concatenate([z, r_fast, r_slow, dt_feat, prev_y, ret], axis=-1), h)
        return self.head(mx.concatenate([h, ret, m], axis=-1))

    def forward_t2_episode(
        self,
        feats: mx.array,       # (B, T, D)
        sensors: mx.array,     # (B, T, S)
        dts: mx.array,         # (B, T)
        outcomes: mx.array,    # (B, T-1)
        intervention: Optional[dict] = None,
    ) -> Tuple[mx.array, Dict[str, mx.array]]:
        """Run episode and optionally apply intervention right before final probe (t = T-1).

        intervention dict may contain:
          - mode: 'sham' | 'retrieval_replacement' | 'modulation_ablation' | 'history_transplant' | 'feedback_off'
          - donor_state: dict from another episode (for history_transplant or retrieval_replacement)
        Returns (logits (B, T, C), final_state_dict).
        """
        B, T, _ = sensors.shape
        h = mx.zeros((B, self.d_hidden))
        r_fast = mx.zeros((B, self.d_proj))
        r_slow = mx.zeros((B, self.d_proj))
        m = mx.zeros((B, self.d_mod))
        mem_keys: List[mx.array] = []
        mem_vals: List[mx.array] = []
        logits_list = []

        cls_ids = mx.arange(NUM_OUTCOMES + 1)[None, :]
        prev_y = mx.zeros((B, NUM_OUTCOMES + 1))
        prev_y = prev_y.at[:, NUM_OUTCOMES].add(1.0)

        tau_fast = mx.exp(self.log_tau[0])
        tau_slow = mx.exp(self.log_tau[1])

        saved_pre_probe = {}
        for t in range(T):
            is_probe = (t == T - 1)
            if is_probe and intervention is not None:
                mode = intervention.get("mode", "none")
                if mode == "sham":
                    h = mx.array(h)
                    m = mx.array(m)
                    r_fast = mx.array(r_fast)
                    r_slow = mx.array(r_slow)
                elif mode == "modulation_ablation":
                    m = mx.zeros_like(m)
                elif mode == "history_transplant":
                    ds = intervention["donor_state"]
                    h = ds["h"]
                    r_fast = ds["r_fast"]
                    r_slow = ds["r_slow"]
                    m = ds["m"]
                    mem_keys = ds["mem_keys"]
                    mem_vals = ds["mem_vals"]

            z = self.proj(feats[:, t, :], sensors[:, t, :])
            dt = dts[:, t : t + 1]
            dt_pos = mx.maximum(dt, 0.0)
            a_fast = mx.exp(-dt_pos / tau_fast)
            a_slow = mx.exp(-dt_pos / tau_slow)
            r_fast = a_fast * r_fast + (1.0 - a_fast) * z
            r_slow = a_slow * r_slow + (1.0 - a_slow) * z

            ret = self._retrieve(z, mem_keys, mem_vals, m)
            if is_probe and intervention is not None:
                mode = intervention.get("mode", "none")
                if mode == "retrieval_replacement":
                    donor_ret = intervention["donor_ret"]
                    # Match norm of original ret
                    orig_norm = mx.linalg.norm(ret, axis=-1, keepdims=True) + 1e-6
                    don_norm = mx.linalg.norm(donor_ret, axis=-1, keepdims=True) + 1e-6
                    ret = donor_ret * (orig_norm / don_norm)

            use_fb = self.reciprocal_feedback
            if intervention is not None and intervention.get("mode") == "feedback_off":
                use_fb = False

            ret_in = ret if use_fb else mx.zeros_like(ret)

            dt_feat = mx.concatenate([dt, mx.log1p(dt_pos)], axis=-1)
            h_raw = self.state_gru(mx.concatenate([z, r_fast, r_slow, dt_feat, prev_y, ret_in], axis=-1), h)
            gain = mx.sigmoid(self.mod_to_gain(m))
            h = h + gain * (h_raw - h) if use_fb else h_raw

            m_new = mx.tanh(self.mod_cell(mx.concatenate([m, h, z, prev_y, ret_in], axis=-1)))
            if is_probe and intervention is not None and intervention.get("mode") == "modulation_ablation":
                m = mx.zeros_like(m)
            else:
                m = m_new

            logits_list.append(self.head(mx.concatenate([h, ret, m], axis=-1)))

            if t == T - 2:
                saved_pre_probe = {
                    "h": h,
                    "r_fast": r_fast,
                    "r_slow": r_slow,
                    "m": m,
                    "mem_keys": list(mem_keys),
                    "mem_vals": list(mem_vals),
                }

            if t < T - 1:
                y_idx = outcomes[:, t]
                prev_y = (y_idx[:, None] == cls_ids).astype(mx.float32)
                val_vec = self.mem_val_proj(mx.concatenate([z, prev_y], axis=-1))
                mem_keys.append(z)
                mem_vals.append(val_vec)

        saved_pre_probe["last_ret"] = ret
        return mx.stack(logits_list, axis=1), saved_pre_probe
