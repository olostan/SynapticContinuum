export type TabId = 'overview' | 'timeline' | 'laws' | 'microscope' | 'organ' | 'fleet';
export type TimeWindowKey = '1m' | '10m' | '1h' | '6h';

export interface PeerStatus {
  name: string;
  url: string;
  status: string;
  stale: boolean;
  last_ok_utc?: string;
  last_error?: string;
  sample_age_ms: number;
}

export interface SSEStats {
  generation: string;
  active_connections: number;
  max_connections: number;
  total_connections: number;
  rejected_connections: number;
  events_broadcast: number;
  events_dropped: number;
  gap_events_emitted: number;
  replay_buffered: number;
}

export interface StoreStats {
  dir: string;
  retention_hours: number;
  ring_samples: number;
  ring_bytes_estimate: number;
  max_ring_bytes: number;
  max_ring_samples: number;
  ring_oldest_epoch_ms: number | null;
  ring_newest_epoch_ms: number | null;
  disk_chunk_count: number;
  disk_bytes: number;
  max_disk_bytes: number;
  total_ingested: number;
  ring_evicted: number;
  dropped_samples: number;
  chunks_written: number;
  chunks_pruned: number;
  gaps_detected: number;
  flush_errors: number;
  pending_flush: number;
}

export interface HealthResponse {
  status: string;
  version: string;
  read_only: boolean;
  host_id: string;
  bind: string;
  uptime_sec: number;
  wall_utc: string;
  sampler: {
    status: string;
    cadence_sec: number;
    last_sample_utc?: string;
    sample_age_ms: number;
    stale: boolean;
    sample_count: number;
    error_count: number;
    last_error?: string;
  };
  retention: StoreStats;
  peers: PeerStatus[];
  sse?: SSEStats;
  storage_tier?: {
    cold_hdd_attached: boolean;
    cold_hdd_note: string;
    active_scratch: string;
  };
}

export interface GPUDeviceSnapshot {
  device_id: string;
  uuid?: string;
  name: string;
  backend: string;
  unified_memory: boolean;
  util_pct: number | null;
  util_missing_reason?: string;
  dedicated_vram_bytes: number | null;
  vram_used_bytes: number | null;
  vram_free_bytes: number | null;
  vram_total_bytes: number | null;
  vram_missing_reason?: string;
  temp_c: number | null;
  temp_missing_reason?: string;
  power_watts: number | null;
  power_missing_reason?: string;
}

export interface HostSnapshot {
  host_id: string;
  hostname: string;
  os: string;
  arch: string;
  wall_utc: string;
  wall_epoch_ms: number;
  probe_duration_ms: number;
  sample_age_ms: number;
  stale: boolean;
  status: string;
  cpu: {
    cores: number;
    load_1m: number | null;
    load_5m: number | null;
    load_15m: number | null;
    util_pct: number | null;
    missing_reason?: string;
  };
  memory: {
    total_bytes: number | null;
    used_bytes: number | null;
    available_bytes: number | null;
    free_bytes: number | null;
    used_pct: number | null;
    swap_total_bytes: number | null;
    swap_used_bytes: number | null;
    pressure_some_avg10: number | null;
    pressure_missing_reason?: string;
    unified_memory: boolean;
    missing_reason?: string;
  };
  disk: {
    path: string;
    total_bytes: number | null;
    free_bytes: number | null;
    available_bytes: number | null;
    missing_reason?: string;
  };
  thermal: {
    max_temp_c: number | null;
    source?: string;
    thermal_warning: boolean;
    detail?: string;
    missing_reason?: string;
  };
  gpus: GPUDeviceSnapshot[];
  gpu_missing_reason?: string;
  watchdog: {
    audit_log_present: boolean;
    audit_events: number;
    last_audit_utc?: string;
    last_audit_action?: string;
  };
}

export interface IndividualRecord {
  individual_id: string;
  root_id?: string;
  host: string;
  backend: string;
  substrate_name?: string;
  substrate_version?: string;
  role?: string;
  state: string;
  effective_state: string;
  pid: number | null;
  pid_alive: boolean | null;
  process_rss_bytes: number | null;
  rss_missing_reason?: string;
  lease_until_utc: string | null;
  last_heartbeat_utc?: string;
  tick: number | null;
  finite_ok: boolean | null;
  last_ckpt_id: string | null;
  checkpoint_count: number;
  law_profile?: string;
  wall_utc?: string;
  wall_epoch_ms?: number;
  lifetime_ms: number | null;
  sample_age_ms: number;
  stale: boolean;
  missing_fields?: string[];
  telemetry_chunks: number;
  latest_native?: Record<string, unknown>;
  latest_perf?: Record<string, number>;
  source?: string;
}

export interface IndividualDetailRecord extends IndividualRecord {
  meta?: Record<string, unknown>;
  status?: Record<string, unknown>;
  checkpoints: string[];
  pending_commands: number;
}

export interface MetricCatalogEntry {
  metric: string;
  unit: string;
  kind: 'gauge' | 'counter' | 'rate' | string;
  scope: 'host' | 'device' | 'individual' | string;
  source: string;
  nullable: boolean;
  description: string;
}

export interface MetricSample {
  wall_utc: string;
  wall_epoch_ms: number;
  lifetime_ms: number | null;
  scope: string;
  host: string;
  device?: string;
  run_id?: string;
  metric: string;
  value: number | null;
  unit?: string;
  kind?: string;
  missing_reason?: string;
  source?: string;
  sample_age_ms?: number;
  stale: boolean;
}

export interface BucketedSample {
  bucket_start_ms: number;
  bucket_end_ms: number;
  scope: string;
  host: string;
  device?: string;
  run_id?: string;
  metric: string;
  unit?: string;
  min: number | null;
  max: number | null;
  mean: number | null;
  count: number;
  null_count: number;
}

export interface HistoryResponse {
  samples?: MetricSample[];
  buckets?: BucketedSample[];
  downsampled: boolean;
  total_matched: number;
  returned: number;
  next_cursor?: string;
  has_more: boolean;
  retention: {
    oldest_epoch_ms: number | null;
    newest_epoch_ms: number | null;
    ring_samples: number;
    disk_chunks: number;
    disk_read: boolean;
    ring_evicted: number;
    dropped_samples: number;
    gaps_detected: number;
  };
}

export interface AnchorHit {
  idx?: number;
  anchor_id?: string;
  cos?: number;
  score?: number;
  label?: string;
  text?: string;
  provenance?: string;
}

export interface ContextSlot {
  present?: boolean;
  act_id?: string;
  window_id?: string;
  discovery_route?: string;
  rel_time_ms?: number | null;
  time_known?: boolean;
  role?: string;
  score?: number | null;
  material?: boolean;
  evidence_flags?: string | number;
  [k: string]: unknown;
}

export interface HistoryStep {
  act_id?: string;
  traj_id?: string;
  group_id?: string;
  role?: string;
  member_role?: string;
  source_time_ms?: number | null;
  receipt_ms?: number | null;
  lifetime_ms?: number | null;
  rel_time_ms?: number | null;
  public_release_seq?: string;
  has_vec?: boolean;
  parents?: string[];
  top_anchor?: string;
  [k: string]: unknown;
}

export interface MaterialParent {
  act_id?: string;
  kind?: string;
  score?: number | null;
}

export interface AlternativeItem {
  act_id?: string;
  kind?: string;
  score?: number | null;
  role?: string;
  label?: string;
  status?: string;
  [k: string]: unknown;
}

export interface MicroscopeGeometry {
  space_id?: string;
  version?: number;
  dim?: number;
  prompt_profile_hash?: string;
  profile_fingerprint?: string;
}

export interface MicroscopeRaw {
  schema?: number;
  sample_id?: string;
  wall_epoch_ms?: number;
  lifetime_ms?: number | null;
  in_silence?: boolean;
  act_id?: string;
  traj_id?: string;
  group_id?: string;
  role?: string;
  member_role?: string;
  profile_id?: string | number;
  profile_id_full?: string;
  model_version?: number;
  h_version?: number;
  mod_rev?: string | number;
  source_time_ms?: number | null;
  time_domain?: string;
  source_id_hash?: string | null;
  max_public_release_seq?: string;
  branch_local_steps?: number;
  context_contributors?: number;
  history_newest_first?: boolean;
  history_truncated?: boolean;
  history_vectors_dropped?: boolean;
  has_alt?: boolean;
  matched_obs_cos_err?: number | null;
  run_global_last_matched_err?: number | null;
  specific_evidence?: Record<string, unknown> | null;
  parents?: string[];
  material_parents?: MaterialParent[];
  history?: HistoryStep[];
  context_slots?: ContextSlot[];
  alternatives?: AlternativeItem[];
  primary_z?: number[];
  mod_m?: number[];
  active_law_weights?: string;
  external_approx_anchor_only?: boolean;
  top3_anchors?: AnchorHit[];
  capture_status?: string;
  capture_reason?: string;
  interpretation?: Record<string, unknown>;
  [k: string]: unknown;
}

export interface MicroscopeSample {
  run_id: string;
  host: string;
  wall_utc?: string;
  wall_epoch_ms?: number;
  lifetime_ms?: number | null;
  traj_id?: string;
  sample: MicroscopeRaw;
  interpretation?: Record<string, unknown>;
}

export interface MicroscopeResponse {
  wall_utc: string;
  count: number;
  samples: MicroscopeSample[];
  coverage?: Record<string, unknown>;
  peers?: Array<Record<string, string>>;
}

export interface OrganEventRecord {
  run_id: string;
  host: string;
  event_id?: string;
  wall_utc?: string;
  wall_epoch_ms?: number;
  lifetime_ms?: number | null;
  intent_id?: string;
  wait_generation?: string;
  phase?: string;
  capability?: string;
  traj_id?: string;
  source_act_id?: string;
  result_act_ids?: string[];
  group_id?: string;
  status?: string;
  latency_ms?: number | null;
  state_revision?: string;
  model_profile_fingerprint?: string;
  provenance?: unknown;
  reason?: string;
  derived_diagnostic_text?: string;
  diagnostic_label?: string;
  event: Record<string, unknown>;
}

export interface OrganEventsCoverage {
  files_read: number;
  bytes_read: number;
  partial_lines: number;
  corrupt_lines: number;
  oversize_lines: number;
  duplicate_event_ids: number;
  truncated_by_cap: boolean;
  oldest_wall_epoch_ms: number | null;
  newest_wall_epoch_ms: number | null;
  schema_version: number;
  includes_diagnostic: boolean;
}

export interface OrganEventsResponse {
  wall_utc: string;
  count: number;
  events: OrganEventRecord[];
  coverage: OrganEventsCoverage;
  peers?: Array<Record<string, string>>;
}

export type StreamConnectionState = 'connecting' | 'live' | 'polling' | 'paused' | 'error';
