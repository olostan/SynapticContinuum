# Campaign 02 Representative Causal Traces (`parent_s20261223`, Microscope JSONL v3)

- Total captured samples: `213`
- Total deferred `evidence_updates.jsonl` records: `15` (`matched_evid_id=7`, `revision_linked=8`, `expired_unavailable=0`)
- Zero fabricated links; unresolved samples honestly report `pending_outcome`.

## 1. End-to-End `RELATION_REF` + `REVISION_TARGET` → Material Parent → Deferred `EvidId`

```json
{
  "sample_id": "1:6",
  "act_id": "1:157",
  "traj_id": "1:31",
  "role": "IMAGINED",
  "origin_kind": "imagined",
  "lifetime_ms": 1100,
  "scope_id": "201:200011",
  "scope_kind": "DIRECT_OBSERVED",
  "rep_time": {
    "rep_time_ms": 0,
    "utterance_time_ms": 0,
    "rep_uncertainty_ms": 0,
    "receipt_lifetime_ms": 0,
    "public_release_seq": "0",
    "time_domain_id": 0,
    "rep_time_known": 0,
    "utterance_known": 0
  },
  "relation_route_hits": 1,
  "revision_route_hits": 2,
  "context_slots": [
    [
      "OWN",
      "1:156"
    ],
    [
      "OWN",
      "1:30"
    ],
    [
      "RELATION_REF",
      "1:50"
    ],
    [
      "REVISION_TARGET",
      "1:34"
    ],
    [
      "REVISION_TARGET",
      "1:17"
    ],
    [
      "ANN",
      "1:128"
    ]
  ],
  "material_parents": [
    {
      "act_id": "1:156",
      "kind": "primary"
    },
    {
      "act_id": "1:69",
      "kind": "extra"
    },
    {
      "act_id": "1:128",
      "kind": "extra"
    },
    {
      "act_id": "1:34",
      "kind": "extra"
    },
    {
      "act_id": "1:156",
      "kind": "p1_contributor",
      "score": 0.55171
    },
    {
      "act_id": "1:69",
      "kind": "p1_contributor",
      "score": 0
    },
    {
      "act_id": "1:128",
      "kind": "p1_contributor",
      "score": 0
    },
    {
      "act_id": "1:34",
      "kind": "p1_contributor",
      "score": 0
    }
  ],
  "deferred_evidence_update": {
    "schema": 3,
    "record_type": "evidence_update",
    "sample_id": "1:6",
    "resolved_lifetime_ms": 1902,
    "act_id": "1:157",
    "evid_id": "1001:8",
    "pred_id": "1:160",
    "matched_obs_act_id": "1:853",
    "latest_rev_id": null,
    "linked_rel_id": null,
    "has_exact": true,
    "has_revision_link": false,
    "mean_cos_err": 0.241385,
    "mean_uncertainty": 0.25,
    "support_count": 2,
    "contradiction_count": 0,
    "censored_count": 0,
    "support_mass": 0,
    "contradict_mass": 0,
    "ambiguity_mass": 0,
    "effective_applicability": 1,
    "link_basis": "primary_parent_anchor",
    "status_reason": "matched_evid_id"
  },
  "native_status_reason": "pending_outcome"
}
```

## 2. Additional Matched, Revision-Linked, and Pending Traces

```json
{
  "sample_id": "1:4",
  "act_id": "1:51",
  "traj_id": "1:18",
  "role": "IMAGINED",
  "origin_kind": "imagined",
  "lifetime_ms": 801,
  "scope_id": "201:200008",
  "scope_kind": "DIRECT_OBSERVED",
  "rep_time": {
    "rep_time_ms": 0,
    "utterance_time_ms": 0,
    "rep_uncertainty_ms": 0,
    "receipt_lifetime_ms": 0,
    "public_release_seq": "0",
    "time_domain_id": 0,
    "rep_time_known": 0,
    "utterance_known": 0
  },
  "relation_route_hits": 0,
  "revision_route_hits": 1,
  "context_slots": [
    [
      "OWN",
      "1:50"
    ],
    [
      "OWN",
      "1:17"
    ],
    [
      "REVISION_TARGET",
      "1:34"
    ]
  ],
  "material_parents": [
    {
      "act_id": "1:50",
      "kind": "primary"
    },
    {
      "act_id": "1:34",
      "kind": "extra"
    },
    {
      "act_id": "1:50",
      "kind": "p1_contributor",
      "score": 0.55
    },
    {
      "act_id": "1:34",
      "kind": "p1_contributor",
      "score": 0
    }
  ],
  "deferred_evidence_update": {
    "schema": 3,
    "record_type": "evidence_update",
    "sample_id": "1:4",
    "resolved_lifetime_ms": 1609,
    "act_id": "1:51",
    "evid_id": "1001:2",
    "pred_id": "1:54",
    "matched_obs_act_id": "1:456",
    "latest_rev_id": null,
    "linked_rel_id": null,
    "has_exact": true,
    "has_revision_link": false,
    "mean_cos_err": 0.293028,
    "mean_uncertainty": 0.25,
    "support_count": 2,
    "contradiction_count": 0,
    "censored_count": 0,
    "support_mass": 0,
    "contradict_mass": 0,
    "ambiguity_mass": 0,
    "effective_applicability": 1,
    "link_basis": "primary_parent_anchor",
    "status_reason": "matched_evid_id"
  },
  "native_status_reason": "pending_outcome"
}
{
  "sample_id": "1:1",
  "act_id": "1:17",
  "traj_id": "1:18",
  "role": "OBSERVED_REPORT",
  "origin_kind": "external_obs",
  "lifetime_ms": 0,
  "scope_id": "201:200000",
  "scope_kind": "DIRECT_OBSERVED",
  "rep_time": {
    "rep_time_ms": 10000,
    "utterance_time_ms": 10000,
    "rep_uncertainty_ms": 0,
    "receipt_lifetime_ms": 0,
    "public_release_seq": "1",
    "time_domain_id": 1,
    "rep_time_known": 1,
    "utterance_known": 1
  },
  "relation_route_hits": 0,
  "revision_route_hits": 0,
  "context_slots": [],
  "material_parents": [],
  "deferred_evidence_update": {
    "schema": 3,
    "record_type": "evidence_update",
    "sample_id": "1:1",
    "resolved_lifetime_ms": 302,
    "act_id": "1:17",
    "evid_id": null,
    "pred_id": null,
    "matched_obs_act_id": null,
    "latest_rev_id": "201:400003",
    "linked_rel_id": "201:300000",
    "has_exact": false,
    "has_revision_link": true,
    "mean_cos_err": null,
    "mean_uncertainty": null,
    "support_count": 0,
    "contradiction_count": 0,
    "censored_count": 0,
    "support_mass": 0,
    "contradict_mass": 0,
    "ambiguity_mass": 0,
    "effective_applicability": 1,
    "link_basis": "revision_target",
    "status_reason": "revision_linked"
  },
  "native_status_reason": "pending_outcome"
}
{
  "sample_id": "1:211",
  "act_id": "1:13910",
  "traj_id": "1:39",
  "role": "IMAGINED",
  "origin_kind": "imagined",
  "lifetime_ms": 29333,
  "scope_id": "201:200469",
  "scope_kind": "DIRECT_OBSERVED",
  "rep_time": {
    "rep_time_ms": 0,
    "utterance_time_ms": 0,
    "rep_uncertainty_ms": 0,
    "receipt_lifetime_ms": 0,
    "public_release_seq": "0",
    "time_domain_id": 0,
    "rep_time_known": 0,
    "utterance_known": 0
  },
  "relation_route_hits": 0,
  "revision_route_hits": 8,
  "context_slots": [
    [
      "OWN",
      "1:13906"
    ],
    [
      "OWN",
      "1:13902"
    ],
    [
      "OWN",
      "1:13898"
    ],
    [
      "OWN",
      "1:13897"
    ],
    [
      "REVISION_TARGET",
      "1:9455"
    ],
    [
      "REVISION_TARGET",
      "1:10123"
    ]
  ],
  "material_parents": [
    {
      "act_id": "1:13906",
      "kind": "primary"
    },
    {
      "act_id": "1:9455",
      "kind": "extra"
    },
    {
      "act_id": "1:10123",
      "kind": "extra"
    },
    {
      "act_id": "1:9989",
      "kind": "extra"
    },
    {
      "act_id": "1:13906",
      "kind": "p1_contributor",
      "score": 0.59647
    },
    {
      "act_id": "1:9455",
      "kind": "p1_contributor",
      "score": 0.40024
    },
    {
      "act_id": "1:10123",
      "kind": "p1_contributor",
      "score": 0
    },
    {
      "act_id": "1:9989",
      "kind": "p1_contributor",
      "score": 0
    }
  ],
  "deferred_evidence_update": null,
  "native_status_reason": "pending_outcome"
}
```
