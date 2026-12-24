"""CLI for the SynapticContinuum V4 independently stateful semantic model organ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

_TOOLS_DIR = str(Path(__file__).resolve().parent.parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from semantic_common.eg2_encoder import (  # noqa: E402
    DEFAULT_SNAPSHOT_DIR,
    EG2MLXEncoder,
    default_eg2_profile,
    verify_encoder_against_fixture,
    verify_fixture_manifest,
)

from semantic_organ.model import LocalOpenAIChatClient  # noqa: E402
from semantic_organ.protocol import (  # noqa: E402
    MSG_HELLO,
    decode_hello,
    encode_frame,
    roundtrip_request,
)
from semantic_organ.server import SemanticOrganEngine, SemanticOrganTCPServer  # noqa: E402
from semantic_organ.state import OrganStateStore  # noqa: E402


def cmd_serve(args: argparse.Namespace) -> int:
    store = OrganStateStore(args.db, args.lineage_id)
    llm = LocalOpenAIChatClient(
        base_url=args.llm_url,
        model=args.llm_model,
        timeout_sec=args.llm_timeout_sec,
        max_tokens=args.llm_max_tokens,
    )
    encoder = EG2MLXEncoder(snapshot_dir=args.snapshot_dir)
    profile = default_eg2_profile()

    enc_ok, enc_reason = encoder.available()
    if enc_ok and args.verify_fixture and args.verify_manifest:
        vf = verify_fixture_manifest(args.verify_fixture, args.verify_manifest, expected_profile=profile)
        rep = verify_encoder_against_fixture(encoder, vf)
        print(json.dumps({"startup_encoder_verify": rep}), flush=True)
    elif not enc_ok:
        print(
            json.dumps(
                {
                    "warning": "eg2_encoder_unavailable",
                    "reason": enc_reason,
                    "behavior": "HELLO reports encoder_available=0; QUERY returns STATUS_INCOMPATIBLE honestly",
                }
            ),
            flush=True,
        )

    engine = SemanticOrganEngine(
        store,
        llm,
        encoder,
        profile=profile,
        queue_cap=args.queue_cap,
        min_top_cos=args.min_top_cos,
        feedback_mode=args.feedback_mode,
        diagnostic_log_path=args.diag_log,
    )
    srv = SemanticOrganTCPServer(args.host, args.port, engine)
    bound_host, bound_port = srv.server_address[:2]
    print(
        json.dumps(
            {
                "status": "listening",
                "host": bound_host,
                "port": bound_port,
                "lineage_id": args.lineage_id,
                "db": str(args.db),
                "profile_fingerprint": engine.profile_fingerprint,
                "encoder_available": enc_ok,
                "llm_url": args.llm_url,
                "llm_model": args.llm_model,
                "feedback_mode": args.feedback_mode,
            }
        ),
        flush=True,
    )
    try:
        srv.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        store.close()
    return 0


def cmd_import_corpus(args: argparse.Namespace) -> int:
    store = OrganStateStore(args.db, args.lineage_id)
    encoder = EG2MLXEncoder(snapshot_dir=args.snapshot_dir)
    profile = default_eg2_profile()
    enc_ok, enc_reason = encoder.available()
    if not enc_ok:
        print(f"ERROR: cannot encode reference corpus — EG2 encoder unavailable: {enc_reason}", file=sys.stderr)
        store.close()
        return 2

    rows = []
    for line in args.input.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        rows.append(json.loads(s))
    texts = [str(r["text"]) for r in rows]
    vecs = encoder.encode_256(texts)
    fp = profile.fingerprint()
    for r, v in zip(rows, vecs):
        store.upsert_corpus(
            source_id=str(r["source_id"]),
            revision=int(r.get("revision", 1)),
            text=str(r["text"]),
            vec_256=np.asarray(v, dtype=np.float32),
            geom_fingerprint=fp,
            source_lineage=str(r.get("source_lineage", "reference_corpus")),
            independent_flag=int(r.get("independent_flag", 1)),
            metadata={k: val for k, val in r.items() if k not in ("source_id", "revision", "text", "source_lineage", "independent_flag")},
        )
    print(json.dumps({"imported": len(rows), "db": str(args.db), "stats": store.stats()}))
    store.close()
    return 0


def cmd_fork_state(args: argparse.Namespace) -> int:
    src = OrganStateStore(args.src_db, args.src_lineage)
    src.fork_to(args.dst_db, args.dst_lineage)
    src.close()
    print(json.dumps({"forked_to": str(args.dst_db), "new_lineage": args.dst_lineage}))
    return 0


def cmd_hello(args: argparse.Namespace) -> int:
    kind, payload = roundtrip_request(args.host, args.port, encode_frame(MSG_HELLO, b""), timeout_sec=args.timeout_sec)
    if kind != MSG_HELLO:
        print(f"Unexpected response kind: {kind}", file=sys.stderr)
        return 1
    h = decode_hello(payload)
    print(
        json.dumps(
            {
                "protocol_version": h.protocol_version,
                "ready": bool(h.ready),
                "encoder_available": bool(h.encoder_available),
                "llm_available": bool(h.llm_available),
                "dim": h.dim,
                "queue_cap": h.queue_cap,
                "state_revision": str(h.state_revision),
                "source_id_hash": str(h.source_id_hash),
                "profile_fingerprint": h.profile_fingerprint,
                "model_id": h.model_id,
                "reason": h.reason,
            },
            indent=2,
        )
    )
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="SynapticContinuum V4 Stateful Semantic Model Organ CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("serve", help="Run loopback-only V4SO/1 TCP server")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=18741)
    ps.add_argument("--db", type=Path, required=True)
    ps.add_argument("--lineage-id", default="v4_main")
    ps.add_argument("--llm-url", default="http://127.0.0.1:8080/v1")
    ps.add_argument("--llm-model", default="qwen4")
    ps.add_argument("--llm-timeout-sec", type=float, default=25.0)
    ps.add_argument("--llm-max-tokens", type=int, default=512)
    ps.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    ps.add_argument("--verify-fixture", type=Path, default=None)
    ps.add_argument("--verify-manifest", type=Path, default=None)
    ps.add_argument("--queue-cap", type=int, default=8)
    ps.add_argument("--min-top-cos", type=float, default=0.20)
    ps.add_argument("--feedback-mode", choices=["real", "sham", "disabled"], default="real")
    ps.add_argument("--diag-log", type=Path, default=None)
    ps.set_defaults(func=cmd_serve)

    pi = sub.add_parser("import-corpus", help="Import versioned local reference corpus JSONL")
    pi.add_argument("--db", type=Path, required=True)
    pi.add_argument("--lineage-id", default="v4_main")
    pi.add_argument("--input", type=Path, required=True)
    pi.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    pi.set_defaults(func=cmd_import_corpus)

    pf = sub.add_parser("fork-state", help="Fork lineage SQLite DB via consistent online backup")
    pf.add_argument("--src-db", type=Path, required=True)
    pf.add_argument("--src-lineage", default="v4_main")
    pf.add_argument("--dst-db", type=Path, required=True)
    pf.add_argument("--dst-lineage", required=True)
    pf.set_defaults(func=cmd_fork_state)

    ph = sub.add_parser("hello", help="Send V4SO/1 HELLO probe")
    ph.add_argument("--host", default="127.0.0.1")
    ph.add_argument("--port", type=int, default=18741)
    ph.add_argument("--timeout-sec", type=float, default=5.0)
    ph.set_defaults(func=cmd_hello)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
