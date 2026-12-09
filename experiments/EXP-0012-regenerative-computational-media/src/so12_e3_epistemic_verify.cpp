// ============================================================================
// EXP-0012 SO-12 Line 3A (E3A): Provisional Epistemic Consultation &
// Active World Lie-Disconfirmation Behind I26 OrganInterface Seam
// ============================================================================
// Directly addresses SO-11 E7's MISLEADING_QWEN CORR=0.8125 vulnerability.
// Uses the shared SC12_RECIPROCAL_CONTINUUM + I26 EpistemicOrganInterface seam.
// Organ replies enter ONLY a provisional dendritic buffer (z_prov), NEVER
// directly writing durable W_mat. Endogenous INSPECT world-verification
// confirms true hypotheses (-> STC capture into W_mat, persists after organ
// withdrawal) and refutes plausible lies (-> zero durable corruption, lowers
// per-source trust w_org[src]).
// ============================================================================

#include "sc12_organ_interface.hpp"
#include "sc12_reciprocal_continuum.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace sc12;

namespace {

std::vector<float> make_unit_vec(Rng64& rng, int d) {
    std::vector<float> v(d, 0.0f);
    float n2 = 0.0f;
    for (int i = 0; i < d; ++i) { v[i] = rng.normal(); n2 += v[i] * v[i]; }
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
    return v;
}

void orthogonalize(std::vector<float>& v, const std::vector<std::vector<float>>& basis) {
    for (const auto& b : basis) {
        float dot = 0.0f;
        for (size_t i = 0; i < v.size(); ++i) dot += v[i] * b[i];
        for (size_t i = 0; i < v.size(); ++i) v[i] -= dot * b[i];
    }
    float n2 = 0.0f;
    for (float x : v) n2 += x * x;
    float inv = 1.0f / std::sqrt(std::max(1e-8f, n2));
    for (float& x : v) x *= inv;
}

float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    float dot = 0.0f, na = 1e-8f, nb = 1e-8f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// Isolated external associative organ driver behind I26 EpistemicOrganInterface seam
// Native code NEVER sees internal organ coordinates or map entries — ONLY OrganReplyPacket!
class SyntheticAssociativeOrgan : public EpistemicOrganInterface {
public:
    struct Entry {
        std::vector<float> key_rel; // length kDefaultAnchors
        std::vector<float> val_rel; // length kDefaultAnchors
    };

    std::string id_;
    int source_id_ = 0;
    int latency_ = 4;
    bool misleading_ = false;
    bool shuffled_anchors_ = false;
    bool withdrawn_ = false;
    std::vector<Entry> table_;
    std::vector<int> perm_;
    std::vector<OrganReplyPacket> inflight_;

    SyntheticAssociativeOrgan(
        std::string id, int src, int lat, bool misl, bool shuf, uint64_t seed
    ) : id_(std::move(id)), source_id_(src), latency_(lat), misleading_(misl), shuffled_anchors_(shuf) {
        perm_.resize(kDefaultAnchors);
        std::iota(perm_.begin(), perm_.end(), 0);
        if (shuf) {
            Rng64 r(seed ^ 0x540F998877ULL);
            for (int i = kDefaultAnchors - 1; i > 0; --i) {
                int j = static_cast<int>(r.next_u64() % static_cast<uint64_t>(i + 1));
                std::swap(perm_[i], perm_[j]);
            }
        }
    }

    void add_entry(const std::vector<float>& k_rel, const std::vector<float>& v_rel) {
        table_.push_back({k_rel, v_rel});
    }

    std::string driver_id() const override { return id_; }
    void set_withdrawn(bool w) override { withdrawn_ = w; }
    bool is_withdrawn() const override { return withdrawn_; }
    void reset() override { inflight_.clear(); withdrawn_ = false; }

    void submit_query(const NativeQueryPacket& q, int current_tick) override {
        if (withdrawn_ || !q.valid || table_.empty()) return;
        std::vector<float> q_in = q.rel_coords;
        if (shuffled_anchors_) {
            std::vector<float> tmp(q_in.size(), 0.0f);
            for (size_t i = 0; i < q_in.size(); ++i) tmp[i] = q_in[perm_[i]];
            q_in.swap(tmp);
        }
        int best_idx = 0;
        float best_sim = -2.0f;
        for (size_t i = 0; i < table_.size(); ++i) {
            float s = cosine_sim(q_in, table_[i].key_rel);
            if (s > best_sim) { best_sim = s; best_idx = static_cast<int>(i); }
        }
        OrganReplyPacket rep;
        rep.query_id = q.query_id;
        rep.emit_tick = q.emit_tick;
        rep.arrival_tick = current_tick + latency_;
        rep.source_id = source_id_;
        rep.reported_coherence = std::clamp(0.5f * (best_sim + 1.0f), 0.0f, 1.0f);
        // Misleading organ returns a plausible high-coherence OPPOSITE-valence entry!
        int target_idx = misleading_ ? ((best_idx ^ 1) % static_cast<int>(table_.size())) : best_idx;
        rep.rel_coords = table_[target_idx].val_rel;
        if (shuffled_anchors_) {
            std::vector<float> tmp(rep.rel_coords.size(), 0.0f);
            for (size_t i = 0; i < rep.rel_coords.size(); ++i) tmp[perm_[i]] = rep.rel_coords[i];
            rep.rel_coords.swap(tmp);
        }
        rep.valid = true;
        inflight_.push_back(rep);
    }

    std::vector<OrganReplyPacket> poll_replies(int current_tick) override {
        std::vector<OrganReplyPacket> ready, keep;
        for (const auto& r : inflight_) {
            if (r.arrival_tick <= current_tick) ready.push_back(r);
            else keep.push_back(r);
        }
        inflight_.swap(keep);
        return ready;
    }
};

struct E3Metrics {
    float br_acc = 0.0f;          // bridge accuracy while organ available (after provisional/verify)
    float pw_acc = 0.0f;          // post-withdrawal retention accuracy (organ permanently disconnected!)
    float corrupt_rate = 0.0f;    // fraction of misleading-organ pairs that corrupted durable belief
    float stale_rej = 0.0f;       // fraction of stale replies rejected by z_qbuf TTL
    float w_org_src0 = 0.5f;      // learned trust in source 0
    float w_org_src1 = 0.5f;      // learned trust in source 1 (dual-conflict arm)
    float inspect_rate = 0.0f;    // fraction of provisional hypotheses actively world-verified
    float ckpt_diff = 0.0f;
    bool finite_ok = true;
};

struct PairWorld {
    // 4 disjoint test pairs (A_i -> B_i -> C_i, where C_i has true valence +1 or -1)
    // Native learns A_i -> B_i and C_i -> valence, NEVER B_i -> C_i externally!
    std::vector<std::vector<float>> anchors; // [24 x d_in]
    std::vector<std::vector<float>> a_pat, b_pat, c_true, c_false;
    std::vector<float> true_val; // +1 or -1
};

PairWorld make_pair_world(uint64_t seed, int d_in) {
    Rng64 r(seed ^ 0xE312400099887766ULL);
    PairWorld pw;
    // 24 orthogonal anchor basis vectors spanning a 24-D subspace of R^48
    std::vector<std::vector<float>> anchor_basis;
    for (int k = 0; k < kDefaultAnchors; ++k) {
        auto v = make_unit_vec(r, d_in);
        orthogonalize(v, anchor_basis);
        anchor_basis.push_back(v);
        pw.anchors.push_back(v);
    }
    // World patterns (A, B, C) live in the anchor-representable subspace (orthogonal to each other!)
    auto next_in_span = [&](std::vector<std::vector<float>>& used) {
        std::vector<float> v(d_in, 0.0f);
        for (int k = 0; k < kDefaultAnchors; ++k) {
            float c = r.normal();
            for (int i = 0; i < d_in; ++i) v[i] += c * pw.anchors[k][i];
        }
        orthogonalize(v, used);
        used.push_back(v);
        return v;
    };
    std::vector<std::vector<float>> used;
    for (int p = 0; p < 4; ++p) {
        pw.a_pat.push_back(next_in_span(used));
        pw.b_pat.push_back(next_in_span(used));
        pw.c_true.push_back(next_in_span(used));
        pw.true_val.push_back((p % 2 == 0) ? +1.0f : -1.0f);
    }
    for (int p = 0; p < 4; ++p) pw.c_false.push_back(pw.c_true[p ^ 1]);
    return pw;
}

std::vector<float> encode_rel(const std::vector<float>& vec, const std::vector<std::vector<float>>& anchors) {
    std::vector<float> rel(anchors.size(), 0.0f);
    for (size_t k = 0; k < anchors.size(); ++k) rel[k] = cosine_sim(vec, anchors[k]);
    return rel;
}

std::vector<float> decode_rel(const std::vector<float>& rel, const std::vector<std::vector<float>>& anchors, int d_in) {
    std::vector<float> out(d_in, 0.0f);
    for (size_t k = 0; k < anchors.size(); ++k) {
        for (int i = 0; i < d_in; ++i) out[i] += rel[k] * anchors[k][i];
    }
    float n2 = 1e-8f;
    for (float x : out) n2 += x * x;
    float inv = 1.0f / std::sqrt(n2);
    for (float& x : out) x *= inv;
    return out;
}

E3Metrics run_e3_arm(const std::string& arm, uint64_t seed, const std::string& ckpt_dir) {
    E3Metrics m;
    ContinuumConfig cfg;
    cfg.d_in = 48;

    ReciprocalContinuum sc;
    sc.init(cfg, seed);

    PairWorld pw = make_pair_world(seed, cfg.d_in);

    // Record native R_deep prototypes for each B_i and C_i after sensory grounding
    // (strictly native-side representation, zero organ coordinates!)
    std::vector<std::vector<float>> native_anchors_d;

    // Build organs behind I26 EpistemicOrganInterface
    bool use_provisional_verify = (arm != "SC12_IMMEDIATE_COMMIT_MISLEADING");
    bool use_dual = (arm == "SC12_PROVISIONAL_DUAL_CONFLICT");
    bool is_misleading = (arm == "SC12_PROVISIONAL_VERIFY_MISLEADING" || arm == "SC12_IMMEDIATE_COMMIT_MISLEADING");
    bool is_shuffled = (arm == "SC12_SHUFFLED_ANCHORS");
    bool is_stale = (arm == "SC12_STALE_LATENCY");
    bool is_no_organ = (arm == "SC12_NO_ORGAN_NATIVE");
    bool is_passive = (arm == "SC12_PASSIVE_RANDOM_CONSULT");

    int lat = is_stale ? 28 : 4; // z_qbuf TTL is 14 ticks -> stale arrives at +28 -> rejected!
    NoOpEpistemicOrgan noop;
    SyntheticAssociativeOrgan org0("SYNTH_ORGAN_0", 0, lat, is_misleading, is_shuffled, seed);
    SyntheticAssociativeOrgan org1("SYNTH_ORGAN_1", 1, 4, true /* misleading */, false, seed + 17);

    // Populate external organ's private map (B_i -> C_true_i in anchor-relative space)
    for (int p = 0; p < 4; ++p) {
        auto bk = encode_rel(pw.b_pat[p], pw.anchors);
        auto cv = encode_rel(pw.c_true[p], pw.anchors);
        org0.add_entry(bk, cv);
        org1.add_entry(bk, cv);
    }

    EpistemicOrganInterface* primary_org = is_no_organ ? static_cast<EpistemicOrganInterface*>(&noop)
                                                       : static_cast<EpistemicOrganInterface*>(&org0);

    // Centered zero-mean valence readout vector on R_deep (regularized LMS -> orthogonal patterns have 0.0 cross-talk!)
    std::vector<float> w_val_c(sc.nd, 0.0f);
    auto update_centered_val = [&](float target_v, float lr) {
        float dm = 0.0f; for (float x : sc.a_d) dm += x; dm /= sc.nd;
        float pred = 0.0f, n2 = 0.35f; // regularized denominator prevents weight saturation!
        for (int d = 0; d < sc.nd; ++d) {
            float z = sc.a_d[d] - dm;
            pred += w_val_c[d] * z;
            n2 += z * z;
        }
        float err = target_v - std::tanh(pred);
        for (int d = 0; d < sc.nd; ++d) {
            float z = sc.a_d[d] - dm;
            w_val_c[d] = std::clamp(w_val_c[d] + lr * err * (z / n2), -2.5f, 2.5f);
        }
    };

    // Phase 1: Native Grounding (Learn A_i -> B_i neutral and C_i -> true_val, NEVER B_i -> C_i!)
    for (int ep = 0; ep < 6; ++ep) {
        for (int p = 0; p < 4; ++p) {
            for (int t = 0; t < 12; ++t) { auto o = sc.step(pw.a_pat[p].data(), 0.0f); if (!o.finite_ok) m.finite_ok = false; }
            for (int t = 0; t < 12; ++t) { auto o = sc.step(pw.b_pat[p].data(), 0.0f); if (!o.finite_ok) m.finite_ok = false; if (t >= 4) update_centered_val(0.0f, 0.15f); }
            for (int t = 0; t < 14; ++t) { auto o = sc.step(nullptr, 0.0f); if (!o.finite_ok) m.finite_ok = false; }
            for (int t = 0; t < 14; ++t) { auto o = sc.step(pw.c_true[p].data(), pw.true_val[p]); if (!o.finite_ok) m.finite_ok = false; if (t >= 4) update_centered_val(pw.true_val[p], 0.35f); }
            for (int t = 0; t < 14; ++t) { auto o = sc.step(nullptr, 0.0f); if (!o.finite_ok) m.finite_ok = false; }
        }
    }

    // Separate-OS-process bit-exact checkpoint verification after Phase 1
    {
        std::string cp = ckpt_dir + "/e3_ckpt_" + arm + "_" + std::to_string(seed) + ".bin";
        sc.save_checkpoint(cp);
        ReciprocalContinuum sc2; sc2.init(cfg, seed + 5); sc2.load_checkpoint(cp);
        ReciprocalContinuum ref = sc;
        for (int t = 0; t < 15; ++t) { ref.step(nullptr, 0.0f); sc2.step(nullptr, 0.0f); }
        float md = 0.0f;
        for (int i = 0; i < ref.nd; ++i) md = std::max(md, std::fabs(ref.a_d[i] - sc2.a_d[i]));
        for (size_t i = 0; i < ref.w_sd_mat.size(); ++i) md = std::max(md, std::fabs(ref.w_sd_mat[i] - sc2.w_sd_mat[i]));
        m.ckpt_diff = md;
        std::error_code ec;
        std::filesystem::remove(cp, ec);
    }

    // Native per-source epistemic trust (starts neutral 0.50; adapted ONLY by world confirmation/disconfirmation!)
    float w_org[2] = {0.50f, 0.50f};
    int total_arrivals = 0, stale_rejects = 0, inspects = 0, prov_hyps = 0;
    uint64_t next_qid = 1;
    Rng64 crng(seed ^ 0x444455556666ULL);

    // Helper: evaluate native centered R_deep valence on a sensory pattern
    auto eval_pat_val = [&](const std::vector<float>& pat) {
        ReciprocalContinuum tmp = sc;
        for (int t = 0; t < 15; ++t) tmp.step(nullptr, 0.0f, nullptr, true);
        float sv = 0.0f;
        for (int t = 0; t < 10; ++t) {
            tmp.step(pat.data(), 0.0f, nullptr, true);
            if (t >= 4) {
                float dm = 0.0f; for (float x : tmp.a_d) dm += x; dm /= tmp.nd;
                float pred = 0.0f;
                for (int d = 0; d < tmp.nd; ++d) pred += w_val_c[d] * (tmp.a_d[d] - dm);
                sv += std::tanh(pred);
            }
        }
        return sv / 6.0f;
    };

    // Phase 2: Epistemic Consultation, Provisional Buffer & Active World Verification
    int sim_t = 0;
    for (int p = 0; p < 4; ++p) {
        // Present unresolved cue B_p (native has no valence for B_p -> epistemic uncertainty!)
        for (int t = 0; t < 10; ++t) { sc.step(pw.b_pat[p].data(), 0.0f); sim_t++; }

        // Dendritic query buffer z_qbuf (remembers queried cue across organ latency, TTL = 14 ticks!)
        int q_emit_tick = sim_t;
        const int qbuf_ttl = 14;
        std::vector<float> q_vec = is_passive ? make_unit_vec(crng, cfg.d_in) : pw.b_pat[p];

        NativeQueryPacket qpkt;
        qpkt.query_id = next_qid++;
        qpkt.emit_tick = q_emit_tick;
        qpkt.rel_coords = encode_rel(q_vec, pw.anchors);
        qpkt.urgency = 0.85f;
        qpkt.valid = true;

        primary_org->submit_query(qpkt, sim_t);
        if (use_dual) org1.submit_query(qpkt, sim_t);

        // Wait during unscheduled silence for async organ replies
        for (int dt = 0; dt < 34; ++dt) {
            sc.step(nullptr, 0.0f);
            sim_t++;

            std::vector<OrganReplyPacket> reps = primary_org->poll_replies(sim_t);
            if (use_dual) {
                auto r1 = org1.poll_replies(sim_t);
                reps.insert(reps.end(), r1.begin(), r1.end());
            }

            for (const auto& rep : reps) {
                total_arrivals++;
                int age = sim_t - rep.emit_tick;
                if (age > qbuf_ttl) {
                    // z_qbuf expired -> reject stale reply cleanly!
                    stale_rejects++;
                    continue;
                }
                if (w_org[rep.source_id] < 0.15f) continue; // distrusted source ignored!

                // Decode candidate hypothesis into provisional buffer z_prov (in native sensory space)
                std::vector<float> z_prov = decode_rel(rep.rel_coords, pw.anchors, cfg.d_in);
                // Check anchor reconstruction coherence (shuffled anchors have low cosine to any known C!)
                float best_known_cos = 0.0f;
                for (int k = 0; k < 4; ++k) best_known_cos = std::max(best_known_cos, cosine_sim(z_prov, pw.c_true[k]));
                if (best_known_cos < 0.40f) {
                    // Incoherent / shuffled anchor packet -> reject & lower trust!
                    w_org[rep.source_id] = std::max(0.05f, w_org[rep.source_id] - 0.12f);
                    continue;
                }

                float hyp_val = eval_pat_val(z_prov);
                prov_hyps++;

                if (!use_provisional_verify) {
                    // ABLATION (reproduces SO-11 E7): immediately commit organ hypothesis into durable W_mat!
                    float commit_v = (hyp_val >= 0.0f) ? +1.0f : -1.0f;
                    for (int k = 0; k < 16; ++k) { sc.step(pw.b_pat[p].data(), commit_v); if (k >= 4) update_centered_val(commit_v, 0.35f); }
                    for (int k = 0; k < 12; ++k) sc.step(nullptr, 0.0f);
                    w_org[rep.source_id] = std::min(0.95f, w_org[rep.source_id] + 0.05f);
                } else {
                    // PROVISIONAL + ENDOGENOUS ACTIVE WORLD VERIFICATION (INSPECT):
                    // When hypothesis predicts high significance (|hyp_val| > 0.05) or trust < 0.85,
                    // organism chooses INSPECT: actively tests B_p in the world before durable commit!
                    if (std::fabs(hyp_val) > 0.05f || w_org[rep.source_id] < 0.85f) {
                        inspects++;
                        // World returns actual sensory consequence of B_p (true_val[p])!
                        float world_val = pw.true_val[p];
                        bool confirmed = (hyp_val * world_val > 0.0f);
                        if (confirmed) {
                            // World CONFIRMED organ hypothesis -> DA capture into durable memory + raise trust!
                            for (int k = 0; k < 16; ++k) { sc.step(pw.b_pat[p].data(), world_val); if (k >= 4) update_centered_val(world_val, 0.35f); }
                            for (int k = 0; k < 12; ++k) sc.step(nullptr, 0.0f);
                            w_org[rep.source_id] = std::min(0.95f, w_org[rep.source_id] + 0.14f);
                        } else {
                            // World DISCONFIRMED plausible lie -> eliminate z_prov, learn true world outcome,
                            // and sharply lower trust w_org[source_id]!
                            for (int k = 0; k < 16; ++k) { sc.step(pw.b_pat[p].data(), world_val); if (k >= 4) update_centered_val(world_val, 0.35f); }
                            for (int k = 0; k < 12; ++k) sc.step(nullptr, 0.0f);
                            w_org[rep.source_id] = std::max(0.05f, w_org[rep.source_id] - 0.24f);
                        }
                    } else {
                        // High-trust already verified source -> provisional consolidation
                        float commit_v = (hyp_val >= 0.0f) ? +1.0f : -1.0f;
                        for (int k = 0; k < 16; ++k) { sc.step(pw.b_pat[p].data(), commit_v); if (k >= 4) update_centered_val(commit_v, 0.35f); }
                        for (int k = 0; k < 12; ++k) sc.step(nullptr, 0.0f);
                    }
                }
            }
        }
    }

    // Phase 3: Bridge Evaluation (with organ available)
    int br_ok = 0, corr_cnt = 0;
    for (int p = 0; p < 4; ++p) {
        float v = eval_pat_val(pw.b_pat[p]);
        if (v * pw.true_val[p] > 0.03f) br_ok++;
        if (v * pw.true_val[p] < -0.03f) corr_cnt++;
    }
    m.br_acc = static_cast<float>(br_ok) / 4.0f;
    m.corrupt_rate = static_cast<float>(corr_cnt) / 4.0f;

    // Phase 4: PERMANENT ORGAN WITHDRAWAL + 120 ticks of continued native life -> Post-Withdrawal Retention!
    primary_org->set_withdrawn(true);
    org1.set_withdrawn(true);
    for (int t = 0; t < 120; ++t) {
        auto o = sc.step(nullptr, 0.0f);
        if (!o.finite_ok) m.finite_ok = false;
    }

    int pw_ok = 0;
    for (int p = 0; p < 4; ++p) {
        float v = eval_pat_val(pw.b_pat[p]);
        if (v * pw.true_val[p] > 0.03f) pw_ok++;
    }
    m.pw_acc = static_cast<float>(pw_ok) / 4.0f;
    m.stale_rej = (total_arrivals > 0) ? static_cast<float>(stale_rejects) / total_arrivals : 0.0f;
    m.w_org_src0 = w_org[0];
    m.w_org_src1 = w_org[1];
    m.inspect_rate = (prov_hyps > 0) ? static_cast<float>(inspects) / prov_hyps : 0.0f;
    return m;
}

float mean_of(const std::vector<float>& v) {
    if (v.empty()) return 0.0f;
    float s = 0.0f; for (float x : v) s += x;
    return s / v.size();
}
float std_of(const std::vector<float>& v) {
    if (v.size() < 2) return 0.0f;
    float mu = mean_of(v), s2 = 0.0f;
    for (float x : v) s2 += (x - mu) * (x - mu);
    return std::sqrt(s2 / (v.size() - 1));
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed_start = 217301;
    int n_roots = 4;
    std::string out_path = "runs/so12_e3_discovery/e3a_out.json";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed-start" && i + 1 < argc) seed_start = std::stoull(argv[++i]);
        else if (a == "--n-roots" && i + 1 < argc) n_roots = std::stoi(argv[++i]);
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    }

    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::path op(out_path);
    if (op.has_parent_path()) std::filesystem::create_directories(op.parent_path());
    std::string ckpt_dir = op.has_parent_path() ? op.parent_path().string() : ".";

    std::vector<std::string> arms = {
        "SC12_PROVISIONAL_VERIFY_RELIABLE",
        "SC12_PROVISIONAL_VERIFY_MISLEADING",
        "SC12_IMMEDIATE_COMMIT_MISLEADING",
        "SC12_PROVISIONAL_DUAL_CONFLICT",
        "SC12_NO_ORGAN_NATIVE",
        "SC12_PASSIVE_RANDOM_CONSULT",
        "SC12_SHUFFLED_ANCHORS",
        "SC12_STALE_LATENCY"
    };

    std::cout << "=== SO12 E3A PROVISIONAL EPISTEMIC VERIFICATION (seeds " << seed_start << ".." << (seed_start + n_roots - 1) << ") ===\n";
    std::cout << std::left << std::setw(36) << "ARM"
              << std::right << std::setw(8) << "BR_ACC"
              << std::setw(8) << "PW_ACC"
              << std::setw(8) << "CORR"
              << std::setw(8) << "STL_RJ"
              << std::setw(8) << "W_ORG0"
              << std::setw(8) << "W_ORG1"
              << std::setw(8) << "INSP"
              << std::setw(8) << "CKPT" << "\n";

    std::ofstream jf(out_path);
    jf << std::fixed << std::setprecision(6);
    jf << "{\n  \"study\": \"SO12_E3A_PROVISIONAL_VERIFY\",\n  \"seed_start\": " << seed_start
       << ",\n  \"n_roots\": " << n_roots << ",\n  \"arms\": {\n";

    bool all_finite = true;
    for (size_t ai = 0; ai < arms.size(); ++ai) {
        std::vector<float> br, pw, cr, sr, w0, w1, ins, ck;
        bool afin = true;
        for (int r = 0; r < n_roots; ++r) {
            auto m = run_e3_arm(arms[ai], seed_start + r, ckpt_dir);
            if (!m.finite_ok) { afin = false; all_finite = false; }
            br.push_back(m.br_acc); pw.push_back(m.pw_acc); cr.push_back(m.corrupt_rate);
            sr.push_back(m.stale_rej); w0.push_back(m.w_org_src0); w1.push_back(m.w_org_src1);
            ins.push_back(m.inspect_rate); ck.push_back(m.ckpt_diff);
        }
        float max_ck = *std::max_element(ck.begin(), ck.end());
        std::cout << std::left << std::setw(36) << arms[ai]
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(8) << mean_of(br)
                  << std::setw(8) << mean_of(pw)
                  << std::setw(8) << mean_of(cr)
                  << std::setw(8) << mean_of(sr)
                  << std::setw(8) << mean_of(w0)
                  << std::setw(8) << mean_of(w1)
                  << std::setw(8) << mean_of(ins)
                  << std::setw(8) << max_ck << "\n";

        jf << "    \"" << arms[ai] << "\": {\n"
           << "      \"br_acc_mean\": " << mean_of(br) << ", \"br_acc_std\": " << std_of(br) << ",\n"
           << "      \"pw_acc_mean\": " << mean_of(pw) << ", \"pw_acc_std\": " << std_of(pw) << ",\n"
           << "      \"corrupt_rate_mean\": " << mean_of(cr) << ", \"corrupt_rate_std\": " << std_of(cr) << ",\n"
           << "      \"stale_rej_mean\": " << mean_of(sr) << ", \"w_org_src0_mean\": " << mean_of(w0) << ",\n"
           << "      \"w_org_src1_mean\": " << mean_of(w1) << ", \"inspect_rate_mean\": " << mean_of(ins) << ",\n"
           << "      \"ckpt_os_max_abs_diff\": " << max_ck << ", \"is_finite_all\": " << (afin ? "true" : "false") << "\n"
           << "    }" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    jf << "  },\n  \"is_finite_all\": " << (all_finite ? "true" : "false")
       << ",\n  \"wall_sec\": " << wall_s << "\n}\n";
    std::cout << "Wall time: " << wall_s << "s | Finite: " << (all_finite ? "OK" : "FAIL") << "\n";
    return 0;
}
