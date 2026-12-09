#pragma once
// ============================================================================
// I26 Substrate-Independent Organ Interface Seam (SO-12)
// ============================================================================
// Binding architectural invariant (Issue #70):
//   - Native continuum code NEVER imports an external model's hidden dimension,
//     tokenizer, weights, layer index, or coordinate system.
//   - All communication across this seam uses bounded native-compatible
//     anchor-relative packets (I19) or bounded local R_comm motor packets (I25).
//   - External organs NEVER write directly to native durable memory (W_mat)
//     and NEVER set the native agenda or override abstention.
//   - Native life runs identically with nullptr / NoOpOrgan attached.
// ============================================================================

#include <cstdint>
#include <string>
#include <vector>

namespace sc12 {

constexpr int kDefaultAnchors = 24;
constexpr int kCommPacketDim  = 8;

// Native-side epistemic query packet (anchor-relative, model-agnostic)
struct NativeQueryPacket {
    uint64_t query_id = 0;
    int emit_tick = 0;
    std::vector<float> rel_coords; // length N_ANCHORS: cosine similarity to native anchors
    float urgency = 0.0f;          // native epistemic uncertainty / drive
    bool valid = false;
};

// Organ-side asynchronous candidate hypothesis reply (provisional, never ground truth)
struct OrganReplyPacket {
    uint64_t query_id = 0;
    int emit_tick = 0;
    int arrival_tick = 0;
    std::vector<float> rel_coords; // length N_ANCHORS: candidate associated pattern in anchor space
    float reported_coherence = 0.0f; // organ's own internal coherence (NOT native truth!)
    int source_id = 0;             // provenance tag for multi-source trust tracking
    bool valid = false;
};

// Native-side communicative emission packet (strictly local to R_comm, I25)
struct CommEmissionPacket {
    int emit_tick = 0;
    float motor[kCommPacketDim] = {0.0f}; // strictly R_comm local projection
    float salience = 0.0f;                // local R_comm accumulator margin
    bool valid = false;
};

// Bounded external expression readout (read-only translation of R_comm packet)
struct BoundedExpression {
    int emit_tick = 0;
    int motif_id = -1;       // discrete motif index or -1 if abstained
    float confidence = 0.0f; // adapter confidence
    std::string rendered;    // bounded deterministic sandboxed token/tag
    bool emitted = false;
};

// Abstract asynchronous epistemic organ seam (I26)
class EpistemicOrganInterface {
public:
    virtual ~EpistemicOrganInterface() = default;
    virtual std::string driver_id() const = 0;
    virtual void submit_query(const NativeQueryPacket& q, int current_tick) = 0;
    virtual std::vector<OrganReplyPacket> poll_replies(int current_tick) = 0;
    virtual void set_withdrawn(bool withdrawn) = 0;
    virtual bool is_withdrawn() const = 0;
    virtual void reset() = 0;
};

// Null organ: verifies native life continues cleanly with zero external organ
class NoOpEpistemicOrgan : public EpistemicOrganInterface {
public:
    std::string driver_id() const override { return "NO_ORGAN"; }
    void submit_query(const NativeQueryPacket&, int) override {}
    std::vector<OrganReplyPacket> poll_replies(int) override { return {}; }
    void set_withdrawn(bool w) override { withdrawn_ = w; }
    bool is_withdrawn() const override { return withdrawn_; }
    void reset() override { withdrawn_ = false; }
private:
    bool withdrawn_ = false;
};

// Abstract bounded expression adapter seam (I25 + I26)
// Strictly receives ONLY CommEmissionPacket from R_comm (zero access to R_sens/R_deep/R_mod)
class BoundedExpressionAdapter {
public:
    virtual ~BoundedExpressionAdapter() = default;
    virtual std::string adapter_id() const = 0;
    virtual BoundedExpression translate(const CommEmissionPacket& pkt) const = 0;
};

} // namespace sc12
