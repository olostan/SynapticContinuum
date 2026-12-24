#pragma once
// SynapticContinuum V4 — Contextual ModelBank (Wave B1.3, [L01, L02, R03, R04]).
// Holds 1 shared base atomic ModelPackage (ModelWeightsPacket + compatible RepH1 basis)
// plus up to (max_model_slots - 1) contextual regime packages so conflicting regimes
// coexist cleanly without destructively overwriting each other.

#include "../common/v4_batch_abi.hpp"
#include "rep_h1.hpp"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace v4 {

struct ModelPackage {
    uint32_t           package_id             = 0;
    uint32_t           model_version          = 0;
    uint32_t           h_version              = 0;
    uint32_t           h_dim                  = 0;
    uint64_t           regime_key             = 0;  // 0 = shared base package
    uint64_t           max_public_release_seq = 0;
    float              val_cos_err            = 2.0f;
    float              p0_val_cos_err         = 2.0f;
    uint32_t           support_episodes       = 0;
    uint32_t           device_slot            = 0;
    ModelWeightsPacket weights;
    RepH1              h_basis;
};

struct ModelBankSnapshot {
    uint64_t publication_gen = 0;
    std::shared_ptr<const ModelPackage> base;
    std::unordered_map<uint64_t, std::shared_ptr<const ModelPackage>> regimes;
    std::vector<std::shared_ptr<const ModelPackage>> slot_resident;

    std::shared_ptr<const ModelPackage> route_for_regime(uint64_t regime_key) const {
        auto is_verified_resident = [&](const std::shared_ptr<const ModelPackage>& cand) -> bool {
            if (!cand) return false;
            if (cand->device_slot >= slot_resident.size()) return false;
            const auto& res = slot_resident[cand->device_slot];
            return res && res.get() == cand.get() && res->package_id == cand->package_id;
        };
        if (regime_key != 0) {
            auto it = regimes.find(regime_key);
            if (it != regimes.end() && is_verified_resident(it->second)) {
                return it->second;
            }
        }
        if (base && base->device_slot == 0u && is_verified_resident(base)) {
            return base;
        }
        return nullptr;
    }
};

class ModelBank {
public:
    explicit ModelBank(uint32_t max_model_slots = 8u);

    // Non-mutating slot preview: returns 0 for regime_key==0, existing slot if present,
    // next free slot in [1, max_model_slots_), else lowest-support victim slot.
    uint32_t preview_slot_for_regime(uint64_t regime_key) const;

    // Install an immutable package at the exact pre-assigned slot (evicting any other
    // regime occupying assigned_slot so two regimes never claim the same slot).
    std::shared_ptr<const ModelPackage> install_at_slot(std::shared_ptr<const ModelPackage> pkg,
                                                        uint32_t assigned_slot);

    // Install an immutable atomic (weights + h_basis) package.
    // Assigns device_slot in [0, max_model_slots). regime_key == 0 updates shared base;
    // non-zero regime_key installs/replaces a contextual specialist without erasing base.
    bool install_package(std::shared_ptr<const ModelPackage> pkg,
                         uint32_t* out_device_slot = nullptr);

    // Route to exact matching regime package if present, else fall back to shared base.
    std::shared_ptr<const ModelPackage> route_for_regime(uint64_t regime_key) const;

    std::shared_ptr<const ModelPackage> base_package() const { return base_; }
    const std::unordered_map<uint64_t, std::shared_ptr<const ModelPackage>>& regimes() const { return regimes_; }
    std::vector<std::shared_ptr<const ModelPackage>> active_packages() const;
    size_t count() const;
    uint32_t max_model_slots() const { return max_model_slots_; }
    void clear();

    // Binary persistence of ALL trained ModelWeightsPackets AND RepH1 basis matrices.
    void serialize_state(std::vector<uint8_t>& out) const;
    bool deserialize_state(const uint8_t* data, size_t len);

private:
    uint32_t allocate_regime_slot(uint64_t regime_key);

    uint32_t max_model_slots_ = 8u;
    uint32_t next_pkg_id_     = 1u;
    uint32_t next_slot_       = 1u;  // slot 0 reserved for shared base
    std::shared_ptr<const ModelPackage> base_;
    std::unordered_map<uint64_t, std::shared_ptr<const ModelPackage>> regimes_;
};

}  // namespace v4
