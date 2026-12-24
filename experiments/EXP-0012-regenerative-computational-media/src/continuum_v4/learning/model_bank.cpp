#include "model_bank.hpp"

#include <cstring>

namespace v4 {

namespace {

constexpr uint32_t kBankSerMagic = 0x4D423456u;  // "V4BM"
constexpr uint32_t kBankSerVer   = 2u;           // v2: aligned 32B-header ModelWeightsPacket (V4_ABI_VERSION=3)

template <typename T>
inline void ser_pod(std::vector<uint8_t>& out, const T& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(T));
}

template <typename T>
inline bool des_pod(const uint8_t* data, size_t len, size_t& off, T& v) {
    if (off + sizeof(T) > len) return false;
    std::memcpy(&v, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

inline void ser_package(std::vector<uint8_t>& out, const ModelPackage& p) {
    ser_pod(out, p.package_id);
    ser_pod(out, p.model_version);
    ser_pod(out, p.h_version);
    ser_pod(out, p.h_dim);
    ser_pod(out, p.regime_key);
    ser_pod(out, p.max_public_release_seq);
    ser_pod(out, p.val_cos_err);
    ser_pod(out, p.p0_val_cos_err);
    ser_pod(out, p.support_episodes);
    ser_pod(out, p.device_slot);
    ser_pod(out, p.weights);
    ser_pod(out, p.h_basis.state());
}

inline bool des_package(const uint8_t* data, size_t len, size_t& off, ModelPackage& p) {
    HBasisState hs;
    if (!des_pod(data, len, off, p.package_id) ||
        !des_pod(data, len, off, p.model_version) ||
        !des_pod(data, len, off, p.h_version) ||
        !des_pod(data, len, off, p.h_dim) ||
        !des_pod(data, len, off, p.regime_key) ||
        !des_pod(data, len, off, p.max_public_release_seq) ||
        !des_pod(data, len, off, p.val_cos_err) ||
        !des_pod(data, len, off, p.p0_val_cos_err) ||
        !des_pod(data, len, off, p.support_episodes) ||
        !des_pod(data, len, off, p.device_slot) ||
        !des_pod(data, len, off, p.weights) ||
        !des_pod(data, len, off, hs)) return false;
    p.h_basis.set_state_for_test(hs);
    return true;
}

}  // namespace

ModelBank::ModelBank(uint32_t max_model_slots)
    : max_model_slots_(max_model_slots > 0 ? max_model_slots : 8u) {}

void ModelBank::clear() {
    base_.reset();
    regimes_.clear();
    next_pkg_id_ = 1u;
    next_slot_   = 1u;
}

uint32_t ModelBank::preview_slot_for_regime(uint64_t regime_key) const {
    if (regime_key == 0u) return 0u;
    auto it = regimes_.find(regime_key);
    if (it != regimes_.end() && it->second && it->second->device_slot < max_model_slots_) {
        return it->second->device_slot;
    }
    if (max_model_slots_ <= 1u) return 0u;
    // Find first unoccupied slot in [1, max_model_slots_)
    std::vector<uint8_t> occupied(max_model_slots_, 0u);
    occupied[0] = 1u;
    for (const auto& kv : regimes_) {
        if (kv.second && kv.second->device_slot < max_model_slots_) {
            occupied[kv.second->device_slot] = 1u;
        }
    }
    for (uint32_t s = 1u; s < max_model_slots_; ++s) {
        if (!occupied[s]) return s;
    }
    // All slots full: pick lowest-support victim slot (tie-break deterministically by regime_key)
    uint64_t victim_key = 0;
    uint32_t victim_sup = UINT32_MAX;
    uint32_t victim_slot = 1u;
    for (const auto& kv : regimes_) {
        if (!kv.second) continue;
        const bool better = (kv.second->support_episodes < victim_sup) ||
                            (kv.second->support_episodes == victim_sup &&
                             (victim_key == 0 || kv.first < victim_key));
        if (better) {
            victim_sup  = kv.second->support_episodes;
            victim_key  = kv.first;
            victim_slot = kv.second->device_slot;
        }
    }
    return victim_slot;
}

uint32_t ModelBank::allocate_regime_slot(uint64_t regime_key) {
    return preview_slot_for_regime(regime_key);
}

std::shared_ptr<const ModelPackage> ModelBank::install_at_slot(std::shared_ptr<const ModelPackage> pkg,
                                                               uint32_t assigned_slot) {
    if (!pkg || assigned_slot >= max_model_slots_) return nullptr;
    auto copy = std::make_shared<ModelPackage>(*pkg);
    if (copy->package_id == 0) {
        copy->package_id = next_pkg_id_++;
    } else if (copy->package_id >= next_pkg_id_) {
        next_pkg_id_ = copy->package_id + 1u;
    }
    if (copy->regime_key == 0u) {
        copy->device_slot = 0u;
        base_ = copy;
    } else {
        // Evict any OTHER regime currently occupying assigned_slot so two regimes never share a slot.
        for (auto it = regimes_.begin(); it != regimes_.end(); ) {
            if (it->second && it->second->device_slot == assigned_slot && it->first != copy->regime_key) {
                it = regimes_.erase(it);
            } else {
                ++it;
            }
        }
        copy->device_slot = assigned_slot;
        regimes_[copy->regime_key] = copy;
        if (assigned_slot + 1u > next_slot_ && assigned_slot + 1u <= max_model_slots_) {
            next_slot_ = assigned_slot + 1u;
        }
    }
    return copy;
}

bool ModelBank::install_package(std::shared_ptr<const ModelPackage> pkg,
                                uint32_t* out_device_slot) {
    if (!pkg) return false;
    const uint32_t slot = preview_slot_for_regime(pkg->regime_key);
    auto installed = install_at_slot(pkg, slot);
    if (!installed) return false;
    if (out_device_slot) *out_device_slot = installed->device_slot;
    return true;
}

std::shared_ptr<const ModelPackage> ModelBank::route_for_regime(uint64_t regime_key) const {
    if (regime_key != 0) {
        auto it = regimes_.find(regime_key);
        if (it != regimes_.end() && it->second) return it->second;
    }
    return base_;
}

std::vector<std::shared_ptr<const ModelPackage>> ModelBank::active_packages() const {
    std::vector<std::shared_ptr<const ModelPackage>> out;
    if (base_) out.push_back(base_);
    for (const auto& kv : regimes_) {
        if (kv.second) out.push_back(kv.second);
    }
    return out;
}

size_t ModelBank::count() const {
    return (base_ ? 1u : 0u) + regimes_.size();
}

void ModelBank::serialize_state(std::vector<uint8_t>& out) const {
    ser_pod(out, kBankSerMagic);
    ser_pod(out, kBankSerVer);
    const uint32_t pkt_bytes = static_cast<uint32_t>(sizeof(ModelWeightsPacket));
    ser_pod(out, pkt_bytes);
    ser_pod(out, max_model_slots_);
    ser_pod(out, next_pkg_id_);
    ser_pod(out, next_slot_);
    const uint8_t has_base = base_ ? 1u : 0u;
    ser_pod(out, has_base);
    if (base_) ser_package(out, *base_);
    const uint32_t nr = static_cast<uint32_t>(regimes_.size());
    ser_pod(out, nr);
    for (const auto& kv : regimes_) {
        ser_pod(out, kv.first);
        ser_package(out, *kv.second);
    }
}

bool ModelBank::deserialize_state(const uint8_t* data, size_t len) {
    size_t off = 0;
    uint32_t magic = 0, ver = 0, pkt_bytes = 0;
    if (!des_pod(data, len, off, magic) || !des_pod(data, len, off, ver) || !des_pod(data, len, off, pkt_bytes)) return false;
    if (magic != kBankSerMagic || ver != kBankSerVer || pkt_bytes != static_cast<uint32_t>(sizeof(ModelWeightsPacket))) return false;
    uint8_t has_base = 0;
    uint32_t nr = 0;
    if (!des_pod(data, len, off, max_model_slots_) ||
        !des_pod(data, len, off, next_pkg_id_) ||
        !des_pod(data, len, off, next_slot_) ||
        !des_pod(data, len, off, has_base)) return false;
    base_.reset();
    if (has_base) {
        auto bp = std::make_shared<ModelPackage>();
        if (!des_package(data, len, off, *bp)) return false;
        base_ = bp;
    }
    if (!des_pod(data, len, off, nr) || nr > 256u) return false;
    regimes_.clear();
    for (uint32_t i = 0; i < nr; ++i) {
        uint64_t rk = 0;
        auto rp = std::make_shared<ModelPackage>();
        if (!des_pod(data, len, off, rk) || !des_package(data, len, off, *rp)) return false;
        regimes_[rk] = rp;
    }
    return true;
}

}  // namespace v4
