// Focused unit tests for SynapticContinuum V4 SemanticMicroscope (Issue #93).
// Tests: RFC 8259 JSON escaping, finite numbers, manifest SHA & row-ID validation,
// bounded queue try-lock drop behavior, <=32 KiB progressive capping, multi-file
// rotation & restart sequence persistence, and observer-off suppression.

#include "../runtime/microscope.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string read_all(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

void write_file(const fs::path& p, const std::string& s) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void test_json_escaping_and_finite() {
    std::string nasty = "a\"b\\c\nd\re\tf\b\x01\x1f utf8:\xc3\xa9";
    std::string esc = v4::SemanticMicroscope::escape_json_string(nasty);
    assert(esc.find("\\\"") != std::string::npos);
    assert(esc.find("\\\\") != std::string::npos);
    assert(esc.find("\\n") != std::string::npos);
    assert(esc.find("\\r") != std::string::npos);
    assert(esc.find("\\t") != std::string::npos);
    assert(esc.find("\\b") != std::string::npos);
    assert(esc.find("\\u0001") != std::string::npos);
    assert(esc.find("\\u001f") != std::string::npos);
    assert(esc.find("\xc3\xa9") != std::string::npos);

    v4::GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);
    geom.model_id = "test-model";
    v4::SemanticMicroscope ms;
    fs::path tmp = fs::temp_directory_path() / "v4_ms_test_esc";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    assert(ms.configure((tmp / "microscope_samples.jsonl").string(), 1000, "", "", geom));

    v4::MicroscopeCaptureV2 cap;
    cap.lifetime_ms = 1234;
    cap.act_id = v4::ActId{1ULL, 42ULL};
    cap.traj_id = v4::TrajId{1ULL, 7ULL};
    cap.group_id = v4::GroupId{1ULL, 3ULL};
    cap.has_primary_z = true;
    cap.primary_z[0] = 1.0f;
    cap.primary_z[1] = std::numeric_limits<float>::quiet_NaN();
    cap.primary_z[2] = std::numeric_limits<float>::infinity();
    cap.primary_z[3] = -std::numeric_limits<float>::infinity();
    cap.mod_m[0] = std::numeric_limits<float>::quiet_NaN();
    cap.active_law_weights = "law\"with\nctrl\x07";
    cap.specific_evidence.has_exact = false;
    cap.has_run_global_err = true;
    cap.run_global_last_matched_err = 0.25f;

    bool partial = false;
    std::string line = ms.format_record_v2_for_test(cap, 99, &partial);
    assert(!partial);
    assert(line.find("\"schema\":2") != std::string::npos);
    assert(line.find("\"sample_id\":\"1:99\"") != std::string::npos);
    assert(line.find("NaN") == std::string::npos);
    assert(line.find("inf") == std::string::npos);
    assert(line.find("\"specific_evidence\":null") != std::string::npos);
    assert(line.find("\"matched_obs_cos_err\":null") != std::string::npos);
    assert(line.find("\"run_global_last_matched_err\":0.25") != std::string::npos);
    assert(line.find("\\u0007") != std::string::npos);
    ms.stop();
    fs::remove_all(tmp);
    std::cout << "[PASS] test_json_escaping_and_finite\n";
}

void test_manifest_validation_real_and_corrupt() {
    const std::string real_fixture = "/mnt/work/v4_scratch/fixtures/v4_world_eg2.bin";
    const std::string real_manifest = "configs/v4_world_eg2_manifest.json";
    if (!fs::exists(real_fixture) || !fs::exists(real_manifest)) {
        std::cout << "[SKIP] test_manifest_validation_real_and_corrupt (fixture/manifest missing)\n";
        return;
    }
    v4::GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);
    fs::path tmp = fs::temp_directory_path() / "v4_ms_test_manifest";
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // 1. Real manifest + fixture must pass
    {
        v4::SemanticMicroscope ms;
        bool ok = ms.configure((tmp / "ok.jsonl").string(), 1000, real_fixture, real_manifest, geom);
        assert(ok);
        assert(ms.anchors_loaded());
        assert(ms.manifest_valid());
        assert(ms.last_error().empty());
        ms.stop();
    }

    // 2. Bad SHA-256 must fail validation
    {
        std::string m = read_all(real_manifest);
        auto pos = m.find("b7a0ddcc105ab6ea8d4d00e0b7a95dff64cf4b96172126dd09bffa5c71c2be20");
        assert(pos != std::string::npos);
        m.replace(pos, 64, std::string(64, '0'));
        fs::path bad_sha = tmp / "bad_sha.json";
        write_file(bad_sha, m);

        v4::SemanticMicroscope ms;
        bool ok = ms.configure((tmp / "bad1.jsonl").string(), 1000, real_fixture, bad_sha.string(), geom);
        assert(!ok);
        assert(!ms.manifest_valid());
        assert(ms.last_error().find("fixture_sha256 mismatch") != std::string::npos);
        ms.stop();
    }

    // 3. Shifted/misaligned row id must fail validation
    {
        std::string m = read_all(real_manifest);
        auto pos = m.find("\"id\": 0,");
        assert(pos != std::string::npos);
        m.replace(pos, 8, "\"id\": 1,");
        fs::path bad_id = tmp / "bad_id.json";
        write_file(bad_id, m);

        v4::SemanticMicroscope ms;
        bool ok = ms.configure((tmp / "bad2.jsonl").string(), 1000, real_fixture, bad_id.string(), geom);
        assert(!ok);
        assert(!ms.manifest_valid());
        assert(!ms.last_error().empty());
        ms.stop();
    }

    fs::remove_all(tmp);
    std::cout << "[PASS] test_manifest_validation_real_and_corrupt\n";
}

void test_bounded_record_cap_and_history_drop() {
    v4::GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);
    v4::SemanticMicroscope ms;
    fs::path tmp = fs::temp_directory_path() / "v4_ms_test_cap";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    assert(ms.configure((tmp / "cap.jsonl").string(), 1000, "", "", geom));

    v4::MicroscopeCaptureV2 cap;
    cap.lifetime_ms = 5000;
    cap.act_id = v4::ActId{1ULL, 12345ULL};
    cap.traj_id = v4::TrajId{1ULL, 99ULL};
    cap.group_id = v4::GroupId{1ULL, 11ULL};
    cap.has_primary_z = true;
    for (uint32_t i = 0; i < v4::V4_DIM; ++i) cap.primary_z[i] = 0.0625f + static_cast<float>(i) * 0.0001f;
    // Fill 8 full history points with long vectors -> likely exceeds 32 KiB if full decimal precision
    cap.history_count = 8;
    for (uint8_t h = 0; h < 8; ++h) {
        cap.history[h].act_id = v4::ActId{1ULL, 100ULL + h};
        cap.history[h].group_id = v4::GroupId{1ULL, 11ULL};
        cap.history[h].has_vec = true;
        for (uint32_t i = 0; i < v4::V4_DIM; ++i) {
            cap.history[h].z_256[i] = 0.123456f * ((i + h) % 7 + 1);
        }
    }
    cap.alt_count = 2;
    for (uint8_t a = 0; a < 2; ++a) {
        cap.alternatives[a].has_vec = true;
        cap.alternatives[a].is_committed = (a == 0);
        cap.alternatives[a].act_id = v4::ActId{1ULL, 500ULL + a};
        cap.alternatives[a].traj_id = v4::TrajId{1ULL, 600ULL + a};
        for (uint32_t i = 0; i < v4::V4_DIM; ++i) cap.alternatives[a].z_256[i] = 0.234567f;
    }

    bool partial = false;
    std::string line = ms.format_record_v2_for_test(cap, 1, &partial);
    assert(line.size() <= v4::SemanticMicroscope::kMaxRecordBytes);
    // Required IDs must ALWAYS survive intact
    assert(line.find("\"act_id\":\"1:12345\"") != std::string::npos);
    assert(line.find("\"traj_id\":\"1:99\"") != std::string::npos);
    assert(line.find("\"group_id\":\"1:11\"") != std::string::npos);
    assert(line.back() == '\n');
    ms.stop();
    fs::remove_all(tmp);
    std::cout << "[PASS] test_bounded_record_cap_and_history_drop (len=" << line.size() << " partial=" << partial << ")\n";
}

void test_rotation_and_restart_seq() {
    v4::GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);
    fs::path tmp = fs::temp_directory_path() / "v4_ms_test_rot";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const fs::path out = tmp / "microscope_samples.jsonl";

    // Use minimum 64 KiB total cap (4 x 32 KiB max_file_bytes min clamp) -> write ~80 small/medium records to rotate.
    {
        v4::SemanticMicroscope ms;
        assert(ms.configure(out.string(), 0, "", "", geom));
        assert(!ms.enabled());
        v4::MicroscopeCaptureV2 cap;
        cap.lifetime_ms = 100;
        assert(!ms.try_capture(cap));  // disabled -> zero capture
        assert(ms.samples_written() == 0);
        ms.stop();
    }

    uint64_t first_written = 0;
    {
        v4::SemanticMicroscope ms;
        assert(ms.configure(out.string(), 10, "", "", geom, 64ULL * 1024ULL, 7ULL, "testhost", "run1", "lin1"));
        for (int i = 0; i < 45; ++i) {
            v4::MicroscopeCaptureV2 cap;
            cap.lifetime_ms = 1000 + i * 20;
            cap.act_id = v4::ActId{7ULL, static_cast<uint64_t>(i + 1)};
            cap.traj_id = v4::TrajId{7ULL, 1ULL};
            cap.group_id = v4::GroupId{7ULL, 1ULL};
            cap.has_primary_z = true;
            for (uint32_t d = 0; d < v4::V4_DIM; ++d) cap.primary_z[d] = 0.0625f;
            ms.try_capture(cap);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ms.stop();
        first_written = ms.samples_written();
        assert(first_written >= 30);
    }
    assert(fs::exists(out));
    assert(fs::exists(tmp / "microscope_samples.jsonl.1"));

    // Restart with same ns_epoch=7 -> sequence must continue above previous max, not reset to 7:1!
    {
        v4::SemanticMicroscope ms;
        assert(ms.configure(out.string(), 10, "", "", geom, 64ULL * 1024ULL, 7ULL, "testhost", "run1", "lin1"));
        v4::MicroscopeCaptureV2 cap;
        cap.lifetime_ms = 99999;
        cap.act_id = v4::ActId{7ULL, 999ULL};
        cap.traj_id = v4::TrajId{7ULL, 1ULL};
        cap.group_id = v4::GroupId{7ULL, 1ULL};
        cap.has_primary_z = true;
        ms.try_capture(cap);
        ms.stop();
        assert(ms.samples_written() == 1);
    }
    std::string tail = read_all(out);
    assert(tail.find("\"sample_id\":\"7:1\"") == std::string::npos);
    assert(tail.find("\"act_id\":\"7:999\"") != std::string::npos);

    fs::remove_all(tmp);
    std::cout << "[PASS] test_rotation_and_restart_seq (first_written=" << first_written << ")\n";
}

void test_queue_drop_on_flood() {
    v4::GeometryProfile geom;
    geom.init_matryoshka_identity_scaled(1ULL, 1u);
    fs::path tmp = fs::temp_directory_path() / "v4_ms_test_flood";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    v4::SemanticMicroscope ms;
    assert(ms.configure((tmp / "microscope_samples.jsonl").string(), 1, "", "", geom, 2ULL * 1024ULL * 1024ULL, 1ULL));

    // Burst 500 captures synchronously without sleeping; queue cap is 32 so drops or writes must account for all 500.
    int accepted = 0;
    for (int i = 0; i < 500; ++i) {
        v4::MicroscopeCaptureV2 cap;
        cap.lifetime_ms = static_cast<uint64_t>(i);
        cap.act_id = v4::ActId{1ULL, static_cast<uint64_t>(i + 1)};
        cap.has_primary_z = true;
        if (ms.try_capture(cap)) ++accepted;
    }
    ms.stop();
    auto st = ms.stats();
    assert(static_cast<uint64_t>(accepted) == st.samples_written);
    assert(st.samples_written + st.samples_dropped == 500ULL);
    assert(st.samples_dropped > 0ULL);
    fs::remove_all(tmp);
    std::cout << "[PASS] test_queue_drop_on_flood (written=" << st.samples_written
              << " dropped=" << st.samples_dropped << ")\n";
}

}  // namespace

int main() {
    test_json_escaping_and_finite();
    test_manifest_validation_real_and_corrupt();
    test_bounded_record_cap_and_history_drop();
    test_rotation_and_restart_seq();
    test_queue_drop_on_flood();
    std::cout << "All microscope C++ unit tests passed.\n";
    return 0;
}
