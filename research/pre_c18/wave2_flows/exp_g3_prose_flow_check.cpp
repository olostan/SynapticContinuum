// Pre-C18 Foundational Wave 2 — Exp G3: Real D=256 Cached Prose Trajectory-Shape Reality Check!
// Honestly tests whether real cached llama.cpp D=256 prose streams (CONJ, LIN, HSTA, HSTB, SHUF)
// exhibit reusable intrinsic local trajectory shapes (Frenet velocity+curvature flow generators)
// that improve next-step prediction over Persistence & Momentum on held-out transitions [140..220),
// OR whether real prose embeddings falsify smooth low-curvature trajectory geometry!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace exp_g3 {

constexpr int D = 256;
using Vec = std::vector<float>;

static bool load_bin_256(const std::string& path, int& N, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[2] = {0, 0};
    f.read(reinterpret_cast<char*>(hdr), 8);
    if (!f || hdr[1] != 256u) return false;
    N = (int)hdr[0];
    out.resize((size_t)N * D);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)out.size() * sizeof(float));
    return (bool)f;
}

static float vdot(const float* a, const float* b) {
    float s = 0; for (int d = 0; d < D; ++d) s += a[d]*b[d]; return s;
}
static float vnorm(const float* a) { return std::sqrt(vdot(a, a) + 1e-12f); }
static float vdist2(const float* a, const float* b) {
    float s = 0; for (int d = 0; d < D; ++d) { float df = a[d]-b[d]; s += df*df; } return s;
}

// Fit intrinsic Frenet flow (c1 along velocity, c2 along normal curvature) on training sequence [0..120)
static void fit_frenet_flow(const std::vector<float>& seq, int n_train, float& c1, float& c2) {
    double s1 = 0, s2 = 0; int cnt = 0;
    float d1[D], d2[D], dn[D], e1[D], acc[D], perp[D], e2[D];
    for (int t = 2; t + 1 < n_train; ++t) {
        const float* z0 = &seq[(t-2)*D];
        const float* z1 = &seq[(t-1)*D];
        const float* z2 = &seq[t*D];
        const float* z3 = &seq[(t+1)*D];
        for (int d = 0; d < D; ++d) { d1[d] = z1[d]-z0[d]; d2[d] = z2[d]-z1[d]; dn[d] = z3[d]-z2[d]; }
        float l2 = vnorm(d2);
        if (l2 < 1e-5f) continue;
        for (int d = 0; d < D; ++d) { e1[d] = d2[d]/l2; acc[d] = d2[d]-d1[d]; }
        float p = vdot(acc, e1);
        for (int d = 0; d < D; ++d) perp[d] = acc[d] - p*e1[d];
        float pn = vnorm(perp);
        s1 += vdot(dn, e1) / l2;
        if (pn > 1e-4f) {
            for (int d = 0; d < D; ++d) e2[d] = perp[d]/pn;
            s2 += vdot(dn, e2) / l2;
        }
        cnt++;
    }
    c1 = (cnt > 0) ? (float)(s1 / cnt) : 0.0f;
    c2 = (cnt > 0) ? (float)(s2 / cnt) : 0.0f;
}

static float eval_frenet(const std::vector<float>& seq, int start, int end, float c1, float c2) {
    double tot = 0; int cnt = 0;
    float d1[D], d2[D], e1[D], acc[D], perp[D], pred[D];
    for (int t = start; t + 1 < end; ++t) {
        const float* z0 = &seq[(t-2)*D];
        const float* z1 = &seq[(t-1)*D];
        const float* z2 = &seq[t*D];
        const float* z3 = &seq[(t+1)*D];
        for (int d = 0; d < D; ++d) { d1[d] = z1[d]-z0[d]; d2[d] = z2[d]-z1[d]; }
        float l2 = vnorm(d2);
        for (int d = 0; d < D; ++d) { e1[d] = d2[d]/l2; acc[d] = d2[d]-d1[d]; }
        float p = vdot(acc, e1);
        for (int d = 0; d < D; ++d) perp[d] = acc[d] - p*e1[d];
        float pn = vnorm(perp);
        for (int d = 0; d < D; ++d) {
            float e2d = (pn > 1e-4f) ? (perp[d]/pn) : 0.0f;
            pred[d] = z2[d] + (c1 * e1[d] + c2 * e2d) * l2;
        }
        tot += vdist2(pred, z3);
        cnt++;
    }
    return (cnt > 0) ? (float)(tot / cnt) : 0.0f;
}

} // namespace exp_g3

int main(int argc, char** argv) {
    using namespace exp_g3;
    std::string out_json = (argc > 1) ? argv[1] : "docs/pre_c18_evidence/exp_g3_prose_flow_check.json";
    const std::string p09 = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    const std::string p10 = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/";
    struct Spec { const char* name; std::string path; };
    std::vector<Spec> specs = {
        {"CONJ", p09 + "conj_curr.bin"},
        {"LIN",  p09 + "lin_curr.bin"},
        {"HSTA", p10 + "hist_a_curr.bin"},
        {"HSTB", p10 + "hist_b_curr.bin"},
        {"SHUF", p09 + "shuf_curr.bin"}
    };

    printf("=== Pre-C18 Wave 2 Exp G3: Real D=256 Prose Intrinsic Flow-Shape Reality Check ===\n");
    printf("%-6s | Learned(c1, c2)       | Persistence  NaiveMomentum(1,0)  FrenetFlow(c1,c2) | Delta_vs_Pers\n", "Stream");
    std::ofstream jf(out_json);
    jf << "{\n  \"exp\": \"pre_c18_exp_g3_prose_flow_check\",\n  \"streams\": [\n";

    for (size_t i = 0; i < specs.size(); ++i) {
        int N = 0; std::vector<float> seq;
        if (!load_bin_256(specs[i].path, N, seq)) return 1;
        float c1 = 0, c2 = 0;
        fit_frenet_flow(seq, 120, c1, c2);
        float m_pers = eval_frenet(seq, 140, std::min(N, 220), 0.0f, 0.0f);
        float m_mom  = eval_frenet(seq, 140, std::min(N, 220), 1.0f, 0.0f);
        float m_flow = eval_frenet(seq, 140, std::min(N, 220), c1, c2);
        printf("%-6s | (%+.3f, %+.3f)    |   %.4f          %.4f              %.4f       | %+.4f\n",
               specs[i].name, c1, c2, m_pers, m_mom, m_flow, m_flow - m_pers);
        jf << "    {\"name\":\"" << specs[i].name << "\",\"c1\":" << c1 << ",\"c2\":" << c2
           << ",\"mse_pers\":" << m_pers << ",\"mse_mom\":" << m_mom << ",\"mse_flow\":" << m_flow
           << "}" << (i + 1 < specs.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
