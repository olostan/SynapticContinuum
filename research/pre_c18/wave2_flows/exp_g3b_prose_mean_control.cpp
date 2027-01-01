// Pre-C18 Wave 2 — Exp G3b: Honest Regression-to-the-Mean Control on Real D=256 Prose!
// Catches and tests the confound in Exp G3: does FrenetFlow(c1,c2) actually beat
// Mean3 = (z0+z1+z2)/3 and GlobalTrainMean on real D=256 prose, or was G3's gain
// mostly regression-to-the-mean?

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

constexpr int D = 256;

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

static float vdot(const float* a, const float* b) { float s = 0; for (int d = 0; d < D; ++d) s += a[d]*b[d]; return s; }
static float vnorm(const float* a) { return std::sqrt(vdot(a, a) + 1e-12f); }
static float vdist2(const float* a, const float* b) { float s = 0; for (int d = 0; d < D; ++d) { float df = a[d]-b[d]; s += df*df; } return s; }

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "docs/pre_c18_evidence/exp_g3b_prose_mean_control.json";
    const std::string p09 = "/mnt/work/v4_scratch/campaign09/real_prose_worlds/";
    const std::string p10 = "/mnt/work/v4_scratch/campaign10/real_prose_inquiry/";
    struct Spec { const char* name; std::string path; };
    std::vector<Spec> specs = {
        {"CONJ", p09 + "conj_curr.bin"}, {"LIN", p09 + "lin_curr.bin"},
        {"HSTA", p10 + "hist_a_curr.bin"}, {"HSTB", p10 + "hist_b_curr.bin"},
        {"SHUF", p09 + "shuf_curr.bin"}
    };

    printf("=== Pre-C18 Exp G3b: Honest Regression-to-Mean Control on Real D=256 Prose ===\n");
    printf("%-6s | Pers    Mean3((z0+z1+z2)/3)  GlobalMean  FrenetFlow | Beats_Mean3?  Beats_GlobalMean?\n", "Stream");
    std::ofstream jf(out_json);
    jf << "{\n  \"exp\": \"pre_c18_exp_g3b_prose_mean_control\",\n  \"streams\": [\n";

    for (size_t i = 0; i < specs.size(); ++i) {
        int N = 0; std::vector<float> seq;
        if (!load_bin_256(specs[i].path, N, seq)) return 1;
        // Global train mean [0..120)
        float gmean[D] = {0};
        for (int t = 0; t < 120; ++t) for (int d = 0; d < D; ++d) gmean[d] += seq[t*D+d] / 120.0f;
        // Fit Frenet (c1, c2) on [0..120)
        double s1 = 0, s2 = 0; int cnt = 0;
        float d1[D], d2[D], dn[D], e1[D], acc[D], perp[D], e2[D];
        for (int t = 2; t + 1 < 120; ++t) {
            const float *z0=&seq[(t-2)*D], *z1=&seq[(t-1)*D], *z2=&seq[t*D], *z3=&seq[(t+1)*D];
            for (int d = 0; d < D; ++d) { d1[d]=z1[d]-z0[d]; d2[d]=z2[d]-z1[d]; dn[d]=z3[d]-z2[d]; }
            float l2 = vnorm(d2); if (l2 < 1e-5f) continue;
            for (int d = 0; d < D; ++d) { e1[d]=d2[d]/l2; acc[d]=d2[d]-d1[d]; }
            float p = vdot(acc, e1);
            for (int d = 0; d < D; ++d) perp[d]=acc[d]-p*e1[d];
            float pn = vnorm(perp);
            s1 += vdot(dn, e1)/l2;
            if (pn > 1e-4f) { for (int d=0;d<D;++d) e2[d]=perp[d]/pn; s2 += vdot(dn, e2)/l2; }
            cnt++;
        }
        float c1 = (float)(s1/cnt), c2 = (float)(s2/cnt);

        double mp=0, mm3=0, mgm=0, mfl=0; int ec=0;
        for (int t = 140; t + 1 < std::min(N, 220); ++t) {
            const float *z0=&seq[(t-2)*D], *z1=&seq[(t-1)*D], *z2=&seq[t*D], *z3=&seq[(t+1)*D];
            float m3[D], fl[D];
            for (int d=0;d<D;++d) { m3[d]=(z0[d]+z1[d]+z2[d])/3.0f; d1[d]=z1[d]-z0[d]; d2[d]=z2[d]-z1[d]; }
            float l2 = vnorm(d2);
            for (int d=0;d<D;++d) { e1[d]=d2[d]/l2; acc[d]=d2[d]-d1[d]; }
            float p = vdot(acc, e1);
            for (int d=0;d<D;++d) perp[d]=acc[d]-p*e1[d];
            float pn = vnorm(perp);
            for (int d=0;d<D;++d) fl[d] = z2[d] + (c1*e1[d] + c2*((pn>1e-4f)?perp[d]/pn:0.0f))*l2;
            mp += vdist2(z2, z3); mm3 += vdist2(m3, z3); mgm += vdist2(gmean, z3); mfl += vdist2(fl, z3);
            ec++;
        }
        mp/=ec; mm3/=ec; mgm/=ec; mfl/=ec;
        printf("%-6s | %.4f       %.4f           %.4f      %.4f   |     %-5s         %-5s\n",
               specs[i].name, mp, mm3, mgm, mfl, (mfl < mm3 ? "YES" : "NO"), (mfl < mgm ? "YES" : "NO"));
        jf << "    {\"name\":\"" << specs[i].name << "\",\"pers\":" << mp << ",\"mean3\":" << mm3
           << ",\"global_mean\":" << mgm << ",\"frenet_flow\":" << mfl << "}" << (i+1<specs.size()?",":"") << "\n";
    }
    jf << "  ]\n}\n";
    return 0;
}
