# Exploratory Mathematical Research — Reflexive Algebraic Medium (`I134` / `I135`)

**Branch:** `feat/v4-c12-self-renewing` (V4 and `feat/v4-dev-campaign-12` preserved untouched)  
**Host:** Apple M5 Pro (`m5`, `clang++ -std=c++20 -O3 -mcpu=native`)  
**Status:** Exploratory mathematical prototype — NOT a V5 implementation charter.

---

## Core Principle Investigated

Dissolve the fixed structural separation between **state**, **transformation**, and **modulation** by representing every local unit in the medium as an element $U_i(t) \in \mathbb{R}^{d \times d}$ of an associative algebra:
- **As a state:** $U_i$ is a point in $\mathbb{R}^{d^2}$ with Frobenius inner product.
- **As a transformation:** $U_i$ acts on any $U_j$ via algebraic composition $U_i U_j$.
- **As a modulator:** Spectral/projective/orthogonal structure of $U_i$ scales, gates, or rotates $U_j$, while local competitive responsibility $w(t)$ and local plastic gain $\eta_i(t)$ co-evolve with empirical grounding $g_i(t)$.

All experiments use **zero ground-truth hints**, **zero domain labels**, **zero separate analogy/abstraction/contradiction executives**, and **strict null controls** (`FLAT_SINGLE`, `NOISY_TV`).

---

## Summary of Results

| Exp | File & Scale | Core Question | Key Findings | Honest Limits / Mathematical Insights |
|---|---|---|---|---|
| **A1** | [`exp_a1_reflexive_algebra_m5.json`](exp_a1_reflexive_algebra_m5.json) (`n=32, d=6`) | Can one algebraic pool discover Order-1 ops ($A, B$), cross-domain conjugacy ($C A \approx B C$), composition ($AB$), and non-commuting $[A, B]$ without separate modules? | `UNIFIED_I134`: **`analogy=0.969` (`31/32`)**, **`comm=1.000`**, zero-shot unseen Domain 3 **`D3_ZS_MSE=0.00031`** (`806×` lower than non-reflexive `NO_REFLEXIVE_V4` `0.24989`); **`FLAT_SINGLE FP=0.000`** (`units=1.00`), **`NOISY_TV FP=0.000`** (`units=0.00`), `postEv=0`. | Still used explicit order-1 guard and 3 algebraic operations inside the loop (addressed in A2/A3). |
| **A2** | [`exp_a2_single_equation_field_m5.json`](exp_a2_single_equation_field_m5.json) (`n=24, d=4`) | Can ONE continuous-time gradient-flow energy $\mathcal{F}(U, w)$ discover unlabeled mixed domains + compositions + analogies simultaneously? | Undifferentiated units self-specialized into `A=0.88, B=0.88, D=0.88` (zero domain labels!) + `AB=0.21, C1=0.12, C2=0.17, C3=0.21`; **`FLAT FP=0.000` (`gr=1.00`), `NOISY_TV FP=0.000` (`gr=0.00`)**. | Tug-of-war among multiple grounded pairs pulling the same free unit limited Order-2 recall (`12–21%`). |
| **A3** | [`exp_a3_competitive_algebraic_field_m5.json`](exp_a3_competitive_algebraic_field_m5.json) (`n=24, d=4`) | Does exclusive competitive assignment over grounded pairs cure the tug-of-war? | **`A=1.00, B=1.00, D=1.00` (`24/24`)**, `gr=9.38`, **`AB=0.54, C1=0.54, C2=0.21, C3=0.50`**, low `lateDrift=0.0649`, **`FLAT FP=0.000`**, **`NOISY_TV FP=0.000`**. | Still restricted diamond pairs to `gr_ord1` (`g >= 0.99`). |
| **A4** | [`exp_a4_recursive_closure_m5.json`](exp_a4_recursive_closure_m5.json) (`n=24, d=4, T=2400`) | Can Wave-2 intertwiner $C$ recursively enter $G$ and extrapolate strictly unseen Domain 3 ($E = C B C^\top$) with local plastic modulation $\eta_p(t)$? | `W1(A,B)=1.00@t=35 -> W2(C)=0.50@t=245`, **`lateVel=0.00000`** (exact continuous-time earned quiet!), **`FLAT FP=0.000`**, **`NOISY_TV FP=0.000`**. | **Honest negative + symmetry theorem (`W3=0.04`):** From a single pair $(A, B)$, $C$ is only identifiable up to the centralizer $\text{Cent}(A)$ ($C' = C R$ satisfies $C'A = BC'$ identically, but $R B R^\top \neq B$). Uniquely pinning down $C$ for exact extrapolation requires either a second paired anchor or a second non-commuting operator pair with trivial centralizer intersection. |
