<div align="center">

# 🔒 libsharea

**A kernel-level, protocol-pluggable secure inference library**
**kernel 级、协议后端可插拔的安全推理基础运算库**

*libsharea = lib + share(a) — a library where secrets are shared, safely.*

![C++20](https://img.shields.io/badge/C++-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-%E2%89%A53.16-064F8C?style=flat-square&logo=cmake&logoColor=white)
![MPC](https://img.shields.io/badge/security-semi--honest%20%2B%20malicious--abort-green?style=flat-square)
![Tests](https://img.shields.io/badge/ctest-31%2F31-brightgreen?style=flat-square)
![Platforms](https://img.shields.io/badge/platform-aarch64%20NEON%20%7C%20x86-blueviolet?style=flat-square)

</div>

---

**libsharea** is a secure-inference **base-computation library** for security
researchers. It implements the 2-party client–server setting (semi-honest
by default, designated-party malicious via MAC-verified Beaver) plus a 3PC
RSS algebra layer, with three core properties:

1. **Kernel-level.** Every neural-network operator — MatMul, Conv, ReLU,
   Transformer ops — is exposed as a composable kernel
   (`SecureMatMul(shape, "ot")`), not a compiled black box. You can read,
   replace, and benchmark every protocol layer.
2. **Protocol-pluggable.** The same operator ships with swappable
   cryptographic backends — `ot`, `he` (SEAL/BFV), `fss` (DCF), `gc`,
   `poly`, `fusion` (malicious-abort) — selected by one string. Registering
   your own protocol backend requires implementing one interface and one
   macro; library core stays untouched.
3. **Offline/online as a first-class citizen.** Preprocessing material
   (OT correlations, FSS keys, Beaver triples — dealer, IKNP-interactive,
   or Silent-OT-interactive generated) has an explicit pool/scheduler
   abstraction, so the offline phase can be studied, replaced
   (simulated-TEE material source included), or benchmarked separately.
   A security-level filter rejects backends below the pipeline's declared
   threat model (no silent security downgrades).

It is **research-grade, not production-ready** — constant-time guarantees
are still being hardened (see [docs/ct-inventory.md](docs/ct-inventory.md));
the FSS Gen has a documented privacy limitation (see honesty section below).

## Who is this for & positioning

| If you are… | Use libsharea to… | Alternatives and why they don't fit |
| --- | --- | --- |
| a **protocol researcher** | prototype a new backend for MatMul/Conv/Transformer ops and benchmark it against ot/he/fss/gc under one frozen schema, without touching library core | SecretFlow-SPU: protocol VM is a compiled black box; MP-SPDZ: no ML-operator kernels or ML benchmarks |
| a **PPML engineer** | embed secure MatMul/ReLU/attention into your own service via C++/Python APIs, with explicit offline/online separation for pipelining | CrypTen: 3PC-RSS only, one protocol, no pluggable backends |
| a **paper author** | reproduce per-operator micro-benchmarks apples-to-apples (communication in bytes from `IChannel` counters, latency split offline/online, security level per backend) | paper artifacts: single-protocol research prototypes, rarely reusable as a library |

**The differentiator in one line**: where SPU gives you a VM that *compiles*
your model into a fixed protocol, libsharea gives you the *protocol layer
itself* as composable, replaceable, measurable kernels — closer to BLAS than
to a framework.

## A taste of libsharea

```cpp
// Client–server 2PC: server holds W, client holds x — neither learns the other.
using namespace sharea;

SecureMatMul mm({.M = 512, .K = 1024, .N = 512}, /*backend=*/"ot");
mm.offline(party, pool);                        // input-independent phase
auto y = mm.online(party,                       // 1 round online
                   {share_arg(x), local_plain(W)});

SecureReLU relu(1024, "fss");                   // DCF-based, 1 round/elem
```

Adding your own MatMul protocol backend:

```cpp
// ops/backends/mymath/ — implement the kernel interface, register it, done.
class MyMatMul : public IBackendKernel { /* offline/online/meta */ };
SCL_REGISTER_BACKEND("matmul", "mymath", MyMatMul);
```

## Quick start (TL;DR)

Linux / aarch64 (gcc ≥ 10, cmake ≥ 3.16):

```bash
git clone https://github.com/tianshuozhang/libsharea.git
cd libsharea
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure          # 21/21

# MNIST LeNet (fc-chain) two-party simulation vs plaintext oracle
python3 examples/mnist_lenet/gen_data.py
./build/examples/mnist_lenet examples/mnist_lenet/lennet_fc_data.bin

# kernel-level micro-benchmarks (frozen schema scl-bench/1.0)
./build/benchmarks/bench_matmul && ./build/benchmarks/bench_relu
```

HE backend needs [Microsoft SEAL](https://github.com/microsoft/SEAL) v4.7.3 —
build steps are recorded in [docs/seal-trybuild-m1.md](docs/seal-trybuild-m1.md).

## Status

| Milestone | Scope | Status |
| --- | --- | --- |
| **M1** | 2PC base: AES-CTR PRG (NEON), Base OT + IKNP/KOS, Silent OT, DCF, additive shares, truncation, MatMul-ot + ReLU-fss, MNIST e2e, micro-bench framework | ✅ shipped |
| **M2** | Conv (im2col), HE (BFV/SEAL) MatMul, GC comparison, edBits A↔B + deterministic truncation, CIFAR ResNet-18 (mini), Pika-caliber benchmarks, DCF 372× speedup | ✅ shipped |
| **M3** | Transformer ops (GELU / Softmax / LayerNorm / Embedding), operator fusion (ln_fused), pybind11, BERT-mini e2e, transformer benches | ✅ shipped |
| **M4** | SPDZ MAC layer, 3PC RSS, designated-party malicious (Fusion), FSS cut-and-choose, simulated-TEE material source, security-level filter, adversary suite | ✅ core shipped (both-party ZK research-grade: debt) |
| **M5** | Docs, tutorials, CI, wheel, Apache-2.0, 0.1.0 release | ✅ this release |

## Benchmarks (NCS aarch64, gcc 10.3, Release)

| op | backend | shape | latency | online comm | accuracy |
| --- | --- | --- | --- | --- | --- |
| matmul | ot | 64×64×64 | 0.35 ms | 128 KB | exact 100% |
| matmul | ot | 128×128×128 | 3.7 ms | 512 KB | exact 100% |
| matmul | ot | 512×1024×512 | 2.63 s | 16 MB | exact 100% |
| relu | fss | n=10³ | 0.7 ms | 48 KB | exact 100% |
| relu | fss | n=10⁶ | **1.88 s** | 48 MB | exact 100% |
| gelu | ot | n=768 | 0.45 ms | 0.54 MB | 134 ULP@2²⁰ / 1.000 |
| layernorm | ot | n=768 | 0.43 ms | 100 KB | 257 ULP@2¹⁴ / 0.999 |
| embedding | ot | 1000×768 | 22 ms | 24.6 MB | exact 100% |
| ln_fused | ot | 8×768×768 | 31 ms | 10.4 MB | 550 ULP@2¹⁴ / 0.951 |
| BERT-mini e2e | ot | 2L·H768·V1000 | 320 ms | 260 MB | 540 ULP@2¹⁴ / 0.9999 |

**Post-release debt-paydown numbers** (same environment):

| metric | before | after | speedup |
| --- | --- | --- | --- |
| relu (fss) n=10⁶ | 700 s | 1.88 s | 372× |
| triple offline core frames (n=4, Silent vs Gilboa-IKNP) | 45,056 B | 12,288 B | 3.67× comm cut |
| Silent OT offline e-frame | O(κ·m/8) linear | O(κ)=4 KB flat | 79.6× @ m=10⁴ |

Softmax n=768 converges after z0(n) parameterization (was: total distortion
under n=8-calibrated z0). Full data:
[`benchmarks/results/`](benchmarks/results/). Literature reference points
(Pika USENIX'23 LAN) are embedded in `benchmarks/bench_pika_comparison` for
apples-to-apples framing; gap analysis is tracked honestly in
[PROGRESS.md](PROGRESS.md).

## Capability matrix (what works today, all ctest-verified)

| capability | status | evidence |
| --- | --- | --- |
| 2PC operator kernels: MatMul · Conv · ReLU · AvgPool · GELU · Softmax · LayerNorm · Embedding · ln_fused | ✅ | 31 test suites; plaintext-exact or ULP-budgeted cross-checks |
| 6 pluggable backends: ot · he (BFV/SEAL) · fss (DCF) · gc · poly · fusion (malicious-abort) | ✅ | registry lookup by one string; meta carries SecurityLevel |
| Malicious security (designated-party, MAC-verified) + FSS cut-and-choose + adversary suite | ✅ | tamper detection 1−2⁻⁶⁴ measured; TamperChannel injection |
| True 3-party RSS topology (dual-channel runtime) + TEE-preprocess (simulated) | ✅ | echo-verified broadcast; in-protocol frame-tamper detection |
| Beaver triples from 3 interchangeable sources: dealer · IKNP-interactive · Silent-OT | ✅ | kernel online code unchanged across sources |
| Offline/online as first-class citizen | ✅ | explicit MaterialPool + per-phase benchmark timing |
| Security-level filter (no silent downgrade) | ✅ | semi-honest backend rejected in malicious pipeline (tested) |
| End-to-end demos: MNIST LeNet · CIFAR ResNet-18 (mini) · BERT-mini | ✅ | plaintext-oracle matched |
| Python bindings (pybind11) | ✅ | wheel builds; import + ops smoke-tested |
| Micro-benchmark framework (scl-bench/1.1) | ✅ | op × backend × shape × network, bytes from IChannel counters |
| GPU backends | 📐 designed-in, not benchmarked | dispatch seam ready (see honesty section) |
| Real pretrained BERT-base weights · attention segment | 📋 roadmap | dev env has no HuggingFace; see honesty section |

## Architecture

```
┌───────────────────────────────────────────────────┐
│  api/        C++ API · pybind11 (M3)               │
├───────────────────────────────────────────────────┤
│  ops/        kernels: MatMul · Conv · ReLU · Pool  │
│   /backends/ protocol×operator combos:            │
│              ot · he · fss · gc (3pc/tee → M4)    │
├───────────────────────────────────────────────────┤
│  share/      AdditiveShare · Boolean · A↔B ·      │
│              truncation (probabilistic/deterministic) │
│  runtime/    Party · IChannel · MaterialPool ·     │
│              thread pool · scheduler               │
├───────────────────────────────────────────────────┤
│  crypto/     prg (AES-CTR/NEON) · ot (NP/IKNP/    │
│              KOS/Silent) · fss (DCF) · he (SEAL) · │
│              garble (half-gates) — pure algorithms │
├───────────────────────────────────────────────────┤
│  registry/   backend registry + SecurityLevel      │
│  utils/      Result<T> · SecureBuffer · wipe       │
└───────────────────────────────────────────────────┘
```

Dependency rule: strictly downward — protocol implementers touch only
`crypto/` + `registry/`; the architecture is enforced by CI scripts
(`tools/check-deps.sh` and friends).

## Correctness methodology

Every kernel PR must pass three layers (see
[docs/coding-standard.md](docs/coding-standard.md) §8):

1. **Plaintext cross-check** — exact-match against a cleartext oracle;
2. **Protocol simulation** — two-party sim over `SimChannel`;
3. **Real network** — cross-process TCP (`tests/net`).

Crypto primitives carry NIST KATs (AES FIPS-197 / SP 800-38A), a 16-bit DCF
full-domain sweep (65,536 points × 7 α × 3 Δ), KOS tamper detection, and an
inventory of constant-time obligations ([docs/ct-inventory.md](docs/ct-inventory.md)).

## Documentation

- [docs/development-plan.md](docs/development-plan.md) — frozen dev plan:
  architecture, coupling rules, extensibility mechanisms, M1–M5 task
  breakdown, multi-agent orchestration protocol (doc-driven development)
- [docs/coding-standard.md](docs/coding-standard.md) — C++ standard with
  MPC-specific rules: constant-time annotation, secure erasure, RNG
  discipline, wraparound labeling, secret-log bans
- [docs/survey-2026-11.md](docs/survey-2026-11.md) — literature survey:
  CrypTFlow2 / Pika / Grotto / BumbleBee / BLB / SMASH technology routes
- [docs/truncation-comparison.md](docs/truncation-comparison.md) — truncation
  route decision record: probabilistic (128× less online traffic) vs
  edBits deterministic (zero low-bits leakage), four-dimension comparison
  + scenario-based selection guide
- [benchmarks/SCHEMA.md](benchmarks/SCHEMA.md) — frozen micro-bench schema
- [PROGRESS.md](PROGRESS.md) — live progress + honest debt ledger

## Known limitations (honesty section)

- **Security**: semi-honest is the default; designated-party malicious
  (Fusion backend, MAC-verified Beaver with abort-with-detection 1−2⁻⁶⁴)
  and true 3-party topology (dual-channel runtime, echo-verified broadcast)
  shipped; both-party malicious (ZK / SMASH-style) remains research-grade
  **debt**. FSS malicious-detection ships as cut-and-choose
  (abort-with-probability ≥ 1−2⁻ᵏ).
- The current DCF Gen has a **known privacy limitation** (with public Δ a
  key holder can recover α layer-wise) — documented in `src/crypto/fss/dcf.h`;
  a rewrite attempt against the standard construction failed after three
  algebraic iterations and was rolled back green (see PROGRESS.md for the
  honest post-mortem); until rewritten, DCF is for functional verification
  only.
- **Numerics**: Softmax z0 is now n-parameterized (n=768 converges; was
  n=8-only); LayerNorm Goldschmidt precision band [0.02, 2.9] with
  **automatic pre-scaling** (bind-time `prescale_bits` from plaintext-weight
  magnitude) — real pretrained weights are now handled.
- MaxPool is not yet a first-class kernel (needs comparison-protocol
  composition — the pieces landed in M2); AvgPool is the interim.
- Silent-OT triples carry **joint entropy ≤ κ−1 = 127 bits** per share
  vector (LS-IKNP information-theoretic bound, documented in
  `triple_ot_silent.h`); per-element hiding is 64-bit; use
  `make_triple_pair_iknp` (full-entropy) when joint entropy matters.
- **GPU: not blocked, just not benchmarked here.** Nothing in the
  architecture assumes a CPU: AES backends are runtime-dispatched through
  a function-pointer seam (`select_block_backend()` — NEON CE on aarch64,
  AES-NI on x86, portable ref as fallback), and a GPU path (CUDA/OpenCL)
  is *another backend behind the same seam*, not a rewrite. The HE path
  wraps Microsoft SEAL, which supports GPU acceleration upstream. What we
  lack is only the hardware to run and publish GPU numbers — the dev
  environment (aarch64, no GPU) benchmark story is NEON + 160-core
  parallelism. Adding a GPU backend = implement the dispatch interface +
  register; library core stays untouched.
- BERT example is **BERT-mini with synthetic weights** (no HuggingFace on
  the dev environment) and no attention segment yet.

## Contributing

PRs are checked by CI scripts (`tools/check-*.sh`: dependency direction,
RNG sources, secret-stdout bans, CT-tag pairing) plus the full ctest suite.
See [docs/coding-standard.md](docs/coding-standard.md) §9 for the review
checklist (including the security self-audit).

## Citation

If you use libsharea in an academic project, cite this repository (a
technical report is planned with M5):

```
@software{libsharea,
  author = {Zhang, Tianshuo},
  title  = {libsharea: a kernel-level, protocol-pluggable secure inference library},
  url    = {https://github.com/tianshuozhang/libsharea},
  year   = {2026},
}
```

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE) (third-party
dependency list: SEAL MIT, OpenSSL Apache-2.0, zlib/zstd via SEAL, pybind11
BSD build-time).

## Python package & release

`pip` wheel (aarch64, C++20 core + pybind11 bindings) built via
`tools/build-wheel-ncs.sh` (see [tutorial](docs/tutorial.md) for the
researcher / contributor guides).

---

<div align="center">
<sub>libsharea · doc-driven development, CI-enforced · built on aarch64</sub>
</div>
