<div align="center">

# 🔒 libsharea

**A kernel-level, protocol-pluggable secure inference library**
**kernel 级、协议后端可插拔的安全推理基础运算库**

*libsharea = lib + share(a) — a library where secrets are shared, safely.*

![C++20](https://img.shields.io/badge/C++-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-%E2%89%A53.16-064F8C?style=flat-square&logo=cmake&logoColor=white)
![MPC](https://img.shields.io/badge/security-semi--honest%20%7C%20malicious%20M4-green?style=flat-square)
![Tests](https://img.shields.io/badge/ctest-21%2F21-brightgreen?style=flat-square)
![Platforms](https://img.shields.io/badge/platform-aarch64%20NEON%20%7C%20x86-blueviolet?style=flat-square)

</div>

---

**libsharea** is a secure-inference **base-computation library** for security
researchers. It currently implements the 2-party client–server setting
(semi-honest) with three core properties:

1. **Kernel-level.** Every neural-network operator — MatMul, Conv, ReLU,
   Transformer ops (M3) — is exposed as a composable kernel
   (`SecureMatMul(shape, "ot")`), not a compiled black box. You can read,
   replace, and benchmark every protocol layer.
2. **Protocol-pluggable.** The same operator ships with swappable
   cryptographic backends — `ot`, `he` (SEAL/BFV), `fss` (DCF), `gc` —
   selected by one string. Registering your own protocol backend requires
   implementing one interface and one macro; library core stays untouched.
3. **Offline/online as a first-class citizen.** Preprocessing material
   (OT correlations, FSS keys, Beaver triples) has an explicit pool/scheduler
   abstraction, so the offline phase can be studied, replaced
   (TEE-preprocess lands in M4), or benchmarked separately.

It is **research-grade, not production-ready** — semi-honest only until M4,
and constant-time guarantees are still being hardened
(see [docs/ct-inventory.md](docs/ct-inventory.md)).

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

Silent OT offline cost is **O(κ)=4 KB flat** (vs IKNP's linear growth —
79.6× less at m=10⁴). Full data: [`benchmarks/results/`](benchmarks/results/).
Reference points from the literature (Pika USENIX'23 LAN numbers) are
embedded in `benchmarks/bench_pika_comparison` for apples-to-apples framing;
gap analysis is tracked honestly in [PROGRESS.md](PROGRESS.md).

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
- [benchmarks/SCHEMA.md](benchmarks/SCHEMA.md) — frozen micro-bench schema
- [PROGRESS.md](PROGRESS.md) — live progress + honest debt ledger

## Known limitations (honesty section)

- **Security**: semi-honest is the default; M4's designated-party malicious
  (Fusion backend, MAC-verified) shipped, but both-party malicious (ZK /
  SMASH-style) is research-grade **debt**; the 3PC RSS layer ships algebra +
  materials, full 3-party topology needs a runtime dual-channel extension.
- The current DCF Gen has a **known privacy limitation** (with public Δ a
  key holder can recover α layer-wise) — documented in `src/crypto/fss/dcf.h`,
  rewrite against the standard construction scheduled; until then DCF is
  for functional verification only. FSS malicious-detection ships as
  cut-and-choose (abort-with-probability ≥ 1−2^-k).
- **Numerics**: Softmax Newton z0 is calibrated for n=8 (large-n needs
  re-calibration — see `bench_transformer` for the honest out-of-domain
  record); LayerNorm Goldschmidt precision band [0.02, 2.9] with public
  pre-scaling for wider var — real pretrained weights need re-scaling.
- MaxPool is not yet a first-class kernel (needs comparison-protocol
  composition — the pieces landed in M2); AvgPool is the interim.
- GPU acceleration is out of scope on the current hardware; the compute
  story is aarch64 NEON + 160-core parallelism.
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
