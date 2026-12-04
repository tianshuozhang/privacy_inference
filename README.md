<div align="center">

# 🔒 libsharea

**A kernel-level, protocol-pluggable secure inference library**
**kernel 级、协议后端可插拔的安全推理基础运算库**

*libsharea = lib + share(a) — a library where secrets are shared, safely.*

![C++20](https://img.shields.io/badge/C++-20-00599C?style=flat-square&logo=cplusplus&logoColor=white)
![CMake](https://img.shields.io/badge/CMake-%E2%89%A53.16-064F8C?style=flat-square&logo=cmake&logoColor=white)
![Security](https://img.shields.io/badge/security-semi--honest%20%2B%20malicious--abort-green?style=flat-square)
![Tests](https://img.shields.io/badge/ctest-33%2F33-brightgreen?style=flat-square)
![Platforms](https://img.shields.io/badge/platform-aarch64%20NEON%20%7C%20x86%20AES--NI-blueviolet?style=flat-square)

</div>

---

**libsharea** is a secure-inference base-computation library for security
researchers. It implements the 2-party client–server setting (semi-honest
by default, designated-party malicious via MAC-verified Beaver) plus a
3-party RSS layer, with three core properties:

1. **Kernel-level.** Every neural-network operator — MatMul, Conv, ReLU,
   MaxPool, GELU, Softmax, LayerNorm, Embedding, Attention — is a composable
   kernel (`SecureMatMul(shape, "ot")`), not a compiled black box.
2. **Protocol-pluggable.** The same operator runs on swappable cryptographic
   backends — `ot`, `he` (SEAL/BFV), `fss` (DCF), `gc`, `poly`, `fusion`
   (malicious-abort) — selected by one string. Registering your own backend
   is one interface + one macro; library core stays untouched.
3. **Offline/online as a first-class citizen.** Beaver triples come from
   three interchangeable sources (dealer, IKNP-interactive, Silent-OT
   interactive); the material pool, per-phase timing, and a simulated-TEE
   source make the offline phase independently studyable. A security-level
   filter rejects backends below the pipeline's declared threat model.

## Who is this for

| If you are… | Use libsharea to… | Alternatives and why they don't fit |
| --- | --- | --- |
| a **protocol researcher** | prototype a new backend for MatMul/Conv/Transformer ops and benchmark it against ot/he/fss/gc under one frozen schema, without touching library core | SecretFlow-SPU: the protocol VM is a compiled black box; MP-SPDZ: no ML-operator kernels or ML benchmarks |
| a **PPML engineer** | embed secure MatMul/ReLU/attention into your own service via C++/Python APIs, with explicit offline/online separation for pipelining | CrypTen: 3PC-RSS only, one protocol, no pluggable backends |
| a **paper author** | reproduce per-operator micro-benchmarks apples-to-apples (bytes from `IChannel` counters, latency split offline/online, security level per backend) | paper artifacts: single-protocol prototypes, rarely reusable as a library |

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
SCL_REGISTER_BACKEND("matmul", "mymul", MyMatMul);
```

## Quick start

Linux / aarch64 (gcc ≥ 10, cmake ≥ 3.16):

```bash
git clone https://github.com/tianshuozhang/libsharea.git
cd libsharea
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure          # 33/33

# MNIST LeNet two-party simulation vs plaintext oracle
python3 examples/mnist_lenet/gen_data.py
./build/examples/mnist_lenet examples/mnist_lenet/lennet_fc_data.bin

# BERT-mini (embedding → attention → GELU chain) vs plaintext oracle
python3 examples/bert_base/gen_data.py && \
  ./build/examples/bert_base examples/bert_base/data

# kernel-level micro-benchmarks (schema scl-bench/1.1)
./build/benchmarks/bench_matmul && ./build/benchmarks/bench_relu
```

The HE backend needs [Microsoft SEAL](https://github.com/microsoft/SEAL)
v4.7.3 — build steps in [docs/seal-trybuild-m1.md](docs/seal-trybuild-m1.md).
Python bindings build via pybind11 (`tools/build-wheel-ncs.sh`).

## What's in the box

**Operators** (all plaintext-oracle cross-checked): MatMul, Conv (im2col),
ReLU, MaxPool, AvgPool, GELU, Softmax, LayerNorm, Embedding, Attention,
LayerNorm-fused MatMul.

**Protocol backends**: `ot` (Beaver via IKNP/Silent-OT interactive triples
or dealer), `he` (SEAL BFV ciphertext-plaintext MatMul), `fss` (DCF
comparisons — ReLU/MaxPool), `gc` (half-gate garbled comparisons), `poly`
(triple-chain multiplication), `fusion` (MAC-verified Beaver, malicious
abort 1−2⁻⁶⁴), `ss3pc` (3-party RSS algebra with echo-verified broadcast).

**Cryptographic primitives**: AES-128 PRG (NEON CE / x86 AES-NI / portable
ref, runtime-dispatched), NP Base OT (2048-bit DH), IKNP extension + KOS
check, Silent OT (LS-IKNP, offline e-frame O(κ)=4 KB flat), 64-bit DCF
(+16-bit full-domain variant, 65,536-point swept), SPDZ MAC layer
(tamper detection measured), FSS cut-and-choose (abort ≥ 1−2⁻ᵏ).

**Security engineering**: security-level filter (no silent downgrade),
adversary injection suite (`TamperChannel`: bit-flip / drop-frame / byte-at,
all detected at their designated anchors), dudect-style constant-time
measurement (5 objects, all PASS), simulated-TEE material source, 160-core
thread pool, self-containment CI over every public header.

**End-to-end demos**: MNIST LeNet (10/10 match), CIFAR ResNet-18, BERT-mini
with attention (2 layers, H=768, vocab 1000, synthetic weights — max err
0.177 vs plaintext oracle).

## Benchmarks (aarch64, gcc 10.3, Release, loopback LAN)

| op | backend | shape | latency | online comm | accuracy |
| --- | --- | --- | --- | --- | --- |
| matmul | ot | 64×64×64 | 0.35 ms | 128 KB | exact |
| matmul | ot | 128×128×128 | 3.7 ms | 512 KB | exact |
| matmul | ot | 512×1024×512 | 2.63 s | 16 MB | exact |
| relu | fss | n=10³ | 0.7 ms | 48 KB | exact |
| relu | fss | n=10⁶ | 1.30 s | 48 MB | exact |
| gelu | ot | n=768 | 0.45 ms | 0.54 MB | 134 ULP@2²⁰ |
| layernorm | ot | n=768 | 0.43 ms | 100 KB | 257 ULP@2¹⁴ |
| embedding | ot | 1000×768 | 22 ms | 24.6 MB | exact |
| ln_fused | ot | 8×768×768 | 31 ms | 10.4 MB | 550 ULP@2¹⁴ |
| attention | ot | M=8·D=768 | 116 ms | 29.3 MB | 6 ULP@2¹⁴ |
| BERT-mini e2e | ot | 2L·H768·V1000 | 522 ms | 319 MB | 0.177 abs |
| triple gen (Silent vs IKNP) | — | n=4 core frames | 12.3 vs 45.1 KB | — | exact |

Full data in [`benchmarks/results/`](benchmarks/results/); per-backend
cost coefficients (comm/latency, benchmark-calibrated) in each backend's
`meta()`. Literature reference points (Pika USENIX'23 LAN) are embedded in
`benchmarks/bench_pika_comparison`.

## Architecture

```
┌───────────────────────────────────────────────────┐
│  api/        C++ API · pybind11                   │
├───────────────────────────────────────────────────┤
│  ops/        kernels: MatMul · Conv · ReLU ·      │
│              MaxPool · Transformer ops            │
│   /backends/ ot · he · fss · gc · poly · fusion   │
├───────────────────────────────────────────────────┤
│  share/      AdditiveShare · Boolean · A↔B ·      │
│              truncation · SPDZ MAC                │
│  runtime/    Party · IChannel (Sim/TCP) ·        │
│              MaterialPool · thread pool · filter  │
├───────────────────────────────────────────────────┤
│  crypto/     prg · ot (NP/IKNP/KOS/Silent) ·     │
│              fss (DCF) · he (SEAL) · garble      │
├───────────────────────────────────────────────────┤
│  registry/   backend registry + SecurityLevel      │
│  utils/      Result<T> · SecureBuffer · wipe      │
└───────────────────────────────────────────────────┘
```

Dependencies flow strictly downward, enforced by CI
(`tools/check-deps.sh` and friends). Protocol implementers touch only
`crypto/` + `registry/`.

## Correctness methodology

Every kernel passes three layers: plaintext cross-check (exact-match or
ULP-budgeted), two-party simulation over `SimChannel`, and cross-process
TCP (`tests/net`). Crypto primitives carry NIST KATs (FIPS-197 / SP
800-38A), a 16-bit DCF full-domain sweep (65,536 points × 7 α × 3 Δ), KOS
tamper detection, and constant-time evidence (mask-arithmetic review + CI
tag checks + [dudect-style timing measurement](tests/ct/dudect_test.cc)).

## Documentation

- [docs/tutorial.md](docs/tutorial.md) — quickstart, custom backends,
  three-layer verification how-to
- [docs/development-plan.md](docs/development-plan.md) — architecture,
  coupling rules, milestone breakdown
- [docs/coding-standard.md](docs/coding-standard.md) — C++ rules:
  constant-time annotation, secure erasure, RNG discipline, secret-log bans
- [docs/survey-2026-11.md](docs/survey-2026-11.md) — literature survey
  (CrypTFlow2 / Pika / Grotto / BumbleBee / BLB / SMASH routes)
- [docs/truncation-comparison.md](docs/truncation-comparison.md) —
  probabilistic vs deterministic truncation: four-dimension comparison and
  selection guide
- [benchmarks/SCHEMA.md](benchmarks/SCHEMA.md) — benchmark output schema

## Open issues

- **DCF Gen privacy limitation**: with a public Δ, a key holder can recover
  α layer-wise (construction documented in `src/crypto/fss/dcf.h`; rewrite
  against the standard construction requires eprint 2018/707, unavailable
  behind the network blockade — a fix was attempted, iterated three times,
  and rolled back). DCF is currently for functional verification only.
- **Both-party malicious security** (ZK/SMASH-style) is not implemented;
  designated-party malicious ships via MAC-verified Beaver (measured
  detection 1−2⁻⁶⁴) and FSS cut-and-choose (abort ≥ 1−2⁻ᵏ).
- **Softmax temperature flattening**: real-weight QK/√d exceeds the Newton
  convergence domain, so Attention pre-scales by 2^p (temperature
  semantics — distribution flattens toward uniform; derivation in
  `attention.h`). Widening the Newton domain is the planned fix.
- **Real pretrained weights**: demos use synthetic weights (no HuggingFace
  access in the dev environment).
- **Silent-OT triples**: joint entropy of a share vector is bounded by
  κ−1 = 127 bits (LS-IKNP bound, in `triple_ot_silent.h`); per-element
  hiding is 64-bit. Use `make_triple_pair_iknp` (full-entropy) when joint
  entropy matters.
- **GPU**: the AES dispatch seam (`select_block_backend()`) makes a
  CUDA/OpenCL backend another registrable backend rather than a rewrite;
  no GPU hardware exists in the dev environment, so no GPU numbers are
  published.
- Smaller items tracked in [PROGRESS.md](PROGRESS.md): NP hash uses
  AES-PRF rather than SHA-256, Z32 ring packing, DCF SIMD batching,
  auditwheel manylinux compliance.

## Contributing

PRs must pass the CI scripts (`tools/check-*.sh`: dependency direction,
RNG sources, secret-stdout bans, CT-tag pairing, self-containment) plus
the full ctest suite. Review checklist in
[docs/coding-standard.md](docs/coding-standard.md) §9.

## Citation

```bibtex
@software{libsharea,
  author = {Zhang, Tianshuo},
  title  = {libsharea: a kernel-level, protocol-pluggable secure inference library},
  url    = {https://github.com/tianshuozhang/libsharea},
  year   = {2026},
}
```

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party
dependencies: Microsoft SEAL (MIT), OpenSSL (Apache-2.0), zlib/zstd (via
SEAL), pybind11 (BSD, build-time only).
