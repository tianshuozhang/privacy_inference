# SEAL aarch64 试编译结论（M1-6.1-9）

**日期**：2026-12-01
**任务**：development-plan.md §6.1-9 —— 在 NCS（aarch64）上验证 Microsoft SEAL 可编译性，为 M2 的 HE(BFV) MatMul 后端铺路。
**结论**：✅ **通过** —— SEAL v4.7.3 在 NCS aarch64（gcc 10.3.1）编译成功，BFV 链接冒烟通过。

## 实际编译记录

- **SEAL 版本**：v4.7.3（github 最新 tag，本地 `git clone --depth 1 --branch v4.7.3`）
- **配置**：`Release / SEAL_BUILD_DEPS=ON / SEAL_USE_MSGSL=OFF`（BENCH/TESTS/EXAMPLES OFF）
- **依赖**：zlib 1.3.2、zstd（均本地中转，见下）；编译产物 `libseal.a + libz.a + libzstd.a`
- **编译**：`cmake --build -j160` 全绿
- **冒烟**：BFV `poly=4096 / plain_modulus=40961 / tc128` 上下文构建 `parameters_set()=1`，链接需 `-lseal -lzstd -lz -pthread`，include 需 `-I seal-src/native/src -I seal-build-m1/native/src`（生成的 `config.h` 在构建树）

## 网络封锁与中转流程（M2 复用）

NCS 直连 github 全部超时；**本地 Windows 的 git 协议可走 ssh.github.com:443 代理**（~/.ssh/config 已配）。已验证的中转流程：

```
本地: git clone --depth 1 --branch v4.7.3 https://github.com/microsoft/SEAL.git
本地: tar czf seal.tar.gz SEAL && scp NCS:~/
NCS:  tar xzf + cmake 配置（依赖同样中转：zlib/zstd）
```

- FetchContent 依赖必须用 `-DFETCHCONTENT_SOURCE_DIR_ZLIB=~/zlib-dl -DFETCHCONTENT_SOURCE_DIR_ZSTD=~/zstd-dl` 指向中转源码（ExternalZLIB/ExternalZSTD 会硬编码 github URL，直接配置必然失败）；
- zlib/zstd 已中转至 NCS `~/zlib-dl`、`~/zstd-dl`；SEAL 源码在 `~/seal-src`，构建树 `~/seal-build-m1`；
- **PyPI 镜像上的 `seal`/`seal-devel` 包是同名无关项目**（crs4 demux Java），不要用。

## 对 M2 的影响

- §6.3-2（SEAL 封装层）可直接开工：源码、构建树、依赖、链接参数（`-lseal -lzstd -lz -pthread` + 双 include 路径）均已就绪并记录；
- CMake 接入方式（M2-2 任务内实现）：`add_subdirectory(seal-src)` 或 `IMPORTED` 目标指向 `~/seal-build-m1`；源码位置经 CMake 变量（如 `SCL_SEAL_SRC`）配置，不硬编码家目录；
- 冒烟参数（4096/40961/tc128）可作为 M2 HE 单测的初始参数基线。

## 附：NCS 网络事实（实证汇总）

- `mirrors.tools.huawei.com` PyPI 镜像：**仅 HTTP 可用**（HTTPS 证书错误）；全索引页 429 限流；
- github/gitee/codeload：NCS 直连全部超时；**本地 git 协议可走 ssh.github.com:443** —— 任何 GitHub 依赖（SEAL/zlib/zstd/未来 GoogleTest 等）都走"本地 clone → tar → scp"中转；
- dnf 源（HCE 2.0）可用但无 SEAL。
