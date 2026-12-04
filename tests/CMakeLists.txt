# tests/ 构建（development-plan.md §5.4/§8、coding-standard.md §8）
#
# M1-6.1-1：最小闭环——仅 smoke test（简单 assert main，输出 PASS），
# GoogleTest 在 6.1-3 前不引入（避免第三方依赖阻塞最小闭环；分层后续接入：
# sim/ 协议仿真、ct/ ct-grind、pbt/ 属性测试、net/ 真实网络）。

add_executable(smoke_test smoke_test.cc)
target_link_libraries(smoke_test PRIVATE scl_utils)
target_compile_features(smoke_test PRIVATE cxx_std_20)

add_test(NAME smoke_test COMMAND smoke_test)

# registry：注册/查询/冲突/list_backends/MaterialTypeId/Shape/MaterialHandle
# move 零化语义/IMaterialSource 接口（M1-6.1-2）
add_executable(registry_test registry_test.cc)
target_link_libraries(registry_test PRIVATE scl_registry)
target_compile_features(registry_test PRIVATE cxx_std_20)

add_test(NAME registry_test COMMAND registry_test)

# prg：NIST KAT（FIPS-197 C.1 + SP 800-38A F.5.1）、重放/续流/异种子、
# derive_child 隔离、NEON vs ref 对拍（aarch64）、AES-NI vs ref 对拍
# （x86_64 -maes，债务批次 2）、SecureBuffer 擦除（M1-6.1-3）
# x86_64 AES-NI：与 src/CMakeLists.txt scl_prg 同探测（check_x86_feature 口径的
# CMake 内建 check_cxx_source_compiles；不支持 -maes 的工具链上 AVX2 段跳过，
# 与库侧回落 ref 一致）。
add_executable(prg_test prg_test.cc)
target_link_libraries(prg_test PRIVATE scl_prg)
target_compile_features(prg_test PRIVATE cxx_std_20)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_FLAGS "-maes")
  check_cxx_source_compiles("
    #include <wmmintrin.h>
    int main() { __m128i s = _mm_setzero_si128(); s = _mm_aesenc_si128(s, s); return 0; }
  " SCL_TEST_X86_HAVE_AESNI)
  unset(CMAKE_REQUIRED_FLAGS)
  if(SCL_TEST_X86_HAVE_AESNI)
    set_source_files_properties(prg_test.cc PROPERTIES COMPILE_OPTIONS "-maes")
  endif()
endif()

add_test(NAME prg_test COMMAND prg_test)

# runtime：SimChannel 双向收发+字节计数（PBT 属性）、MaterialPool put/acquire/
# 短缺/shape 匹配、LocalMaterialSource+generator 注册、线程池 par_for 并行
# 正确性+worker Prg 流不重叠、make_party 组装（M1-6.1-4）
add_executable(runtime_test runtime_test.cc)
target_link_libraries(runtime_test PRIVATE scl_runtime)
target_compile_features(runtime_test PRIVATE cxx_std_20)

add_test(NAME runtime_test COMMAND runtime_test)

# share：份额和重构 PBT（1000 次）、加/数乘对拍明文、截断双 Party 仿真
# （SimChannel，1000 随机值 vs 明文算术右移）、量化往返、截断链误差、
# AuthLevel/RingT 编译期 static_assert（M1-6.1-5）
add_executable(share_test share_test.cc)
target_link_libraries(share_test PRIVATE scl_share scl_prg)
target_compile_features(share_test PRIVATE cxx_std_20)

add_test(NAME share_test COMMAND share_test)

# ot：Base OT 双视角+联合、IKNP 1000 对批量、KOS 校验路径（篡改检出）、
# 两侧分离执行（M1-6.1-6）
add_executable(ot_test ot_test.cc)
target_link_libraries(ot_test PRIVATE scl_ot scl_prg)
target_compile_features(ot_test PRIVATE cxx_std_20)

add_test(NAME ot_test COMMAND ot_test)

# silent_ot：LS-IKNP Silent OT（离线 e_frame O(κ) 恒定 vs IKNP O(κ·m'/8)）——
# 双视角离线单测、chosen 1000 对批量、raw correlate 语义、KOS 篡改检出、
# 与 IKNP 功能一致性对拍（同 choice 向量 OT 语义双侧满足）、离线通信量
# 对比打印（M2-6.3-1；实验性状态见 silent_ot.h 头注"局限"声明）
add_executable(ot_silent_test ot_silent_test.cc)
target_link_libraries(ot_silent_test PRIVATE scl_ot scl_prg)
target_compile_features(ot_silent_test PRIVATE cxx_std_20)

add_test(NAME ot_silent_test COMMAND ot_silent_test)

# fss：DCF PBT 1000 随机、16-bit 全遍历 65536 点、边界 case、
# Gen/Eval 双视角独立单测（M1-6.1-6）
add_executable(fss_test fss_test.cc)
target_link_libraries(fss_test PRIVATE scl_fss scl_prg)
target_compile_features(fss_test PRIVATE cxx_std_20)

add_test(NAME fss_test COMMAND fss_test)

# he：SEAL BFV 封装层单测（M2-6.3-2）——单密文恒等往返、密文×明文小矩阵
# 对拍（exact-match 正/负混合）、参数选择器边界（K 联动/非 2 幂 ceil 修正/
# 上限拒绝——审计修复回归）、掩码份额双侧合成对拍、列分批多批场景。
# 仅 Linux（SEAL IMPORTED 目标仅 NCS 构建树存在——本地 Windows 无
# ~/seal-build-m1；同 net_test 平台门控）。ops_test 追加 he 组（链接锚 +
# LocalPlain W 形态适配在用例内）——ops_test 同批 -fexceptions
# （include he_bfv.h -> seal.h 的头文件链，见 src/CMakeLists.txt SEAL 例外注）。
if(UNIX AND NOT APPLE AND NOT WIN32)
  set_source_files_properties(ops_test.cc PROPERTIES COMPILE_OPTIONS "-fexceptions")
  set_source_files_properties(he_test.cc PROPERTIES COMPILE_OPTIONS "-fexceptions")

  add_executable(he_test he_test.cc)
  target_link_libraries(he_test PRIVATE scl_he scl_prg scl_utils)
  target_compile_features(he_test PRIVATE cxx_std_20)

  add_test(NAME he_test COMMAND he_test)
endif()

# ops：注册表集成（list/meta/SecurityLevel）、matmul 明文对拍（W 份额/明文
# 两形态）、relu 对拍（负/零/正/边界 + PBT 100）、mini 网络层链
# （matmul→trunc→relu 对拍）、物料不足错误路径、定点 headroom（M1-6.1-7；
# 验证三层门第一/二层：明文对拍 + sim 协议仿真）
add_executable(ops_test ops_test.cc)
target_link_libraries(ops_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(ops_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(ops_test PRIVATE cxx_std_20)

add_test(NAME ops_test COMMAND ops_test)

# sim：dealer trunc 物料契约（受限域 ρ）+ fc 链端到端（LeNet fc 子链结构同型
# 缩小版：matmul→trunc→bias→relu ×3 层，两方 SimPair 仿真 vs 明文 oracle
# exact-match）（M1-6.1-8；examples/mnist_lenet 的核心逻辑测试化副本）
add_executable(sim_test sim_test.cc)
target_link_libraries(sim_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(sim_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(sim_test PRIVATE cxx_std_20)

add_test(NAME sim_test COMMAND sim_test)

# net：真实网络层（dev-plan §4.4 第三层、§10.7-1 M1 里程碑批量补齐）——
# TcpChannel loopback 跨进程收发/字节计数（协议本体正确性由 sim 层覆盖，
# 本层验证线上成帧/字节序/计数的真实正确性）。仅 Linux（TcpChannel 平台门控）。
if(UNIX AND NOT APPLE AND NOT WIN32)
  add_executable(net_test net/net_test.cc)
  target_link_libraries(net_test PRIVATE scl_runtime)
  target_compile_features(net_test PRIVATE cxx_std_20)
  add_test(NAME net_test COMMAND net_test)
endif()

# conv/pool：M2-6.3-4 im2col 卷积 + AvgPool（development-plan.md §6.3-4）——
# im2col 重排 PBT（100 随机张量明文 vs share 域 reveal 对拍）、SecureConv
# 端到端对拍（随机输入+权重，pad=0/pad=2+stride=1/pad=1+stride=2 配置，
# exact-match）、bias 并入、AvgPool 2 幂（trunc log2(k) 零误差路径）与非
# 2 幂（inv_k+trunc 语义对拍 exact-match + 真实均值偏差上界断言）两路径、
# LeNet conv 前缀链对拍（conv(1→6,5x5,p2)→pool2x2→conv(6→16,5x5,p0)→
# pool2x2→展平 400，对拍明文链——M1 fc 链欠的 conv 前缀补全）。
add_executable(ops_conv_test ops_conv_test.cc)
target_link_libraries(ops_conv_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(ops_conv_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(ops_conv_test PRIVATE cxx_std_20)

add_test(NAME ops_conv_test COMMAND ops_conv_test)

# garble：半门 GC 基本门（AND/XOR）真值表对拍 + d-bit 比较电路对拍明文
# （d=8/16/64，100 随机对）+ Millionaires' 边界 case（M2-6.3-5）。
add_executable(garble_test garble_test.cc)
target_link_libraries(garble_test PRIVATE scl_garble scl_prg)
target_compile_features(garble_test PRIVATE cxx_std_20)

add_test(NAME garble_test COMMAND garble_test)

# convert：edBits A↔B 转换（A2B/B2A 往返 PBT 100）+ 确定性截断（对拍明文算术
# 右移含负数定点域，PBT 100）+ 两截断路线交叉对拍（概率 vs 确定性 headroom 域
# 一致，50 轮）+ 微基准通信量对比数字输出（M2-6.3-6）。
add_executable(convert_test convert_test.cc)
target_link_libraries(convert_test PRIVATE scl_share scl_prg)
target_compile_features(convert_test PRIVATE cxx_std_20)

add_test(NAME convert_test COMMAND convert_test)

# cifar_resnet：M2-6.3-7 CIFAR ResNet-18 简化版 sim 链对拍测试
# （development-plan.md §6.3-7——conv→relu→avgpool→fc 全链两方仿真 vs 明文
# oracle exact-match；缩小网络形态 3x32x32 -> conv4 -> pool2x2 -> fc 10）。
# 简化声明同 examples/cifar_resnet（AvgPool 替代 MaxPool、无 BN、合成权重）。
add_executable(cifar_resnet_test cifar_resnet_test.cc)
target_link_libraries(cifar_resnet_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(cifar_resnet_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(cifar_resnet_test PRIVATE cxx_std_20)

add_test(NAME cifar_resnet_test COMMAND cifar_resnet_test)

# poly：M3-6.4-2 乘法三元组链后端测试（development-plan.md §6.4-2、§2.2
# 非线性层 poly 路线——SecFormer 乘法三元组链）——注册表元数据
# （("mul2","poly") SemiHonest/kPlain）、明文对拍（30-bit 幅值 PBT 100 轮，
# 积 90-bit < headroom 2^62 域内 mod 2^64 严格）、朴素两轮 matmul-ot 链
# 对拍（两路线 reveal 一致）、物料短缺（kMaterialShortage）、输入形态拒绝
# （外壳校验路径）。
add_executable(poly_test poly_test.cc)
target_link_libraries(poly_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(poly_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(poly_test PRIVATE cxx_std_20)

add_test(NAME poly_test COMMAND poly_test)

# transformer：M3-6.4-1 Transformer 算子 kernel 测试（development-plan.md §6.4-1、
# §2.2 Transformer 算子）——GELU/Softmax ot 后端（Beaver 多项式求值/exp 幂级数 +
# Newton 除法）：注册表元数据（("gelu","ot")/("softmax","ot") SemiHonest/kPlain）、
# 明文对拍（GELU |x|<6 域含段边界 ±2 邻域 case + PBT 100；Softmax 受限域
# (−1,0.8) n=8（后端头注声明的 Newton 收敛域）角落 case + PBT 100；预算 2^-6）、
# 物料短缺（kMaterialShortage）。纯模拟无 SEAL 依赖（Linux he 门控外——全平台）。
# M3-6.4-3 追加：LayerNorm 受限域明文对拍（var 落 Goldschmidt 精度带 + PBT 100）、
# Embedding token id 明文对拍（reveal 表行 exact-match + PBT 100）、
# matmul→LN 融合组（("lnfused","ot") vs 分步链 reveal 对拍一致 + PBT 100）。
add_executable(transformer_test transformer_test.cc)
target_link_libraries(transformer_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(transformer_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(transformer_test PRIVATE cxx_std_20)

add_test(NAME transformer_test COMMAND transformer_test)

# mac：M4-6.5-1 SPDZ MAC 认证层测试（development-plan.md §7.2/§7.4）——
# bootstrap α 份额和、split_secret_mac 份额/MAC 关系（PBT 100）、check_mac
# 诚实通过（100 轮随机挑战）、恶意注入（数据/MAC 份额篡改均检出
# kVerificationFailed——abort-with-detection 语义）、线性代数关系保持。
add_executable(mac_test mac_test.cc)
target_link_libraries(mac_test PRIVATE scl_share scl_prg)
target_compile_features(mac_test PRIVATE cxx_std_20)

add_test(NAME mac_test COMMAND mac_test)

# pybind：M3-6.4-4 Python 绑定单测（development-plan.md §6.4-4）——
# SCL_BUILD_PYBIND 且 pybind11 CONFIG 找到时（sharea 模块存在于 build 目录）
# 注册 ctest；解释器经缓存变量 SCL_PYTHON 可覆盖（默认 NCS venv
# ~/envs/ppml/bin/python3——find_program 在无外网 NCS 上对本机 venv 不可靠，
# 硬编码可覆盖缓存变量最稳）。PYTHONPATH 指向 build 目录（模块输出处）。
# 手动跑法（文档化）：PYTHONPATH=<build_dir> <python> tests/py/pybind_test.py。
if(SCL_BUILD_PYBIND AND TARGET sharea)
  set(SCL_PYTHON "$ENV{HOME}/envs/ppml/bin/python3" CACHE STRING
      "Python interpreter for pybind tests")
  if(EXISTS "${SCL_PYTHON}")
    add_test(
      NAME pybind_test
      COMMAND "${SCL_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/py/pybind_test.py")
    set_tests_properties(pybind_test PROPERTIES
      ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}")
  else()
    message(STATUS "tests/py: SCL_PYBIN ${SCL_PYTHON} not found -- "
                   "run pybind_test.py manually with PYTHONPATH=<build_dir>")
  endif()
endif()

# rss：M4-6.5-2 3PC RSS 层测试——triple 拆分三方和、Beaver 代数回归 +
# 真三方拓扑（债务 B 任务 1：三线程 + 三对 SimChannel 成环 + PartyCtx
# 双通道，rss_beaver_mul 端到端对拍明文）+ 拓扑 PBT 30 轮。
add_executable(rss_test rss_test.cc)
target_link_libraries(rss_test PRIVATE scl_share scl_prg)
target_compile_features(rss_test PRIVATE cxx_std_20)

add_test(NAME rss_test COMMAND rss_test)

# fusion：M4-6.5-3 档一指定方恶意 matmul 后端测试——注册元数据
# （kMaliciousAbort/kMac）、诚实路径（y=xw + MAC 传递 + check_mac）、
# 恶意注入代数分析（单 kernel 检出依赖输入侧 MAC+全局一致性 6.5-7——
# 头注如实声明口径）。
add_executable(fusion_test fusion_test.cc)
target_link_libraries(fusion_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(fusion_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(fusion_test PRIVATE cxx_std_20)

add_test(NAME fusion_test COMMAND fusion_test)

# fss_verify：M4-6.5-5 DCF cut-and-choose 验证测试——诚实 key 对通过、
# 恶意篡改 key 检出（abort-with-prob≥1−2^-k 语义实测）、k 边界拒绝。
add_executable(fss_verify_test fss_verify_test.cc)
target_link_libraries(fss_verify_test PRIVATE scl_fss scl_prg)
target_compile_features(fss_verify_test PRIVATE cxx_std_20)

add_test(NAME fss_verify_test COMMAND fss_verify_test)

# m4：M4-6.5-6/7 TEE 物料源（签名校验/篡改检出）+ SecurityLevel 过滤
# （semi-honest 混入恶意管线拒）+ 链尾全局一致性（fusion 输出 check_mac）。
add_executable(m4_test m4_test.cc)
target_link_libraries(m4_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(m4_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(m4_test PRIVATE cxx_std_20)

add_test(NAME m4_test COMMAND m4_test)

# adversary：M4-6.5-8 恶意行为注入测试集——在线协议级 deviate（伪造 e'）
# 数值效果（y' 偏离 + 输入侧 MAC 自洽）+ 在线通道级注入（债务 B 任务 2：
# TamperChannel 装饰器包 P0 通道——fusion matmul 真实在线跑 y' 偏离 +
# RSS 真三方拓扑回发校验轮 kVerificationFailed 检出）；MAC/FSS/TEE/物料
# 四层注入检出已由 mac_test/fss_verify_test/m4_test 实证（§7.4 安全自检）。
add_executable(adversary_test adversary/adversary_test.cc)
target_link_libraries(adversary_test PRIVATE scl_ops scl_share scl_prg)
target_include_directories(adversary_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(adversary_test PRIVATE cxx_std_20)

add_test(NAME adversary_test COMMAND adversary_test)

# triple_ot：IKNP 交互式 Beaver triple 生成测试（债务接线）——份额
# 关系 PBT 50（c0+c1≡ab）+ 池化键兼容（type/shape 与 dealer 版同构）。
add_executable(triple_ot_test triple_ot_test.cc)
target_link_libraries(triple_ot_test PRIVATE scl_ops scl_ot scl_share scl_prg)
target_include_directories(triple_ot_test PRIVATE ${CMAKE_SOURCE_DIR}/tests)
target_compile_features(triple_ot_test PRIVATE cxx_std_20)

add_test(NAME triple_ot_test COMMAND triple_ot_test)

# ct/dudect：A 档批 1 任务 1 —— dudect 简化版时延抽样 CT 实测
# （docs/ct-inventory.md 的"ct-grind 用例"栏落地：CT 声明从"标注+审查"
# 升级为"工具实证"；NCS valgrind 3.16 无 ctgrind 插件——降级路线见
# tests/ct/dudect_test.cc 头注）。覆盖：dcf_eval/dcf_eval_words/dcf16_eval/
# Prg::fill/IKNP 掩码路径（经公共入口全链）——两输入类同轮交错采集 +
# Welch t（阈值 |t|<4.5）。SUSPECT（非 PASS）退出码 1：失败语义是真发现
# 报告（不许改弱来"通过"——重跑区分确定性违规与瞬态噪声）。
# 样本数编译期可调（CI 快速档：-DSCL_DUDECT_SAMPLES=300 量级权衡后定）。
# 运行时长参考（NCS，1500 样本/类）：约 10 分钟（IKNP 全链占大头）。
add_executable(dudect_test ct/dudect_test.cc)
target_link_libraries(dudect_test PRIVATE scl_fss scl_ot scl_prg)
target_compile_features(dudect_test PRIVATE cxx_std_20)

add_test(NAME dudect_test COMMAND dudect_test)
