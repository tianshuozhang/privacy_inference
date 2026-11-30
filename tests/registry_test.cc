// tests/registry_test.cc —— M1-6.1-2 registry 模块测试
//
// 覆盖（任务验收标准）：
// 1. 后端注册/查询：register_backend_checked ok 路径、lookup 命中/未命中、
//    make_kernel 工厂构造（含 factory 为空、未注册的错误路径）；
// 2. 名字冲突：register_backend_checked 重复 id 返回错误（abort 版本
//    register_backend 不直接测——fork 子进程不可移植；其失败路径与 checked
//    版本共享实现，checked 版本覆盖可测面）；
// 3. list_backends 过滤（按算子名；空 op_name = 全部）；
// 4. MaterialTypeId 唯一性：不同名字不同 id、同名幂等重注册同 id、
//    空名字报错；
// 5. Shape：num_elements（标量/一维/多维）、operator==；
// 6. MaterialHandle：SecretVec move 后源缓冲清空语义（data.data() 悬垂前
//    检查源句柄空、目的句柄数据完整）——SecreVec move 后源不可观测残留，
//    可测面 = 源 size 为 0 + 目的数据保持；
// 7. IMaterialSource 接口烟测（LocalMaterialSource 最小实现走 acquire 协议）。
//
// 形式：独立 assert main（6.1-1 smoke_test 风格；GoogleTest 6.1-3 前不引）。
// 断言用 SCL_TEST_CHECK（任何构建类型生效，coding-standard §5.1）。
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "registry/backend.h"
#include "registry/material.h"
#include "utils/result.h"
#include "utils/secure_wipe.h"

namespace {

#define SCL_TEST_CHECK(cond)                                             \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "REGISTRY FAIL: %s (%s:%d)\n", #cond, __FILE__, \
                   __LINE__);                                             \
      std::exit(1);                                                      \
    }                                                                     \
  } while (0)

}  // namespace

// Share 的最小完整定义（仅本测试 TU）：registry/backend.h 内 Share 为前置声明
// （接口边界类型，M1-6.1-4 由 runtime/share 层提供正式 type-erased 定义）。
// 本测试 kernel 需要构造/析构 std::vector<Share> 返回值，前置声明类型不够——
// 在本 TU 补全最小占位定义（合法：完成一个已前置声明的类型）。
// M1-6.1-4 移除：届时 include 正式 Share 头。
namespace scl {
struct Share {};
}  // namespace scl

namespace {

// ---- 测试用 kernel 实现（仅验证注册表机制，协议语义无关）----
// meta() 返回构造时给定的 meta（真实 kernel 的 meta 即注册的自描述）。
// online 签名随 M1-6.1-7 的接口修订：Result<std::vector<Share>>（§5.5 错误
// 处理；registry/backend.h 头注"M1-6.1-7 落地修订"）。
class DummyKernel final : public scl::IBackendKernel {
 public:
  explicit DummyKernel(scl::BackendMeta m) : m_meta(std::move(m)) {}

  scl::Status offline(scl::PartyCtx&, scl::MaterialPool&) override {
    return scl::Status::ok();
  }

  scl::Result<std::vector<scl::Share>> online(scl::PartyCtx&, const scl::InputArg*,
                                               std::size_t) override {
    return scl::Result<std::vector<scl::Share>>::ok({});
  }

  scl::BackendMeta meta() const override { return m_meta; }

 private:
  scl::BackendMeta m_meta;
};

scl::BackendMeta make_meta(const char* op, const char* proto,
                            scl::SecurityLevel sec = scl::SecurityLevel::kSemiHonest) {
  scl::BackendMeta m;
  m.id = scl::BackendId{op, proto};
  m.security = sec;
  m.auth_compat = scl::AuthId::kPlain;
  m.cost.comm_online = 1.5;
  return m;
}

int test_register_and_lookup() {
  scl::reset_registry_for_test();

  // 注册 ok 路径（带工厂；kernel meta() 自描述回读一致）
  const scl::BackendMeta mm_ot = make_meta("matmul", "ot");
  scl::Status s = scl::register_backend_checked(
      mm_ot, [&mm_ot]() -> scl::IBackendKernel* { return new DummyKernel(mm_ot); });
  SCL_TEST_CHECK(s.is_ok());

  // 注册 ok 路径（空工厂——仅登记元数据，benchmark 枚举场景）
  s = scl::register_backend_checked(make_meta("matmul", "he", scl::SecurityLevel::kCovert),
                                     nullptr);
  SCL_TEST_CHECK(s.is_ok());

  // 空 id 报错
  s = scl::register_backend_checked(make_meta("", "x"), nullptr);
  SCL_TEST_CHECK(s.is_err());
  SCL_TEST_CHECK(s.error().code == scl::SclErrorCode::kInvalidArgument);

  // 名字冲突：重复 id 返回错误（abort 版共享该失败路径实现）
  s = scl::register_backend_checked(make_meta("matmul", "ot"),
                                     []() -> scl::IBackendKernel* { return nullptr; });
  SCL_TEST_CHECK(s.is_err());
  SCL_TEST_CHECK(s.error().code == scl::SclErrorCode::kUnsupported);

  // lookup 命中：meta 字段完整回读
  const scl::BackendMeta* found = scl::lookup("matmul", "ot");
  SCL_TEST_CHECK(found != nullptr);
  SCL_TEST_CHECK(found->id.op_name == "matmul");
  SCL_TEST_CHECK(found->id.backend_name == "ot");
  SCL_TEST_CHECK(found->security == scl::SecurityLevel::kSemiHonest);
  SCL_TEST_CHECK(found->auth_compat == scl::AuthId::kPlain);
  SCL_TEST_CHECK(found->cost.comm_online == 1.5);

  // lookup 未命中
  SCL_TEST_CHECK(scl::lookup("matmul", "nonexistent") == nullptr);
  SCL_TEST_CHECK(scl::lookup("relu", "ot") == nullptr);

  // make_kernel：工厂构造
  auto mk = scl::make_kernel(*found);
  SCL_TEST_CHECK(mk.is_ok());
  scl::IBackendKernel* kernel = mk.value();
  SCL_TEST_CHECK(kernel != nullptr);
  SCL_TEST_CHECK(kernel->meta().id == found->id);
  delete kernel;

  // make_kernel：未注册报错
  auto mk2 = scl::make_kernel(make_meta("matmul", "nonexistent"));
  SCL_TEST_CHECK(mk2.is_err());
  SCL_TEST_CHECK(mk2.error().code == scl::SclErrorCode::kUnsupported);

  // make_kernel：工厂为空报错
  auto mk3 = scl::make_kernel(make_meta("matmul", "he"));
  SCL_TEST_CHECK(mk3.is_err());
  SCL_TEST_CHECK(mk3.error().code == scl::SclErrorCode::kUnsupported);
  return 0;
}

int test_list_backends() {
  scl::reset_registry_for_test();

  // matmul 两个后端 + relu 一个后端
  SCL_TEST_CHECK(
      scl::register_backend_checked(make_meta("matmul", "ot"), nullptr).is_ok());
  SCL_TEST_CHECK(
      scl::register_backend_checked(make_meta("matmul", "he"), nullptr).is_ok());
  SCL_TEST_CHECK(
      scl::register_backend_checked(make_meta("relu", "fss"), nullptr).is_ok());

  // 按 op_name 过滤
  std::vector<scl::BackendMeta> mm = scl::list_backends("matmul");
  SCL_TEST_CHECK(mm.size() == 2);
  int ot_count = 0;
  int he_count = 0;
  for (const auto& m : mm) {
    if (m.id.backend_name == "ot") {
      ++ot_count;
    }
    if (m.id.backend_name == "he") {
      ++he_count;
    }
    SCL_TEST_CHECK(m.id.op_name == "matmul");
  }
  SCL_TEST_CHECK(ot_count == 1);
  SCL_TEST_CHECK(he_count == 1);

  // relu 只有 1 个
  std::vector<scl::BackendMeta> rl = scl::list_backends("relu");
  SCL_TEST_CHECK(rl.size() == 1);
  SCL_TEST_CHECK(rl[0].id.backend_name == "fss");

  // 无匹配
  SCL_TEST_CHECK(scl::list_backends("nonexistent").empty());
  return 0;
}

int test_material_type_id() {
  // 注意：物料类型注册表进程级持久（无 reset——幂等注册语义下无需），
  // 此用例不依赖其它用例的注册状态，只验证相对关系。

  // 不同名字 -> 不同 id
  auto r1 = scl::register_material_type_checked("test.fss.dcf.key");
  SCL_TEST_CHECK(r1.is_ok());
  auto r2 = scl::register_material_type_checked("test.ot.correlate");
  SCL_TEST_CHECK(r2.is_ok());
  SCL_TEST_CHECK(r1.value() != r2.value());
  SCL_TEST_CHECK(r1.value() != scl::kMaterialTypeInvalid);
  SCL_TEST_CHECK(r2.value() != scl::kMaterialTypeInvalid);

  // 同名幂等重注册 -> 同 id
  auto r1b = scl::register_material_type_checked("test.fss.dcf.key");
  SCL_TEST_CHECK(r1b.is_ok());
  SCL_TEST_CHECK(r1b.value() == r1.value());

  // 空名字报错（abort 版共享该失败路径实现）
  auto r3 = scl::register_material_type_checked("");
  SCL_TEST_CHECK(r3.is_err());
  SCL_TEST_CHECK(r3.error().code == scl::SclErrorCode::kInvalidArgument);
  return 0;
}

int test_shape() {
  // 标量
  scl::Shape scalar;
  SCL_TEST_CHECK(scalar.ndim == 0);
  SCL_TEST_CHECK(scalar.num_elements() == 1);

  // 一维
  scl::Shape vec1;
  vec1.dims[0] = 7;
  vec1.ndim = 1;
  SCL_TEST_CHECK(vec1.num_elements() == 7);

  // 四维（kMaxDims 上界）
  scl::Shape mat4;
  mat4.dims[0] = 2;
  mat4.dims[1] = 3;
  mat4.dims[2] = 4;
  mat4.dims[3] = 5;
  mat4.ndim = 4;
  SCL_TEST_CHECK(mat4.num_elements() == 120);

  // operator== / !=
  scl::Shape mat4b = mat4;
  SCL_TEST_CHECK(mat4 == mat4b);
  SCL_TEST_CHECK(!(mat4 != mat4b));
  mat4b.dims[3] = 6;
  SCL_TEST_CHECK(mat4 != mat4b);
  SCL_TEST_CHECK(!(mat4 == mat4b));

  // 维度数不同的不等
  scl::Shape vec2;
  vec2.dims[0] = 2;
  vec2.dims[1] = 3;
  vec2.ndim = 2;
  scl::Shape vec3;
  vec3.dims[0] = 6;
  vec3.ndim = 1;
  SCL_TEST_CHECK(vec2 != vec3);  // 2*3 vs 6：num_elements 相同但 shape 不同
  SCL_TEST_CHECK(vec2.num_elements() == vec3.num_elements());
  return 0;
}

int test_material_handle_move() {
  auto rt = scl::register_material_type_checked("test.beaver.triple");
  SCL_TEST_CHECK(rt.is_ok());

  scl::MaterialHandle src;
  src.type = rt.value();
  src.shape.dims[0] = 4;
  src.shape.ndim = 1;
  src.data.push_back(0x0123456789abcdefULL);
  src.data.push_back(0xfedcba9876543210ULL);
  src.data.push_back(0x1111222233334444ULL);
  src.data.push_back(0x5555666677778888ULL);
  src.mac_placeholder = 0;  // [M4] 预留字段可读可写（占位语义）

  // move 构造：目的接管缓冲区；源 data 为空（SecretVec move 语义：
  // std::vector move 接管堆缓冲，源置空——秘密无残留双份，§4.2/§6.2
  // 所有权转移唯一合法形态）
  scl::MaterialHandle dst(std::move(src));
  SCL_TEST_CHECK(dst.data.size() == 4);
  SCL_TEST_CHECK(dst.data[0] == 0x0123456789abcdefULL);
  SCL_TEST_CHECK(dst.data[3] == 0x5555666677778888ULL);
  SCL_TEST_CHECK(dst.type == rt.value());
  SCL_TEST_CHECK(dst.shape.dims[0] == 4);
  SCL_TEST_CHECK(src.data.empty());  // move 后源缓冲已转移（无拷贝残留）
  SCL_TEST_CHECK(src.data.size() == 0);

  // move 赋值同语义
  scl::MaterialHandle dst2;
  dst2 = std::move(dst);
  SCL_TEST_CHECK(dst2.data.size() == 4);
  SCL_TEST_CHECK(dst2.data[1] == 0xfedcba9876543210ULL);
  SCL_TEST_CHECK(dst.data.empty());

  // 析构路径：dst/dst2 出作用域时 data 经 SecureZeroAllocator::deallocate
  // 清零（§4.2，实现层面保证；已释放内存不可安全观测，测功能面即可）。
  return 0;
}

// LocalMaterialSource 最小实现：走 IMaterialSource 协议（M1 形态）。
class TestLocalMaterialSource final : public scl::IMaterialSource {
 public:
  scl::Result<scl::MaterialHandle> acquire(scl::MaterialTypeId type,
                                           const scl::Shape& shape) override {
    if (type == scl::kMaterialTypeInvalid) {
      return scl::Result<scl::MaterialHandle>::err(
          {scl::SclErrorCode::kInvalidArgument, "test source: invalid material type"});
    }
    scl::MaterialHandle h;
    h.type = type;
    h.shape = shape;
    h.data.resize(shape.num_elements());  // 测试数据全 0 即可（非秘密语义）
    return scl::Result<scl::MaterialHandle>::ok(std::move(h));
  }
};

int test_material_source_interface() {
  auto rt = scl::register_material_type_checked("test.source.material");
  SCL_TEST_CHECK(rt.is_ok());

  TestLocalMaterialSource source;
  scl::Shape s;
  s.dims[0] = 2;
  s.dims[1] = 3;
  s.ndim = 2;

  auto r = source.acquire(rt.value(), s);
  SCL_TEST_CHECK(r.is_ok());
  SCL_TEST_CHECK(r.value().type == rt.value());
  SCL_TEST_CHECK(r.value().shape == s);
  SCL_TEST_CHECK(r.value().data.size() == 6);

  // 错误路径
  auto r_err = source.acquire(scl::kMaterialTypeInvalid, s);
  SCL_TEST_CHECK(r_err.is_err());
  SCL_TEST_CHECK(r_err.error().code == scl::SclErrorCode::kInvalidArgument);
  return 0;
}

}  // namespace

int main() {
  if (test_register_and_lookup() != 0) {
    return 1;
  }
  if (test_list_backends() != 0) {
    return 1;
  }
  if (test_material_type_id() != 0) {
    return 1;
  }
  if (test_shape() != 0) {
    return 1;
  }
  if (test_material_handle_move() != 0) {
    return 1;
  }
  if (test_material_source_interface() != 0) {
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
