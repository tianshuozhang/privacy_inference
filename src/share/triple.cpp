// share/triple.cpp —— Beaver 三元组物料契约实现（development-plan.md §6.1-7）
//
// 头注契约见 share/triple.h（纯数据契约；生成器在 ops/backends/<proto>/
// material_gen.cpp——依赖方向决策见该头注）。
#include "share/triple.h"

namespace sharea::share {

MaterialTypeId triple_material_type() {
  // 幂等注册（registry/material.h 契约）。
  return register_material_type(kTripleMaterialName);
}

}  // namespace sharea::share
