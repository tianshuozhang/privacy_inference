// runtime/party.cpp —— Party 组装实现（development-plan.md §6.1-4）
#include "runtime/party.h"

#include <utility>

namespace sharea {

namespace {

// 独占池默认线程数与工厂默认一致（主文档 §5.5 threads=16）。
constexpr std::size_t kDefaultThreads = 16;

}  // namespace

Party::Party(Role role, IChannel& channel, ThreadPool& shared_pool,
             std::uint32_t party_id)
    : m_role(role),
      m_channel(&channel),
      m_pool(&shared_pool),
      m_owned_pool(nullptr),
      m_party_id(party_id) {}

Party::Party(Role role, IChannel& channel, std::size_t threads,
             std::uint32_t party_id)
    : m_role(role),
      m_channel(&channel),
      m_pool(nullptr),
      m_owned_pool(new ThreadPool(threads)),
      m_party_id(party_id) {
  m_pool = m_owned_pool.get();
}

std::unique_ptr<Party> make_party(Role role, IChannel& channel,
                                  std::size_t threads) {
  return std::unique_ptr<Party>(new Party(role, channel, threads, 0));
}

std::unique_ptr<Party> make_party(Role role, IChannel& channel,
                                  ThreadPool& shared_pool) {
  return std::unique_ptr<Party>(new Party(role, channel, shared_pool, 0));
}

}  // namespace sharea
