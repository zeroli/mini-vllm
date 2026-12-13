#pragma once

#include "paged_cache.h"
#include <algorithm>
#include <list>

namespace minivllm {
class PrefixCache {
public:
    PrefixCache(BlockPool& pool, std::size_t max_entries)
        : pool_(pool), max_entries_(max_entries) {}

    void insert(const std::vector<int>& tokens, const PagedCache& cache, std::size_t count) {
        if (!cache.uses_pool(pool_) || count == 0 || count > tokens.size() ||
            count > cache.size() || count % pool_.block_size() != 0) {
            throw std::invalid_argument("invalid cached prefix");
        }
        if (max_entries_ == 0) return;
        std::vector<int> key(tokens.begin(), tokens.begin() + count);
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->tokens == key) {
                entries_.splice(entries_.begin(), entries_, it);
                return;
            }
        }
        auto snapshot = cache.clone_prefix(count);
        entries_.push_front(Entry{std::move(key), std::move(snapshot)});
        while (entries_.size() > max_entries_) evict_one();
    }

    std::unique_ptr<PagedCache> lookup(const std::vector<int>& tokens) {
        auto best = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->tokens.size() < tokens.size() &&
                (best == entries_.end() || it->tokens.size() > best->tokens.size()) &&
                std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin())) {
                best = it;
            }
        }
        if (best == entries_.end()) return std::make_unique<PagedCache>(pool_);
        auto result = best->cache->clone_prefix(best->cache->size());
        entries_.splice(entries_.begin(), entries_, best);
        return result;
    }
    bool evict_one() {
        if (entries_.empty()) return false;
        entries_.pop_back();
        return true;
    }
    std::size_t size() const { return entries_.size(); }

private:
    struct Entry {
        std::vector<int> tokens;
        std::unique_ptr<PagedCache> cache;
    };
    BlockPool& pool_;
    std::size_t max_entries_;
    std::list<Entry> entries_;
};
}
