#pragma once

#include "model.h"
#include <limits>
#include <memory>

namespace minivllm {
class BlockPool {
public:
    BlockPool(std::size_t count, std::size_t block_size) : block_size_(block_size) {
        if (count == 0 || block_size == 0) throw std::invalid_argument("invalid block pool size");
        blocks_.reserve(count);
        free_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            blocks_.push_back(Block{std::vector<KV>(block_size), 0});
            free_.push_back(count - i - 1);
        }
    }
    BlockPool(const BlockPool&) = delete;
    BlockPool& operator=(const BlockPool&) = delete;
    BlockPool(BlockPool&&) = delete;
    BlockPool& operator=(BlockPool&&) = delete;
    std::size_t block_size() const { return block_size_; }
    std::size_t capacity() const { return blocks_.size(); }
    std::size_t free_blocks() const { return free_.size(); }

private:
    friend class PagedCache;
    struct Block { std::vector<KV> entries; std::size_t refs; };
    std::size_t allocate() {
        if (free_.empty()) throw std::runtime_error("KV block pool exhausted");
        const auto id = free_.back();
        free_.pop_back();
        blocks_[id].refs = 1;
        return id;
    }
    void retain(std::size_t id) {
        if (blocks_[id].refs == std::numeric_limits<std::size_t>::max()) {
            throw std::overflow_error("block reference count overflow");
        }
        ++blocks_[id].refs;
    }
    void release(std::size_t id) {
        if (--blocks_[id].refs == 0) free_.push_back(id);
    }
    std::size_t block_size_;
    std::vector<Block> blocks_;
    std::vector<std::size_t> free_;
};

class PagedCache : public KVCache {
public:
    explicit PagedCache(BlockPool& pool) : pool_(pool) {}
    PagedCache(const PagedCache&) = delete;
    PagedCache& operator=(const PagedCache&) = delete;
    ~PagedCache() override {
        for (auto id : blocks_) pool_.release(id);
    }
    std::size_t size() const override { return size_; }
    std::size_t block_size() const { return pool_.block_size(); }
    bool uses_pool(const BlockPool& pool) const { return &pool_ == &pool; }
    const KV& at(std::size_t position) const override {
        if (position >= size_) throw std::out_of_range("KV position");
        return pool_.blocks_[blocks_[position / block_size()]].entries[position % block_size()];
    }
    void append(const KV& kv) override {
        const std::size_t offset = size_ % block_size();
        if (offset == 0) {
            blocks_.reserve(blocks_.size() + 1);
            blocks_.push_back(pool_.allocate());
        } else if (pool_.blocks_[blocks_.back()].refs > 1) {
            const auto old = blocks_.back();
            const auto replacement = pool_.allocate();
            pool_.blocks_[replacement].entries = pool_.blocks_[old].entries;
            blocks_.back() = replacement;
            pool_.release(old);
        }
        pool_.blocks_[blocks_.back()].entries[offset] = kv;
        ++size_;
    }
    std::unique_ptr<PagedCache> clone_prefix(std::size_t count) const {
        if (count > size_ || (count != size_ && count % block_size() != 0)) {
            throw std::invalid_argument("prefix must end at a block boundary");
        }
        auto result = std::make_unique<PagedCache>(pool_);
        const std::size_t n = count / block_size() + (count % block_size() != 0 ? 1 : 0);
        result->blocks_.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            pool_.retain(blocks_[i]);
            result->blocks_.push_back(blocks_[i]);
        }
        result->size_ = count;
        return result;
    }
private:
    BlockPool& pool_;
    std::vector<std::size_t> blocks_;
    std::size_t size_ = 0;
};
}
