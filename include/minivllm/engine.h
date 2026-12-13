#pragma once

#include "prefix_cache.h"
#include "sampler.h"
#include <deque>
#include <limits>
#include <list>

namespace minivllm {
enum class RequestState { waiting, running, finished };

struct Request {
    std::size_t id;
    std::vector<int> prompt;
    std::vector<int> output;
    std::size_t max_new_tokens;
    float temperature;
    RequestState state = RequestState::waiting;
    std::size_t reused_tokens = 0;
    std::size_t processed_tokens = 0;

    Request(std::size_t request_id, std::vector<int> input, std::size_t max_new,
            float temp, unsigned seed, std::size_t blocks)
        : id(request_id), prompt(std::move(input)), max_new_tokens(max_new),
          temperature(temp), sampler(seed), reserved_blocks(blocks) {}
private:
    friend class Engine;
    Sampler sampler;
    std::size_t reserved_blocks;
    std::unique_ptr<PagedCache> cache;
};

class Engine {
public:
    Engine(std::size_t block_count, std::size_t block_size, std::size_t max_running,
           std::size_t token_budget, std::size_t prefix_entries)
        : pool_(block_count, block_size), prefixes_(pool_, prefix_entries),
          max_running_(max_running), token_budget_(token_budget) {
        if (max_running == 0 || token_budget == 0) throw std::invalid_argument("invalid scheduler limits");
    }

    std::size_t add(const std::string& text, std::size_t max_new_tokens,
                    float temperature = 0.0f, unsigned seed = 0) {
        if (max_new_tokens == 0 || !std::isfinite(temperature) || temperature < 0.0f) {
            throw std::invalid_argument("invalid request parameters");
        }
        auto prompt = tokenizer_.encode(text);
        if (max_new_tokens - 1 > std::numeric_limits<std::size_t>::max() - prompt.size()) {
            throw std::invalid_argument("request too large");
        }
        const auto positions = prompt.size() + max_new_tokens - 1;
        const auto blocks = positions / pool_.block_size() + (positions % pool_.block_size() != 0 ? 1 : 0);
        if (blocks > pool_.capacity()) throw std::invalid_argument("request exceeds KV capacity");
        if (next_id_ == std::numeric_limits<std::size_t>::max()) throw std::overflow_error("request id overflow");
        requests_.emplace_back(next_id_, std::move(prompt), max_new_tokens, temperature, seed, blocks);
        try {
            waiting_.push_back(&requests_.back());
        } catch (...) {
            requests_.pop_back();
            throw;
        }
        return next_id_++;
    }

    const Request& get(std::size_t id) const {
        for (const auto& request : requests_) if (request.id == id) return request;
        throw std::out_of_range("unknown request");
    }
    bool has_work() const { return !waiting_.empty() || !running_.empty(); }
    std::size_t free_blocks() const { return pool_.free_blocks(); }

    std::size_t step() {
        admit();
        std::size_t processed = 0;
        while (processed < token_budget_ && !running_.empty()) {
            Request* request = running_.front();
            ensure_write_space(*request);
            const bool prefill = request->cache->size() < request->prompt.size();
            const int token = prefill ? request->prompt[request->cache->size()] : request->output.back();
            auto logits = model_.forward(token, *request->cache);
            request->processed_tokens = request->cache->size();
            ++processed;
            if (prefill && request->cache->size() % pool_.block_size() == 0) {
                prefixes_.insert(request->prompt, *request->cache, request->cache->size());
            }
            if (request->cache->size() >= request->prompt.size()) {
                const int next = request->sampler.sample(logits, request->temperature);
                request->output.push_back(next);
                if (next == Tokenizer::eos || request->output.size() == request->max_new_tokens) {
                    request->state = RequestState::finished;
                    request->cache.reset();
                    reserved_ -= request->reserved_blocks;
                    running_.pop_front();
                    admit();
                    continue;
                }
            }
            running_.pop_front();
            running_.push_back(request);
        }
        return processed;
    }

private:
    void admit() {
        while (!waiting_.empty() && running_.size() < max_running_) {
            Request* request = waiting_.front();
            if (request->reserved_blocks > pool_.capacity() - reserved_) break;
            auto cache = prefixes_.lookup(request->prompt);
            running_.push_back(request);
            request->reused_tokens = cache->size();
            request->processed_tokens = cache->size();
            request->cache = std::move(cache);
            request->state = RequestState::running;
            reserved_ += request->reserved_blocks;
            waiting_.pop_front();
        }
    }
    void ensure_write_space(const Request& request) {
        if (request.cache->size() % pool_.block_size() != 0) return;
        while (pool_.free_blocks() == 0 && prefixes_.evict_one()) {}
        if (pool_.free_blocks() == 0) throw std::logic_error("KV reservation invariant violated");
    }

    BlockPool pool_;
    PrefixCache prefixes_;
    Tokenizer tokenizer_;
    Transformer model_;
    std::size_t max_running_;
    std::size_t token_budget_;
    std::size_t reserved_ = 0;
    std::size_t next_id_ = 0;
    std::list<Request> requests_;
    std::deque<Request*> waiting_;
    std::deque<Request*> running_;
};
}
