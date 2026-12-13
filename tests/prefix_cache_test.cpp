#include "test.h"
#include "minivllm/prefix_cache.h"

using namespace minivllm;

TEST(prefix_longest_match_preserves_model_results) {
    BlockPool pool(12, 2);
    PrefixCache prefixes(pool, 4);
    Transformer model;
    const std::vector<int> original{256, 1, 2, 3};
    PagedCache initial(pool);
    for (int token : original) model.forward(token, initial);
    prefixes.insert(original, initial, 2);
    prefixes.insert(original, initial, 4);
    auto reused = prefixes.lookup({256, 1, 2, 3, 5});
    CHECK(reused->size() == 4);
    ContiguousCache fresh;
    for (int token : original) model.forward(token, fresh);
    auto actual = model.forward(5, *reused);
    auto expected = model.forward(5, fresh);
    for (std::size_t i = 0; i < actual.size(); ++i) CHECK(std::abs(actual[i] - expected[i]) < 1e-6f);
    auto exact = prefixes.lookup(original);
    CHECK(exact->size() == 2);
    auto miss = prefixes.lookup({256, 9});
    CHECK(miss->size() == 0);
}

TEST(prefix_lru_and_pinned_blocks) {
    BlockPool pool(4, 2);
    PrefixCache prefixes(pool, 1);
    {
        PagedCache first(pool);
        first.append(KV{});
        first.append(KV{});
        prefixes.insert({1, 2}, first, 2);
    }
    CHECK(pool.free_blocks() == 3);
    auto held = prefixes.lookup({1, 2, 3});
    CHECK(held->size() == 2);
    CHECK(prefixes.evict_one());
    CHECK(pool.free_blocks() == 3);
    held.reset();
    CHECK(pool.free_blocks() == 4);
    CHECK(!prefixes.evict_one());
}

TEST(prefix_rejects_foreign_or_partial_blocks) {
    BlockPool a(2, 2), b(2, 2);
    PrefixCache prefixes(a, 2);
    PagedCache cache(b);
    cache.append(KV{});
    bool threw = false;
    try { prefixes.insert({1}, cache, 1); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(prefix_evicts_least_recently_used_entry) {
    BlockPool pool(4, 1);
    PrefixCache prefixes(pool, 2);
    PagedCache first(pool), second(pool), third(pool);
    first.append(KV{});
    second.append(KV{});
    third.append(KV{});
    prefixes.insert({1}, first, 1);
    prefixes.insert({2}, second, 1);
    CHECK(prefixes.lookup({1, 9})->size() == 1);
    prefixes.insert({3}, third, 1);
    CHECK(prefixes.lookup({1, 9})->size() == 1);
    CHECK(prefixes.lookup({2, 9})->size() == 0);
    CHECK(prefixes.lookup({3, 9})->size() == 1);
}
