#include "test.h"
#include "minivllm/paged_cache.h"

using namespace minivllm;

TEST(paged_matches_contiguous_across_blocks) {
    BlockPool pool(8, 2);
    PagedCache paged(pool);
    ContiguousCache contiguous;
    Transformer model;
    for (int token : {Tokenizer::bos, 1, 2, 3, 4}) {
        auto a = model.forward(token, contiguous);
        auto b = model.forward(token, paged);
        for (std::size_t i = 0; i < a.size(); ++i) CHECK(std::abs(a[i] - b[i]) < 1e-6f);
    }
    CHECK(paged.size() == 5);
    CHECK(pool.free_blocks() == 5);
}

TEST(paged_sharing_copy_on_write_and_release) {
    BlockPool pool(3, 2);
    {
        PagedCache first(pool);
        KV a{}, b{};
        a.key[0] = 1.0f;
        b.key[0] = 2.0f;
        first.append(a);
        auto copy = first.clone_prefix(1);
        CHECK(pool.free_blocks() == 2);
        copy->append(b);
        CHECK(pool.free_blocks() == 1);
        CHECK(first.size() == 1);
        CHECK(copy->at(0).key[0] == 1.0f);
        CHECK(copy->at(1).key[0] == 2.0f);
        first.append(a);
        CHECK(first.at(1).key[0] == 1.0f);
    }
    CHECK(pool.free_blocks() == 3);
}

TEST(paged_exhaustion_preserves_state) {
    BlockPool pool(1, 1);
    PagedCache cache(pool);
    cache.append(KV{});
    bool threw = false;
    try { cache.append(KV{}); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
    CHECK(cache.size() == 1);
    threw = false;
    try { cache.at(1); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);
}
