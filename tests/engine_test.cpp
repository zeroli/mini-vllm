#include "test.h"
#include "minivllm/engine.h"

using namespace minivllm;

static void drain(Engine& engine) {
    for (int i = 0; engine.has_work() && i < 1000; ++i) CHECK(engine.step() > 0);
    CHECK(!engine.has_work());
}

TEST(engine_batches_match_independent_runs) {
    Engine batch(20, 2, 2, 2, 8);
    const auto a = batch.add("ab", 3);
    CHECK(batch.step() == 2);
    const auto b = batch.add("xy", 3);
    drain(batch);
    Engine separate(20, 2, 1, 1, 0);
    const auto x = separate.add("ab", 3);
    const auto y = separate.add("xy", 3);
    drain(separate);
    CHECK(batch.get(a).output == separate.get(x).output);
    CHECK(batch.get(b).output == separate.get(y).output);
    CHECK(batch.get(a).state == RequestState::finished);
}

TEST(engine_prefix_reuse_and_eviction) {
    Engine engine(3, 2, 2, 3, 8);
    const auto a = engine.add("abc", 2);
    drain(engine);
    const auto b = engine.add("abc", 2);
    drain(engine);
    CHECK(engine.get(b).reused_tokens == 2);
    CHECK(engine.get(a).output == engine.get(b).output);
    const auto c = engine.add("XYZ", 2);
    drain(engine);
    CHECK(engine.get(c).state == RequestState::finished);
}

TEST(engine_reserves_capacity_and_rejects_impossible_request) {
    Engine engine(2, 2, 2, 1, 0);
    const auto a = engine.add("ab", 2);
    const auto b = engine.add("cd", 2);
    engine.step();
    CHECK(engine.get(a).state == RequestState::running);
    CHECK(engine.get(b).state == RequestState::waiting);
    drain(engine);
    CHECK(engine.free_blocks() == 2);
    bool threw = false;
    try { engine.add("abcde", 2); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { engine.add("", 0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(engine_fair_budget_and_seed_isolation) {
    Engine batch(20, 2, 2, 1, 0);
    const auto a = batch.add("a", 3, 1.0f, 9);
    const auto b = batch.add("b", 3, 1.0f, 11);
    CHECK(batch.step() == 1);
    CHECK(batch.get(a).processed_tokens == 1);
    CHECK(batch.get(b).processed_tokens == 0);
    CHECK(batch.step() == 1);
    CHECK(batch.get(b).processed_tokens == 1);
    drain(batch);
    Engine separate(20, 2, 1, 4, 0);
    auto other = separate.add("a", 3, 1.0f, 9);
    drain(separate);
    CHECK(batch.get(a).output == separate.get(other).output);
}
