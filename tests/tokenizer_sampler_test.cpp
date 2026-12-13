#include "test.h"
#include "minivllm/sampler.h"
#include "minivllm/tokenizer.h"
#include <limits>

using namespace minivllm;

TEST(tokenizer_round_trip_bytes) {
    Tokenizer tokenizer;
    const std::string input("A\0\xff", 3);
    auto tokens = tokenizer.encode(input);
    CHECK(tokens.size() == 4);
    CHECK(tokens.front() == Tokenizer::bos);
    CHECK(tokenizer.decode(tokens) == input);
    CHECK(tokenizer.encode("").size() == 1);
    bool threw = false;
    try { tokenizer.decode({-1}); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}

TEST(sampler_greedy_and_seeded) {
    Sampler a(42), b(42);
    CHECK(a.sample({1.0f, 3.0f, 3.0f}) == 1);
    for (int i = 0; i < 20; ++i) {
        CHECK(a.sample({0.0f, 1.0f, 2.0f}, 1.0f) ==
              b.sample({0.0f, 1.0f, 2.0f}, 1.0f));
    }
}

TEST(sampler_rejects_bad_input) {
    Sampler sampler;
    bool threw = false;
    try { sampler.sample({}); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { sampler.sample({0.0f}, -1.0f); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    threw = false;
    try { sampler.sample({std::numeric_limits<float>::infinity()}); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
}
