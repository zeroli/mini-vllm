#include "test.h"
#include "minivllm/model.h"

using namespace minivllm;

TEST(model_incremental_matches_prefix_recomputation) {
    Transformer model;
    ContiguousCache incremental;
    const std::vector<int> tokens{Tokenizer::bos, 65, 66, 65};
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        auto actual = model.forward(tokens[i], incremental);
        ContiguousCache fresh;
        std::vector<float> expected;
        for (std::size_t j = 0; j <= i; ++j) expected = model.forward(tokens[j], fresh);
        CHECK(actual.size() == Tokenizer::vocab_size);
        for (std::size_t j = 0; j < actual.size(); ++j) CHECK(std::abs(actual[j] - expected[j]) < 1e-6f);
    }
    CHECK(incremental.size() == tokens.size());
}

TEST(model_context_and_invalid_tokens) {
    Transformer model;
    ContiguousCache a, b;
    model.forward(1, a);
    model.forward(2, b);
    auto x = model.forward(3, a);
    auto y = model.forward(3, b);
    bool different = false;
    for (std::size_t i = 0; i < x.size(); ++i) different |= std::abs(x[i] - y[i]) > 1e-5f;
    CHECK(different);
    bool threw = false;
    try { model.forward(-1, a); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    CHECK(a.size() == 2);
}
