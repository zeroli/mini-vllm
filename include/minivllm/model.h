#pragma once

#include "tokenizer.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace minivllm {
constexpr std::size_t hidden_size = 8;
using Vector = std::array<float, hidden_size>;
struct KV {
    Vector key{};
    Vector value{};
};

class KVCache {
public:
    virtual ~KVCache() = default;
    virtual std::size_t size() const = 0;
    virtual void append(const KV& kv) = 0;
    virtual const KV& at(std::size_t position) const = 0;
};

class ContiguousCache : public KVCache {
public:
    std::size_t size() const override { return entries_.size(); }
    void append(const KV& kv) override { entries_.push_back(kv); }
    const KV& at(std::size_t position) const override { return entries_.at(position); }
private:
    std::vector<KV> entries_;
};

class Transformer {
public:
    std::vector<float> forward(int token, KVCache& cache) const {
        if (token < 0 || token >= Tokenizer::vocab_size) {
            throw std::invalid_argument("invalid model token");
        }
        const std::size_t position = cache.size();
        Vector x{};
        for (std::size_t i = 0; i < hidden_size; ++i) {
            x[i] = weight(1, static_cast<std::size_t>(token), i) +
                   0.1f * std::sin(static_cast<float>(position) / std::pow(10.0f, static_cast<float>(i) / 8.0f));
        }
        const Vector normalized = norm(x);
        const Vector q = linear(normalized, 2);
        KV current{linear(normalized, 3), linear(normalized, 4)};
        cache.append(current);
        std::vector<float> scores(cache.size());
        for (std::size_t p = 0; p < cache.size(); ++p) {
            float dot = 0.0f;
            for (std::size_t i = 0; i < hidden_size; ++i) dot += q[i] * cache.at(p).key[i];
            scores[p] = dot / std::sqrt(static_cast<float>(hidden_size));
        }
        const float max_score = *std::max_element(scores.begin(), scores.end());
        float sum = 0.0f;
        for (float& score : scores) { score = std::exp(score - max_score); sum += score; }
        Vector attention{};
        for (std::size_t p = 0; p < scores.size(); ++p) {
            for (std::size_t i = 0; i < hidden_size; ++i) {
                attention[i] += (scores[p] / sum) * cache.at(p).value[i];
            }
        }
        Vector projected = linear(attention, 5);
        for (std::size_t i = 0; i < hidden_size; ++i) x[i] += projected[i];
        Vector ff = linear(norm(x), 6);
        for (float& value : ff) value = std::max(0.0f, value);
        ff = linear(ff, 7);
        for (std::size_t i = 0; i < hidden_size; ++i) x[i] += ff[i];
        x = norm(x);
        std::vector<float> logits(Tokenizer::vocab_size);
        for (std::size_t t = 0; t < logits.size(); ++t) {
            for (std::size_t i = 0; i < hidden_size; ++i) logits[t] += x[i] * weight(8, t, i);
        }
        return logits;
    }

private:
    static float weight(int matrix, std::size_t row, std::size_t column) {
        const double n = static_cast<double>((matrix * 997 + (row % 10000) * 31 + column * 17) % 100000);
        return static_cast<float>(std::sin(n * 0.17) * 0.2);
    }
    static Vector linear(const Vector& input, int matrix) {
        Vector result{};
        for (std::size_t row = 0; row < hidden_size; ++row) {
            for (std::size_t col = 0; col < hidden_size; ++col) {
                result[row] += weight(matrix, row, col) * input[col];
            }
        }
        return result;
    }
    static Vector norm(const Vector& input) {
        float mean = 0.0f;
        for (float v : input) mean += v;
        mean /= static_cast<float>(hidden_size);
        float variance = 0.0f;
        for (float v : input) variance += (v - mean) * (v - mean);
        variance /= static_cast<float>(hidden_size);
        Vector result{};
        for (std::size_t i = 0; i < hidden_size; ++i) result[i] = (input[i] - mean) / std::sqrt(variance + 1e-5f);
        return result;
    }
};
}
