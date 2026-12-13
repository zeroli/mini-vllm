#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace minivllm {
class Sampler {
public:
    explicit Sampler(unsigned seed = 0) : rng_(seed) {}

    int sample(const std::vector<float>& logits, float temperature = 0.0f) {
        if (logits.empty() || !std::isfinite(temperature) || temperature < 0.0f) {
            throw std::invalid_argument("invalid sampling parameters");
        }
        for (float value : logits) {
            if (!std::isfinite(value)) throw std::invalid_argument("non-finite logit");
        }
        const auto best = std::max_element(logits.begin(), logits.end());
        if (temperature == 0.0f) return static_cast<int>(best - logits.begin());
        std::vector<double> weights;
        weights.reserve(logits.size());
        for (float value : logits) {
            weights.push_back(std::exp((static_cast<double>(value) - *best) / temperature));
        }
        std::discrete_distribution<int> distribution(weights.begin(), weights.end());
        return distribution(rng_);
    }
private:
    std::mt19937 rng_;
};
}
