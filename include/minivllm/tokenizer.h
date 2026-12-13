#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace minivllm {
class Tokenizer {
public:
    static constexpr int bos = 256;
    static constexpr int eos = 257;
    static constexpr int vocab_size = 258;

    std::vector<int> encode(const std::string& text) const {
        std::vector<int> tokens{bos};
        for (unsigned char c : text) tokens.push_back(static_cast<int>(c));
        return tokens;
    }

    std::string decode(const std::vector<int>& tokens) const {
        std::string text;
        for (int token : tokens) {
            if (token >= 0 && token < 256) text.push_back(static_cast<char>(token));
            else if (token != bos && token != eos) throw std::invalid_argument("invalid token");
        }
        return text;
    }
};
}
