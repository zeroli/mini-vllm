#pragma once

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace test {
using Case = std::pair<std::string, std::function<void()>>;
inline std::vector<Case>& cases() {
    static std::vector<Case> all;
    return all;
}
struct Register {
    Register(const char* name, std::function<void()> fn) {
        cases().emplace_back(name, std::move(fn));
    }
};
inline void check(bool ok, const char* expression, int line) {
    if (!ok) {
        throw std::runtime_error(std::string("line ") + std::to_string(line) +
                                 ": " + expression);
    }
}
}

#define TEST(name) \
    static void name(); \
    static test::Register reg_##name(#name, name); \
    static void name()
#define CHECK(expr) test::check(static_cast<bool>(expr), #expr, __LINE__)
