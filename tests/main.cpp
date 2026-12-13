#include "test.h"
#include <exception>
#include <iostream>

int main() {
    int failed = 0;
    for (const auto& entry : test::cases()) {
        try {
            entry.second();
            std::cout << "[OK] " << entry.first << '\n';
        } catch (const std::exception& e) {
            ++failed;
            std::cerr << "[FAIL] " << entry.first << ": " << e.what() << '\n';
        }
    }
    std::cout << test::cases().size() << " tests, " << failed << " failed\n";
    return failed == 0 ? 0 : 1;
}

TEST(test_framework) {
    CHECK(1 + 1 == 2);
}
