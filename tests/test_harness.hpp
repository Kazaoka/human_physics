#pragma once

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace human_sim::test {

inline int& failureCount() noexcept {
    static int count = 0;
    return count;
}

inline void checkCondition(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        std::cerr << "[FAIL] " << file << ":" << line << " -> " << expression << '\n';
        ++failureCount();
    }
}

[[nodiscard]] inline bool nearlyEqual(double a, double b, double tolerance = 1e-9) noexcept {
    return std::abs(a - b) <= tolerance;
}

[[nodiscard]] inline int finishTestSuite(std::string_view suiteName) {
    if (failureCount() == 0) {
        std::cout << "[PASS] All " << suiteName << " tests passed.\n";
        return EXIT_SUCCESS;
    }
    std::cerr << "[FAIL] " << failureCount() << " check(s) failed in " << suiteName << ".\n";
    return EXIT_FAILURE;
}

} // namespace human_sim::test

#define TEST_CHECK(expr) ::human_sim::test::checkCondition((expr), #expr, __FILE__, __LINE__)
