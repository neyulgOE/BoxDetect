#pragma once

#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mini_gtest {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

inline int& currentFailures() {
    static int failures = 0;
    return failures;
}

struct Registrar {
    Registrar(const std::string& suite, const std::string& name, std::function<void()> fn) {
        registry().push_back({suite + "." + name, std::move(fn)});
    }
};

struct FatalFailure : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace mini_gtest

#define TEST(suite, name)                                                     \
    static void suite##_##name##_impl();                                      \
    static ::mini_gtest::Registrar suite##_##name##_reg(                      \
        #suite, #name, &suite##_##name##_impl);                               \
    static void suite##_##name##_impl()

#define MINI_CHECK(cond, msg, fatal)                                          \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::cerr << "  [FAIL] " << __FILE__ << ":" << __LINE__ << " -> " \
                      << (msg) << "\n";                                       \
            ::mini_gtest::currentFailures()++;                                \
            if (fatal) throw ::mini_gtest::FatalFailure(msg);                 \
        }                                                                     \
    } while (0)

#define EXPECT_TRUE(c)      MINI_CHECK((c), #c, false)
#define EXPECT_FALSE(c)     MINI_CHECK(!(c), "!(" #c ")", false)
#define EXPECT_EQ(a, b)     MINI_CHECK((a) == (b), #a " == " #b, false)
#define EXPECT_NE(a, b)     MINI_CHECK((a) != (b), #a " != " #b, false)
#define EXPECT_GT(a, b)     MINI_CHECK((a) > (b), #a " > " #b, false)
#define EXPECT_GE(a, b)     MINI_CHECK((a) >= (b), #a " >= " #b, false)
#define EXPECT_LT(a, b)     MINI_CHECK((a) < (b), #a " < " #b, false)
#define EXPECT_LE(a, b)     MINI_CHECK((a) <= (b), #a " <= " #b, false)
#define EXPECT_NEAR(a, b, tol)                                                \
    MINI_CHECK(std::abs(static_cast<double>(a) - static_cast<double>(b)) <=   \
               static_cast<double>(tol), #a " ~= " #b, false)

#define ASSERT_TRUE(c)      MINI_CHECK((c), #c, true)
#define ASSERT_FALSE(c)     MINI_CHECK(!(c), "!(" #c ")", true)
#define ASSERT_EQ(a, b)     MINI_CHECK((a) == (b), #a " == " #b, true)
#define ASSERT_NEAR(a, b, tol)                                                \
    MINI_CHECK(std::abs(static_cast<double>(a) - static_cast<double>(b)) <=   \
               static_cast<double>(tol), #a " ~= " #b, true)

#ifdef MINI_GTEST_MAIN
int main() {
    int passed = 0;
    int failed = 0;
    for (const auto& t : ::mini_gtest::registry()) {
        ::mini_gtest::currentFailures() = 0;
        try {
            t.fn();
        } catch (const ::mini_gtest::FatalFailure&) {
        } catch (const std::exception& e) {
            std::cerr << "  [EXCEPTION] " << t.name << ": " << e.what() << "\n";
            ::mini_gtest::currentFailures()++;
        }
        if (::mini_gtest::currentFailures() == 0) {
            std::cout << "[  PASS  ] " << t.name << "\n";
            passed++;
        } else {
            std::cout << "[  FAIL  ] " << t.name << "\n";
            failed++;
        }
    }
    std::cout << "Summary: " << passed << " passed, " << failed << " failed.\n";
    return failed == 0 ? 0 : 1;
}
#endif
