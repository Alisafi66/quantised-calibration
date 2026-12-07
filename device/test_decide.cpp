// Host check for the decision arithmetic timed on the device.
//
// Build and run:
//   c++ -std=c++17 -O2 -o /tmp/test_decide device/test_decide.cpp && /tmp/test_decide
#include <cmath>
#include <cstdio>
#include <vector>

#include "decide.h"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) { printf("  FAIL %s\n", what); ++failures; }
  else printf("  ok   %s\n", what);
}

std::vector<float> softmax(std::vector<float> z, double t = 1.0) {
  for (auto& v : z) v = static_cast<float>(v / t);
  float peak = z[0];
  for (float v : z) peak = std::max(peak, v);
  double total = 0.0;
  for (auto& v : z) { v = static_cast<float>(std::exp(v - peak)); total += v; }
  for (auto& v : z) v = static_cast<float>(v / total);
  return z;
}

}  // namespace

int main() {
  using qcal::decide;
  using qcal::Remedy;

  {
    std::vector<float> z{1.0f, 3.0f, 0.5f, -1.0f};
    const double got = decide(z.data(), z.size(), Remedy::kNone, 1.37, 0.9);
    check(got == 1.0, "argmax picks the largest logit");
    const auto want = softmax({1.0f, 3.0f, 0.5f, -1.0f});
    double worst = 0.0;
    double total = 0.0;
    for (float v : z) total += v;
    for (size_t i = 0; i < z.size(); ++i)
      worst = std::max(worst, std::abs(z[i] / total - want[i]));
    check(worst < 1e-6, "the exponentials normalise to the softmax");
  }

  {
    // Temperature cannot change which class is largest, only how peaked the
    // distribution is. That is the property the thesis relies on.
    std::vector<float> hot{2.0f, 1.0f, 0.0f, -0.5f};
    std::vector<float> cold = hot;
    const double a = decide(hot.data(), hot.size(), Remedy::kNone, 1.0, 0.9);
    const double b = decide(cold.data(), cold.size(), Remedy::kTemperature, 2.5, 0.9);
    check(a == b, "temperature leaves the predicted class unchanged");
    double hot_total = 0.0, cold_total = 0.0;
    for (float v : hot) hot_total += v;
    for (float v : cold) cold_total += v;
    check(cold[0] / cold_total < hot[0] / hot_total,
          "a temperature above one softens the top probability");
  }

  {
    // A confident vector resolves to one label; a flat one admits several.
    std::vector<float> sharp{8.0f, 0.0f, 0.0f, 0.0f};
    check(decide(sharp.data(), sharp.size(), Remedy::kConformal, 1.0, 0.9) == 1.0,
          "a confident row gives a singleton set at qhat 0.9");
    std::vector<float> flat{0.0f, 0.0f, 0.0f, 0.0f};
    check(decide(flat.data(), flat.size(), Remedy::kConformal, 1.0, 0.9) == 4.0,
          "a uniform row admits every label at qhat 0.9");
    std::vector<float> flat2{0.0f, 0.0f, 0.0f, 0.0f};
    check(decide(flat2.data(), flat2.size(), Remedy::kConformal, 1.0, 0.5) == 0.0,
          "a stricter qhat can admit no label at all");
  }

  {
    std::vector<float> big(4, 1000.0f);
    const double got = decide(big.data(), big.size(), Remedy::kNone, 1.0, 0.9);
    check(got == 0.0 && std::isfinite(big[0]),
          "subtracting the peak keeps large logits finite");
  }

  printf(failures ? "\n%d failure(s)\n" : "\nall checks passed\n", failures);
  return failures ? 1 : 0;
}
