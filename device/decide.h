// The decision a deployed classifier makes after inference, and the two
// remedies measured against it.
//
// Kept apart from bench.cpp so that it can be compiled and checked on the host
// without the ONNX Runtime headers. A benchmark that timed the wrong
// arithmetic would report a plausible cost for an operation nobody performs.
#ifndef QCAL_DEVICE_DECIDE_H_
#define QCAL_DEVICE_DECIDE_H_

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace qcal {

enum class Remedy { kNone, kTemperature, kConformal };

inline const char* remedy_name(Remedy r) {
  switch (r) {
    case Remedy::kTemperature: return "temperature";
    case Remedy::kConformal: return "conformal";
    default: return "none";
  }
}

// Softmax, then the decision, applied in place to one row of logits.
//
// Temperature scaling divides each logit by a single fitted scalar before the
// softmax. Split conformal prediction with the LAC score admits every label
// whose probability is at least 1 - qhat. The values of the temperature and
// the quantile change what is decided, never how much arithmetic it takes, so
// the cost measured here does not depend on them.
//
// Returns the predicted class, or the size of the prediction set under the
// conformal remedy, so that the caller can keep the result and stop the
// optimiser removing the work as dead code.
inline double decide(float* logits, std::size_t classes, Remedy remedy,
                     double temperature, double qhat) {
  if (classes == 0) return 0.0;

  if (remedy == Remedy::kTemperature)
    for (std::size_t c = 0; c < classes; ++c)
      logits[c] = static_cast<float>(logits[c] / temperature);

  float peak = logits[0];
  for (std::size_t c = 1; c < classes; ++c) peak = std::max(peak, logits[c]);
  double total = 0.0;
  for (std::size_t c = 0; c < classes; ++c) {
    logits[c] = static_cast<float>(std::exp(logits[c] - peak));
    total += logits[c];
  }

  if (remedy == Remedy::kConformal) {
    // Comparing against (1 - qhat) * total avoids dividing every class by the
    // normaliser, which is the same test on both sides of the inequality.
    const double cut = (1.0 - qhat) * total;
    double size = 0.0;
    for (std::size_t c = 0; c < classes; ++c)
      size += (static_cast<double>(logits[c]) >= cut) ? 1.0 : 0.0;
    return size;
  }

  std::size_t best = 0;
  for (std::size_t c = 1; c < classes; ++c)
    if (logits[c] > logits[best]) best = c;
  return static_cast<double>(best);
}

}  // namespace qcal

#endif  // QCAL_DEVICE_DECIDE_H_
