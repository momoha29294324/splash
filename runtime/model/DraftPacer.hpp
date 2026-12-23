#pragma once

// How many of a draft's rows are worth verifying, learned while decoding. A
// verified row of a model with streamed experts costs a good part of a pass,
// as its experts are read too, and how much depends on the Mac. So the pacer
// measures what a pass and a row take, and how often rows of each confidence
// are accepted, and keeps a row when the tokens it should bring outweigh those
// the same time brings otherwise.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>

namespace splash::model {

// One drafted token: its probability in the draft's distribution and that of
// the likeliest token there.
struct NemoDraftRow final {
  uint32_t token = 0;
  float probability = 0.0f;
  float top = 0.0f;
};

class DraftPacer final {
public:
  // Rows to verify of a draft, whose confidences it remembers for noteResult.
  // It may look at a row's distribution but never at the token drawn from it:
  // leaving a row out because of its draw would hand its chance to other
  // tokens, and the text would no longer follow the target's distribution.
  uint32_t keep(std::span<const NemoDraftRow> rows) {
    double reach = 1.0, worth = 0.0;
    uint32_t kept = 0;
    static const bool log = std::getenv("NANO_LOG_DRAFT") != nullptr;
    if (log) {
      std::copy_n(rows.begin(), std::min(rows.size(), seen_.size()), seen_.begin());
      for (; kept < rows.size() && kept < last_.size(); ++kept) last_[kept] = bin(rows[kept]);
      return kept;
    }
    // Now and then a row is verified whatever its chance, so that a bin left
    // out is measured again.
    const uint32_t least = ++kept_ % 24u == 0u ? 1u : 0u;
    for (; kept < rows.size() && kept < last_.size(); ++kept) {
      last_[kept] = bin(rows[kept]);
      reach *= accept_[last_[kept]].rate();
      if (kept >= least && reach < rate() * rowMs()) break;
      worth += reach - rate() * rowMs();
    }
    // What the draft is expected to bring, which varies far less than what it
    // brings.
    gain_ += 0.03 * (worth - gain_);
    return kept;
  }
  // Whether to draft at all: after passes whose drafts did not pay for
  // themselves, only one in a few does.
  bool drafts() {
    if (gain_ >= rate() * draftMs()) return true;
    if (++skipped_ < 8u) return false;
    skipped_ = 0;
    return true;
  }
  void noteResult(uint32_t verified, uint32_t accepted, bool stopped) {
    if (std::getenv("NANO_LOG_DRAFT"))
      for (uint32_t j = 0; j < std::min(verified, accepted + (stopped ? 0u : 1u)); ++j)
        std::fprintf(stderr, "DRAFT %u %.4f %.4f %d\n", j, double(seen_[j].top), double(seen_[j].probability), int(j < accepted));
    for (uint32_t j = 0; j < std::min(verified, accepted + (stopped ? 0u : 1u)); ++j) accept_[last_[j]].note(j < accepted);
  }
  // Rows to verify of a copy of the text's own tokens after a match of
  // `length` of them, at most `fit`; 0 where the draft should bring more. The
  // match lies in the past text, so choosing on it biases nothing.
  uint32_t copies(uint32_t length, uint32_t fit) {
    const auto &rates = copied_[lengthBin(length)];
    double reach = 1.0, worth = 0.0;
    uint32_t kept = 0;
    for (; kept < fit; ++kept) {
      reach *= rates[depthBin(kept)].rate();
      if (reach < rate() * rowMs()) break;
      worth += reach - rate() * rowMs();
    }
    if (kept && worth > std::max(0.0, gain_ - rate() * draftMs())) return kept;
    return ++refused_ % 16u == 0u ? std::min(fit, 2u) : 0u;
  }
  void noteCopy(uint32_t length, uint32_t verified, uint32_t accepted, bool stopped) {
    auto &rates = copied_[lengthBin(length)];
    for (uint32_t j = 0; j < std::min(verified, accepted + (stopped ? 0u : 1u)); ++j) rates[depthBin(j)].note(j < accepted);
  }
  // The time from one decode step to the next, which verified `rows` drafted
  // tokens (`drafted`: after a draft) and brought `tokens`.
  void noteStep(double ms, bool drafted, uint32_t rows, uint32_t tokens) {
    if (ms <= 0.0 || ms > 4.0 * (base_ + 7.0 * rowMs())) return;
    if (static const bool show = std::getenv("NANO_SHOW_PACER") != nullptr; show && ++shown_ % 150u == 0u) {
      std::fprintf(stderr, "PACER ligne %.1f ms, avec brouillon %.1f, sans %.1f, %.4f tok/ms, gain %.2f, seuil %.2f :", slope_, base_, plain_, rate(), gain_, rate() * rowMs());
      for (const auto &t : accept_) std::fprintf(stderr, " %.2f", t.rate());
      std::fprintf(stderr, "\n");
    }
    tokens_ = 0.98 * tokens_ + tokens;
    ms_ = 0.98 * ms_ + ms;
    if (!drafted && !rows) {
      plain_ += 0.05 * (ms - plain_);
      return;
    }
    if (!drafted) return;
    constexpr double keepOld = 0.985;
    const double x = rows;
    n_ = keepOld * n_ + 1.0;
    x_ = keepOld * x_ + x;
    y_ = keepOld * y_ + ms;
    xx_ = keepOld * xx_ + x * x;
    xy_ = keepOld * xy_ + x * ms;
    const double spread = n_ * xx_ - x_ * x_;
    if (spread > 0.05 * n_ * n_) slope_ = std::clamp((n_ * xy_ - x_ * y_) / spread, 2.0, 40.0);
    base_ = std::max(5.0, (y_ - slope_ * x_) / n_);
  }
  double rowMs() const { return slope_; }
  double draftMs() const { return std::clamp(base_ - plain_, 3.0, 25.0); }
  double baseMs() const { return base_; }
  // Tokens a millisecond, of all the recent steps together.
  double rate() const { return tokens_ / ms_; }

private:
  struct Tally final {
    double accepted = 0.0, tried = 0.0;
    double rate() const { return accepted / tried; }
    void note(bool ok) {
      accepted = 0.995 * accepted + (ok ? 1.0 : 0.0);
      tried = 0.995 * tried + 1.0;
    }
  };
  static constexpr uint32_t kBins = 20;
  static uint32_t bin(const NemoDraftRow &r) {
    return std::min<uint32_t>(kBins - 1u, static_cast<uint32_t>(std::max(0.0f, r.top) * kBins));
  }
  static std::array<Tally, kBins> prior() {
    std::array<Tally, kBins> t{};
    for (uint32_t b = 0; b < kBins; ++b) {
      const double top = (b + 0.5) / kBins;
      t[b] = {6.0 * (0.2 + 0.75 * top), 6.0};
    }
    return t;
  }
  // Copies by the length of their match, then by depth.
  static constexpr uint32_t kLengths = 5, kDepths = 3;
  static uint32_t lengthBin(uint32_t n) { return n < 8u ? 0u : n < 12u ? 1u : n < 20u ? 2u : n < 40u ? 3u : 4u; }
  static uint32_t depthBin(uint32_t d) { return d == 0u ? 0u : d < 3u ? 1u : 2u; }
  static std::array<std::array<Tally, kDepths>, kLengths> priorCopies() {
    constexpr double at[kLengths] = {0.55, 0.65, 0.75, 0.85, 0.93};
    std::array<std::array<Tally, kDepths>, kLengths> t{};
    for (uint32_t l = 0; l < kLengths; ++l)
      for (auto &tally : t[l]) tally = {6.0 * at[l], 6.0};
    return t;
  }
  std::array<Tally, kBins> accept_ = prior();
  std::array<std::array<Tally, kDepths>, kLengths> copied_ = priorCopies();
  std::array<uint32_t, 8> last_{};
  std::array<NemoDraftRow, 8> seen_{};
  double slope_ = 12.0, base_ = 50.0, plain_ = 42.0;
  double tokens_ = 30.0, ms_ = 1200.0;
  double gain_ = 0.6;   // tokens a draft brought beyond its rows' time
  double n_ = 8.0, x_ = 12.0, y_ = 8.0 * 50.0 + 12.0 * 12.0, xx_ = 28.0, xy_ = 12.0 * 50.0 + 28.0 * 12.0;
  uint32_t skipped_ = 0, kept_ = 0, shown_ = 0, refused_ = 0;
};

} // namespace splash::model
