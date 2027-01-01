"""Private Splash build edits, checked against pinned source. Keep the stock path."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERT = "runtime/model/ExpertStore.cpp"
SELECTOR = "runtime/ops/DraftSelector.cpp"
METAL = "runtime/metal/kernels/decode/sampling.metal"
HEADER = "runtime/model/MosaicAdmission.hpp"
STATUS = "runtime/engine/Status.cpp"


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"Unexpected upstream source near {old!r}")
    return src.replace(old, new)


def edit_experts(src):
    src = replace(src, "  std::vector<uint64_t> routedIn;", """  std::vector<uint64_t> routedIn;
  std::array<MosaicReadAhead, 40> mosaicReadAhead;
  bool adaptive() const {
    return mosaicFast() && blocks.size() == mosaicReadAhead.size() && shape.experts == MosaicAdmission::experts;
  }""")
    src = replace(src, "  uint32_t guest = 0;", """  const bool prioritize = guests && chunk && adaptive() && !pending.empty();
  MosaicAdmission::Guests transient{};
  if (prioritize) {
    MosaicCounters::prioritized.fetch_add(1, std::memory_order_relaxed);
    MosaicAdmission::Counts counts{};
    for (const auto tiles : parts)
      for (const auto &tile : tiles)
        if (tile.expert < shape.experts) counts[tile.expert] += tile.rows;
    transient = MosaicAdmission::guests(pending, counts, block.resident, share, size.recycling.freeSlots(), guests);
  }
  uint32_t guest = 0;""")
    src = replace(src, "if (guest < guests && (block.resident >= share || !size.recycling.freeSlots()))",
                  """if (prioritize ? transient[expert] :
                     (guest < guests && (block.resident >= share || !size.recycling.freeSlots())))""")
    src = replace(src, "  std::ranges::stable_sort(predictionOrder, std::ranges::greater{},\n                           [&](uint32_t expert) { return predictionSum[expert]; });",
                  """  if (routed.lanes && adaptive()) {
    // A decode step reads at most one absent expert. Preserve first-on-tie order.
    const uint32_t best = MosaicAdmission::firstMissing(predictionOrder, predictionSum, blocks[index].slot, kNoSlot);
    for (const uint32_t expert : predictionOrder) predictionSum[expert] = -1;
    predictionOrder.clear();
    if (best != kNoSlot) predictionOrder.push_back(best);
    return predictionOrder;
  }
  std::ranges::stable_sort(predictionOrder, std::ranges::greater{},
                           [&](uint32_t expert) { return predictionSum[expert]; });""")
    src = replace(src, "    metal::MetalBuffer laneRows;", """    metal::MetalBuffer laneRows;
    bool skipAhead = false;""")
    src = replace(src, "  if (parts.size() == 1 && rows <= predictingRows(shape) && impl.nextStreams(block)) {",
                  """  const bool pause = use == LoadUse::Decode && impl.adaptive() && impl.nextStreams(block) &&
                     parts.size() == 1 && rows <= predictingRows(shape) && impl.mosaicReadAhead[block + 1].paused();
  if (pause) MosaicCounters::paused.fetch_add(1, std::memory_order_relaxed);
  routed.skipAhead = pause;
  if (!pause && parts.size() == 1 && rows <= predictingRows(shape) && impl.nextStreams(block)) {""")
    src = replace(src, "  predictionOrder.clear();\n  if (!routed.rows) {",
                  """  predictionOrder.clear();
  if (routed.skipAhead) return {};
  if (!routed.rows) {""")
    src = replace(src, "    stage(index, roundPlaces(size, rows), room, use, loadUse == LoadUse::Decode && cycleLoad(rows));",
                  """    const uint64_t before = use.prefetched;
    stage(index, roundPlaces(size, rows), room, use, loadUse == LoadUse::Decode && cycleLoad(rows));
    if (adaptive() && !round && index && rounds == 1 && loadUse == LoadUse::Decode)
      mosaicReadAhead[index].observe(use.prefetched != before);
    if (adaptive() && !round && loadUse == LoadUse::Prefill)
      mosaicReadAhead[index].reset();""")
    return '// Modified by MosaicVM for IQ1 streaming.\n#include "model/MosaicAdmission.hpp"\n' + src


def edit_decode(src):
    src = replace(src, "    std::optional<Chances> chances;", """    std::optional<Chances> chances;
    MosaicWidth mosaicWidth;""")
    src = replace(src, "      keepChances(entry, lane, laneResult.forcedChain);",
                  """      keepChances(entry, lane, laneResult.forcedChain);
      if (step.lanes == 1) {
        MosaicCounters::scheduled.fetch_add(step.rows, std::memory_order_relaxed);
        MosaicCounters::laid.fetch_add(laneResult.rows.rows, std::memory_order_relaxed);
      }
      if (step.lanes == 1 && costLine && planned && !constrained && !laneResult.forcedChain)
        entry.mosaicWidth.observe(laneResult.rows.rows, step.rows);""")
    src = replace(src, "  const ops::StepRows step = mosaicSerial ? StepCosts::forced(width, width, std::nullopt) : choice.step;",
                  """  ops::StepRows step = mosaicSerial ? StepCosts::forced(width, width, std::nullopt) : choice.step;
  static const bool trim = std::getenv("MOSAIC_IQ1_TRIM") != nullptr;
  if (trim && !mosaicSerial && width == 1 && impl_->costLine && !impl_->forcedStep &&
      !constrained && !proposals[0].forced && choice.floor > 0.0F) {
    const auto predicted = std::ranges::count_if(curves[0], [&](float p) { return p >= choice.floor; });
    const uint32_t rows = requests[0]->mosaicWidth.rows(step.rows, 1 + uint32_t(predicted), choice.floor);
    if (rows < step.rows) {
      MosaicCounters::trimmed.fetch_add(step.rows - rows, std::memory_order_relaxed);
      step = StepCosts::forced(width, rows, std::nullopt);
    }
  }""")
    return '#include "model/MosaicAdmission.hpp"\n' + src


def install(root, cpp):
    # bootstrap authenticates both the source archive and original Runtime.cpp.
    (root / HEADER).write_bytes((HERE / "MosaicAdmission.hpp").read_bytes())
    (root / cpp).write_text(edit_decode((root / cpp).read_text()))
    (root / EXPERT).write_text(edit_experts((root / EXPERT).read_text()))
    status = replace((root / STATUS).read_text(), '    w.key("model_timing");', '''    w.object("mosaic", [&] {
      using Counts = model::MosaicCounters;
      w.field("scheduled_rows", Counts::scheduled.load(std::memory_order_relaxed))
          .field("laid_rows", Counts::laid.load(std::memory_order_relaxed))
          .field("trimmed_rows", Counts::trimmed.load(std::memory_order_relaxed))
          .field("paused_predictions", Counts::paused.load(std::memory_order_relaxed))
          .field("prioritized_loads", Counts::prioritized.load(std::memory_order_relaxed));
    });
    w.key("model_timing");''')
    (root / STATUS).write_text('// Modified by MosaicVM for benchmark counters.\n#include "model/MosaicAdmission.hpp"\n' + status)
    code = (root / SELECTOR).read_text()
    code = replace(code, '  graph.add("draft_verify_rows",', '''  static const bool single = std::getenv("MOSAIC_IQ1_FAST") != nullptr;
  graph.add(single && step.lanes == 1 ? "mosaic_verify_one" : "draft_verify_rows",''')
    (root / SELECTOR).write_text("// Modified by MosaicVM for single-lane verification.\n#include <cstdlib>\n" + code)
    original = (root / METAL).read_text()
    start = original.index("kernel void draft_verify_rows(")
    signature = original[start:original.index("{", start) + 1]
    kernel = signature.replace("draft_verify_rows", "mosaic_verify_one")
    (root / METAL).write_text(original + "\n// Modified by MosaicVM.\n" + kernel + "\n" +
                              (HERE / "single_lane.metal.inc").read_text())
