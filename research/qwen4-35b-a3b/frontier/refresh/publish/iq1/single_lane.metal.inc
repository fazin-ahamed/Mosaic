// MosaicVM single-lane specialization. The original kernel ranks by score
// across lanes only to decide each lane's length. For one lane that length
// is just the qualifying count plus the anchor, clipped to the step.
// Exactly 16 threads, one SIMD group. All shuffles run uniformly.
  static_assert(SPLASH_TARGET_VERIFY_ROWS == 16u, "single-lane geometry");
  const bool proposal = index > 0 && index < sizes[0];
  const uint qualified = proposal && scores[index].y >= params.floor ? 1u : 0u;
  const uint length = min(min(params.rows, params.lane_cap), 1u + simd_sum(qualified));
  const bool live = index < length;
  const uint path = live ? trees[index].ancestors : 0u;
  uint place = 0;
  for (uint i = 0; i < length; ++i) {
    const uint other = simd_shuffle(path, ushort(i));
    if (live && !(other & (1u << index))) {
      // An ancestor precedes its descendant. For siblings the first different
      // path bit belongs to the earlier branch in generation order.
      const uint first = (path ^ other) & (0u - (path ^ other));
      place += uint((path & (1u << i)) != 0u || (other & first) != 0u);
    }
  }
  uint ancestors = 0;
  for (uint i = 0; i < length; ++i) {
    const uint at = simd_shuffle(place, ushort(i));
    ancestors |= ((path >> i) & 1u) << at;
  }
  const uint parent = live && index ? uint(trees[index].parent) : 0u;
  const uint up = simd_shuffle(place, ushort(parent));
  if (live) {
    tokens[place] = tree_tokens[index];
    tree[place] = {ancestors, ushort(index ? up : SPLASH_TREE_ROOT), ushort(popcount(path) - 1u)};
    if (index == 0) lane_rows[0] = {0u, length};
  } else if (index < params.rows) {
    tokens[index] = tree_tokens[0];
    tree[index] = {0u, ushort(SPLASH_TREE_ROOT), ushort(0)};
  }
}
