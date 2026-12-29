// SPDX-License-Identifier: Apache-2.0
// Included inside namespace continuous after project(), transformer() and greedy().
#pragma once

static_assert(B == asr_layout::requests);
constexpr int VERIFY_ROWS = asr_layout::verifyRows;
constexpr int DRAFT_STRIDE = asr_layout::draftStride;  // Distinct cache lines for successive device-produced IDs.

// Keep the normalized target states in request-owned storage. Rejected positions
// may be written, but a subsequent round begins at the first unverified position
// and overwrites that suffix. The proposal reads only the accepted prefix.
__aicore__ inline void save_hidden(Ptr x, Ptr compact, __gm__ int64_t *history,
                                   __gm__ int *starts, __gm__ int *positions,
                                   const int *p, int fresh, int batch, int core) {
    auto buf = ub<Elem16>(0);
    int lane = core;
    for (int i = 0; i < batch; ++i) {
        int first = starts[i], last = starts[i + 1];
        int pos = i < fresh ? 0 : positions[first];
        int count = i < fresh ? p[i + 1] - p[i] : last - first;
        int src = i < fresh ? p[i] : p[fresh] + first - starts[fresh];
        Ptr dst = reinterpret_cast<Ptr>(history[i]);
        for (int j = lane; j < count; j += 40) {
            DataCopy(buf, gm(x + (src + j) * 2048), 2048);
            signal<HardEvent::MTE2_MTE3>();
            DataCopy(gm(dst + (pos + j) * 2048), buf, 2048);
            // The target logits for each draft come from the preceding
            // hidden state. Include the bonus after the last candidate.
            int skip = count - (last - first);
            if (fresh && j >= skip) {
                int row = first + j - skip;
                DataCopy(gm(compact + row * 2048), buf, 2048);
            }
            PipeBarrier<PIPE_ALL>();
        }
        lane = (lane + 280 - count) % 40;
    }
}

__aicore__ inline void draft_layer(Ptr w, Ptr norms, Ptr rope, Ptr tmp,
                                   const int *offsets, int batch, int core, bool last) {
    Ptr res = tmp, x = tmp + 40 * M, dx = tmp + 80 * M, ctx = tmp + 120 * M;
    Ptr qkv = tmp + 160 * M, gu = tmp + 240 * M, ffn = tmp + 480 * M;
    int rows = offsets[batch];
    // FFN scratch is free until attention has consumed this layer's temporary KV.
    PageTable pages{nullptr, nullptr, nullptr, 0, 256, ffn};
    project(qkv, w, res, rows, 2048, 4096, core);
    if ASCEND_IS_AIV
        prompt_norm<false>(res, res, norms + 4096, x, rows, core);
    SyncAll<false>();
    project(x, w + 8 * M, qkv, rows, 4096, 2048, core);
    attention<true>(qkv, ctx, tmp + 600 * M, offsets, batch, core, pages, 0, norms + 8192, rope);
    // Only the last anchor is consumed after the final prediction head.
    // Earlier heads still propagate their complete causal history.
    if (last) {
        Ptr tails = tmp + 720 * M;
        if ASCEND_IS_AIV {
            auto u = ub<Elem16>(0), v = ub<Elem16>(4096);
            for (int i = core; i < batch; i += 40) {
                int off = (offsets[i + 1] - 1) * 2048;
                DataCopy(u, gm(ctx + off), 2048);
                DataCopy(v, gm(res + off), 2048);
                signal<HardEvent::MTE2_MTE3>();
                DataCopy(gm(qkv + i * 2048), u, 2048);
                DataCopy(gm(tails + i * 2048), v, 2048);
                PipeBarrier<PIPE_ALL>();
            }
        }
        SyncAll<false>();
        ctx = qkv;
        res = tails;
        rows = batch;
    }
    project(ctx, w + 16 * M, dx, rows, 2048, 2048, core);
    if ASCEND_IS_AIV
        prompt_norm<true>(dx, res, norms + 6144, x, rows, core);
    SyncAll<false>();
    project(x, w + 20 * M, gu, rows, 12288, 2048, core);
    if ASCEND_IS_AIV
        prompt_swiglu(gu, ffn, rows, core);
    SyncAll<false>();
    project(ffn, w + 44 * M, dx, rows, 2048, 6144, core);
    if ASCEND_IS_AIV
        prompt_norm<true, false>(dx, res, norms + 8448, x, rows, core);
    SyncAll<false>();
}

// Shift the original token IDs (including audio placeholders), never the audio
// vectors. z_0 is the target's normalized output, z_d the previous draft block.
__aicore__ inline void propose(Ptr embed, Ptr w, Ptr norms, Ptr head, __gm__ int *lookup,
                              Ptr rope, Ptr tmp, __gm__ int *spec, __gm__ int *out,
                              const int *p, int fresh, int batch, int core) {
    auto positions = spec + 8 + VERIFY_ROWS, tokens = positions + VERIFY_ROWS;
    auto starts = tokens + VERIFY_ROWS;
    auto history = reinterpret_cast<__gm__ int64_t *>(spec + asr_layout::history);
    auto ids = spec + asr_layout::ids;
    const int depth = spec[1], window = spec[2], vocab = spec[3];
    int offsets[B + 1], lengths[B], active[B], prev[B];
    offsets[0] = 0;
    int live = 0;
    for (int i = 0; i < batch; ++i) {
        int first = starts[i], end = starts[i + 1];
        int row = first;
        while (row + 1 < end && out[row] != 151643 && out[row] != 151645 && out[row] == tokens[row + 1])
            ++row;
        int token = out[row];
        if (token == 151643 || token == 151645) continue;
        active[live] = i;
        // Only matched positions are visible to the MTP history, even if
        // the prefill wrote some rejected KV rows speculatively.
        int length = positions[row] + 1;
        lengths[i] = length;
        int available = length - spec[asr_layout::bases + i];
        offsets[live + 1] = offsets[live] + (available > window ? window : available);
        ++live;
    }
    if (!live) return;
    Ptr x = tmp + 40 * M, compact = tmp + 720 * M, logits = tmp + 80 * M;
    auto drafts = out + VERIFY_ROWS;
    for (int d = 0; d < depth; ++d) {
        if ASCEND_IS_AIV {
            int lane = core;
            for (int r = 0; r < live; ++r) {
                int i = active[r];
                int length = lengths[i], count = offsets[r + 1] - offsets[r];
                Ptr src = d == 0 ? reinterpret_cast<Ptr>(history[i]) + (length - count) * 2048
                                 : x + prev[r] * 2048;
                int last = starts[i] + length - 1 - positions[starts[i]];
                for (int j = lane; j < count; j += 40) {
                    int anchor = length - count + j;
                    int shifted = anchor + d + 1;
                    int t = shifted < length ? ids[i * asr_layout::context + shifted]
                          : shifted == length ? out[last] : drafts[(shifted - length - 1) * DRAFT_STRIDE + i];
                    Ptr dst = tmp + 160 * M + (offsets[r] + j) * 4096;
                    norm<2048, false>(src + j * 2048, nullptr, norms, dst);
                    PipeBarrier<PIPE_ALL>();
                    norm<2048, false>(embed + t * 2048, nullptr, norms + 2048, dst + 2048);
                    PipeBarrier<PIPE_ALL>();
                }
                lane = (lane + 280 - count) % 40;
            }
        }
        SyncAll<false>();
        bool lastHead = d + 1 == depth;
        draft_layer(w, norms, rope + (d + 1) * 256, tmp, offsets, live, core, lastHead);
        if (!lastHead && live > 1) {
            if ASCEND_IS_AIV {
                auto buf = ub<Elem16>(0);
                for (int i = core; i < live; i += 40) {
                    DataCopy(buf, gm(x + (offsets[i + 1] - 1) * 2048), 2048);
                    signal<HardEvent::MTE2_MTE3>();
                    DataCopy(gm(compact + i * 2048), buf, 2048);
                    PipeBarrier<PIPE_ALL>();
                }
            }
            SyncAll<false>();
        }
        Ptr input = lastHead ? x : (live == 1 ? x + (offsets[1] - 1) * 2048 : compact);
        project(input, head, logits, live, vocab, 2048, core);
        auto next = drafts + d * DRAFT_STRIDE;
        if ASCEND_IS_AIV
            greedy(logits, nullptr, next, tmp, live, core, vocab, lookup, active, batch);
        SyncAll<false>();
        if (d + 1 == depth) return;
        // Compact live requests for the next head. The preceding head's x
        // stays packed in its original order until fusion consumes it.
        int keep = 0, start = 0;
        for (int r = 0; r < live; ++r) {
            int end = offsets[r + 1];
            int i = active[r];
            if (next[i] != 151643 && next[i] != 151645) {
                prev[keep] = start;
                active[keep] = i;
                offsets[keep + 1] = offsets[keep] + end - start;
                ++keep;
            }
            start = end;
        }
        live = keep;
        if (!live) return;
        w += 56 * M;
        norms += 10496;
    }
}
