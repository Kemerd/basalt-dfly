// src/program/serve/prompt_parts.hpp - where a prompt's read stops for a checkpoint, and what a draft's read keeps (header-only, no GPU).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// The last complete part of a stopped prompt. The session may have advanced past it, so its running state
/// must be mounted before its tokens can become a live conversation again.
template <class Checkpoint>
const Checkpoint* stopped_prompt_checkpoint(const std::vector<Checkpoint>& checks) {
    const Checkpoint* best = nullptr;
    for (const Checkpoint& c : checks)
        if (!c.ids.empty() && (best == nullptr || c.ids.size() > best->ids.size())) best = &c;
    return best;
}

/// The chain's root of a prompt read from token 0: its first turn boundary below `below` (the end of the system prompt,
/// with the tools), when at least `min_tokens` precede it; -1 for none.  A boundary whose role is `reply_role` opens
/// the model's own reply: that is the new turn's header (a prompt with no system turn), which no other chat shares, so
/// it is no root and the read is not cut there.  `reply_role` -1: the template's turn token opens no reply.
/// A turn token that also opens the reply opens every turn, so one at 1, after a token that opens the prompt (a BOS),
/// opens the first turn and is no boundary.  A turn token that opens the user turn only ends the system prompt there.
inline int64_t root_boundary(const std::vector<int64_t>& ids, int64_t below, int64_t turn_token, int64_t reply_role,
                             int64_t min_tokens) {
    if (turn_token < 0 || min_tokens <= 0) return -1;
    const int64_t from = reply_role >= 0 && ids.size() > 1 && ids[1] == turn_token ? 2 : 1;
    for (int64_t i = from; i < below && i < (int64_t) ids.size(); ++i)
        if (ids[(size_t) i] == turn_token) {
            const bool reply = reply_role >= 0 && i + 1 < (int64_t) ids.size() && ids[(size_t) i + 1] == reply_role;
            return i >= min_tokens && !reply ? i : -1;
        }
    return -1;
}

/// The tokens a draft (a message still being written) keeps for its read: all but the trailing ones of its last, possibly
/// unfinished word, which the finished message may spell with other tokens.  A token is held when its bytes reach past the
/// start of the whitespace run before that word (a space, tab or line break); with no whitespace past the first `floor`
/// tokens, every token past them is held.  `bytes` are the tokens' bytes in order, `lens[i]` token i's share of them; the
/// first `floor` tokens (the conversation before the message) are never held.
inline size_t draft_keep(std::string_view bytes, const std::vector<size_t>& lens, size_t floor) {
    floor = std::min(floor, lens.size());
    size_t floor_end = 0;
    for (size_t i = 0; i < floor; ++i) floor_end += lens[i];
    const auto space = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; };
    size_t cut = bytes.size();
    while (cut > floor_end && !space(bytes[cut - 1])) --cut;   // the last word
    while (cut > floor_end && space(bytes[cut - 1])) --cut;    // the whitespace before it
    size_t keep = 0, end = 0;
    while (keep < lens.size() && end + lens[keep] <= cut) end += lens[keep++];
    return std::max(keep, floor);
}

/// The checkpoints a batch slot keeps at admission, moved out of `checks`: the conversation's shortest (the system prompt,
/// which other requests may share) and longest (its next turn).  Includes a checkpoint whose length equals `live.size()`,
/// which is where `in_slot` admissions leave `live` when the turn checkpoint sits at `n - 1` before any decode step runs.
/// Moved, not copied: a checkpoint is the model's whole running state, and the admission waits for its copy.
template <class Checkpoint, class IdsEqual>
void select_slot_checkpoints(std::vector<Checkpoint>& checks, const std::vector<int32_t>& live, IdsEqual ids_equal,
                             std::vector<Checkpoint>& out) {
    size_t best = checks.size(), root = checks.size();
    for (size_t i = 0; i < checks.size(); ++i) {
        const Checkpoint& c = checks[i];
        if (!c.ids.empty() && c.ids.size() <= live.size() && ids_equal(c.ids.data(), c.ids.size(), live.data())) {
            if (best == checks.size() || c.ids.size() > checks[best].ids.size()) best = i;
            if (root == checks.size() || c.ids.size() < checks[root].ids.size()) root = i;
        }
    }
    if (best == checks.size()) return;
    if (root != best) out.push_back(std::move(checks[root]));
    out.push_back(std::move(checks[best]));
    checks.erase(checks.begin() + (std::ptrdiff_t) std::max(root, best));   // the later one first: the earlier stays put
    if (root != best) checks.erase(checks.begin() + (std::ptrdiff_t) std::min(root, best));
}

/// Moves an idle slot's checkpoints back into the solo chain without duplicating checkpoints already held there.
template <class Checkpoint, class IdsEqual>
void merge_slot_checkpoints(std::vector<Checkpoint>& src, std::vector<Checkpoint>& dst, IdsEqual ids_equal) {
    for (Checkpoint& c : src) {
        const bool have = std::any_of(dst.begin(), dst.end(), [&](const Checkpoint& k) {
            return k.ids.size() == c.ids.size() && k.imgs == c.imgs &&
                   ids_equal(k.ids.data(), k.ids.size(), c.ids.data());
        });
        if (!have) dst.push_back(std::move(c));
    }
    src.clear();
}

}  // namespace basalt::program::serve
