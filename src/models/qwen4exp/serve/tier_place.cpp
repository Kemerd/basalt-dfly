// src/models/qwen4exp/serve/tier_place.cpp - the expert index's placement (PLACE) and its start checks.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_state.hpp"
#include "basalt/core/expert_cache.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <sstream>

namespace basalt::models::qwen4exp::serve {

// --expert-index: the per-request counts and the directory, on the adaptive tier of one card (a placement's
// steps are its rounds)
int QfnRuntime::init_index() {
    if (o.expert_index.empty()) return 0;
    if (drive.d.usage.empty() || host_res.empty() || !adapt_fast || peer_excl || !xpeers.empty()) {
        basalt::log::error("basalt serve", "--expert-index needs the adaptive tier on the main card (--adapt-every "
                           "and --adapt-swaps above 0, an expert tier that does not hold every expert, no layer "
                           "split, at most one peer card and not an exclusive one)");
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(o.expert_index, ec);
    if (!std::filesystem::is_directory(o.expert_index, ec)) {
        basalt::log::error("basalt serve", "--expert-index: %s is not a directory that can be made",
                           o.expert_index.c_str());
        return 1;
    }
    drive.d.tally.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
    return 0;
}

// PLACE <name> [top=K] [max=N] [step=N] [hot=V]: <name>.want's top K experts of each layer, moved into the VRAM
// tier by the adaptive rounds' copies, N swaps a step; before each step a waiting line or a STOP ends the
// placement, with every step taken complete (the residency table is whole after each). A resident expert gives up
// its slot only while its routing count is under V, the least routed first. "PLACING <name> planned=N" opens the
// steps, as RESUME opens a request: a STOP sent before it is dropped
void QfnRuntime::place_command(const std::string& cmd, std::string& e) {
    const auto t0 = Clock::now();
    if (drive.d.tally.empty()) {
        e = "PLACE: start the engine with --expert-index";
        return;
    }
    std::istringstream in(cmd.size() > 5 ? cmd.substr(5) : std::string());
    std::string name;
    in >> name;
    if (!basalt::core::route_name_ok(name)) {
        e = "PLACE: a want file's name, 1 to 64 of A-Z a-z 0-9 _ -";
        return;
    }
    int64_t top = kPlaceTop, most = std::numeric_limits<int64_t>::max(), step = o.adapt_swaps;
    float hot = kPlaceHot;
    for (std::string kv; in >> kv;) {
        const size_t eq = kv.find('=');
        const std::string key = eq == std::string::npos ? kv : kv.substr(0, eq);
        const long long v = eq == std::string::npos ? -1 : std::atoll(kv.c_str() + eq + 1);
        if (key == "top") top = v;
        else if (key == "max") most = v;
        else if (key == "step") step = v;
        else if (key == "hot") hot = eq == std::string::npos ? -1.0f : std::strtof(kv.c_str() + eq + 1, nullptr);
        else { e = "PLACE: unknown setting " + kv; return; }
    }
    if (top < 1 || most < 0 || step < 1 || !(hot >= 0.0f)) {   // a count that is not a number fails the last test too
        e = "PLACE: top and step at least 1, max and hot at least 0";
        return;
    }
    basalt::core::RouteVector want;
    std::string rerr;
    const std::string path = (std::filesystem::path(o.expert_index) / (name + ".want")).string();
    if (!basalt::core::read_route_vector(path, g.n_layers, g.n_expert, want, rerr)) {
        e = "PLACE: " + rerr;
        return;
    }
    std::vector<float> w((size_t) (g.n_layers * g.n_expert), 0.0f);
    for (const auto& part : want.parts)
        for (size_t i = 0; i < w.size(); ++i) w[i] += part.count[i];
    stop_req.store(false);   // a STOP that came before the placement was for a request
    if (!settle_tiers("PLACE", e)) return;
    // the plan sees routing, not what earlier placements left: an older want's experts are victims like any other
    std::vector<float> seen = drive.d.usage;
    std::vector<int64_t> prior_at(seen.size(), -1);   // where a pair's count before any placement is kept
    for (size_t k = 0; k < place_prior.size(); ++k) {
        const size_t i = place_prior[k].first;
        if (i >= seen.size()) continue;
        seen[i] = place_prior[k].second;
        prior_at[i] = (int64_t) k;
    }
    const basalt::core::PlacePlan plan = basalt::core::place_swaps(g.n_layers, g.n_expert, w, host_res, seen,
                                                                   prof_rank, xq_across, top, hot, most);
    // the steps begin: a STOP from here on is this placement's (one before it was dropped above)
    std::printf("PLACING %s planned=%zu\n", name.c_str(), plan.swaps.size());
    std::fflush(stdout);
    const int64_t swapped0 = xq_swapped, noplace0 = xq_noplace;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    uint64_t bytes = 0;
    int64_t steps = 0;
    bool stopped = false;
    std::vector<std::pair<int32_t, int32_t>> moved, evicted;
    for (size_t at = 0; at < plan.swaps.size();) {
        if (halted() || input_waiting()) {
            stopped = true;
            break;
        }
        std::vector<Swap> part;
        for (const size_t end = std::min(plan.swaps.size(), at + (size_t) step); at < end; ++at) {
            const basalt::core::PlaceSwap& s = plan.swaps[at];
            part.push_back({s.gain, s.layer, s.in, s.out, s.lout});
        }
        if (!xq_round(&part, false)) {
            e = "PLACE: a step's eviction copies failed";
            return;
        }
        moved.clear();
        evicted.clear();
        for (const XSwap& x : xq) {
            bytes += (uint64_t) lay.blob_bytes(x.layer) + (x.xchg ? (uint64_t) lay.blob_bytes(x.lout) : 0);
            moved.emplace_back(x.layer, x.in);
            evicted.emplace_back(x.lout, x.out);
        }
        if (!xq_drain()) {
            e = "PLACE: a step's copies failed";
            return;
        }
        // a placed expert counts as routed lately until the next keep=1 request: a keep=0 read's rounds leave it in
        // its slot (a later placement plans with its count from before); that request's seed decays it like every
        // other count, so its own routing competes with it from its first round
        for (const auto& [l, x] : moved) {
            const size_t i = (size_t) l * (size_t) g.n_expert + (size_t) x;
            if (host_res[i] < 0) continue;
            if (prior_at[i] < 0) {
                prior_at[i] = (int64_t) place_prior.size();
                place_prior.emplace_back(i, drive.d.usage[i]);
            }
            drive.d.usage[i] = std::max(drive.d.usage[i], kPlaceHot);
        }
        // an earlier placement's expert sent back to RAM keeps only its own routing, or the rounds would fetch it
        for (const auto& [l, x] : evicted) {
            const size_t i = (size_t) l * (size_t) g.n_expert + (size_t) x;
            if (host_res[i] < 0 && prior_at[i] >= 0) drive.d.usage[i] = place_prior[(size_t) prior_at[i]].second;
        }
        ++steps;
        basalt::core::progress_beat();
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const long long n_moved = (long long) (xq_swapped - swapped0), n_noplace = (long long) (xq_noplace - noplace0);
    basalt::log::info("basalt serve", "placed %s: %lld of %lld wanted experts resident before, %lld moved in %lld "
                      "steps (%.1f MB) in %.1f ms%s", name.c_str(), (long long) plan.kept, (long long) plan.wanted,
                      n_moved, (long long) steps, (double) bytes / 1e6, ms, stopped ? " (stopped)" : "");
    std::printf("PLACE %s wanted=%lld kept=%lld planned=%zu moved=%lld noplace=%lld steps=%lld bytes=%llu ms=%.1f "
                "stopped=%d\n", name.c_str(), (long long) plan.wanted, (long long) plan.kept, plan.swaps.size(), n_moved,
                n_noplace, (long long) steps, (unsigned long long) bytes, ms, stopped ? 1 : 0);
}

}  // namespace basalt::models::qwen4exp::serve
