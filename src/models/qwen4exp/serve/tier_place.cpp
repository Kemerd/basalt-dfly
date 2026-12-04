// src/models/qwen4exp/serve/tier_place.cpp - the expert index: a request's routing (route=, keep=), its placement (PLACE) and
// its start checks.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"
#include "basalt/core/expert_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <sstream>

namespace basalt::models::qwen4exp::serve {

// --expert-index: the per-request counts and the directory, on the adaptive tier of one card (a placement's
// steps are its rounds)
int QfnEngine::init_index() {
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
void QfnEngine::place_command(const std::string& cmd, const std::function<bool()>& give_way, std::string& e) {
    const auto t0 = Clock::now();
    if (drive.d.tally.empty()) {
        e = "PLACE: start the engine with --expert-index";
        return;
    }
    index_give_back();   // the plan below reads the routing counts a request that ended early may still hold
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
    // the steps begin: a STOP from here on is this placement's (the server drops one sent before the command)
    std::printf("PLACING %s planned=%zu\n", name.c_str(), plan.swaps.size());
    std::fflush(stdout);
    const int64_t swapped0 = xq_swapped, noplace0 = xq_noplace;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    uint64_t bytes = 0;
    int64_t steps = 0;
    bool stopped = false;
    std::vector<std::pair<int32_t, int32_t>> moved, evicted;
    for (size_t at = 0; at < plan.swaps.size();) {
        if (give_way && give_way()) {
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

void QfnEngine::index_give_back() {
    if (!index_keep && usage_kept.size() == drive.d.usage.size()) drive.d.usage.swap(usage_kept);
    index_keep = true;
    index_route = false;
}

// --expert-index, before the request's prompt is read: its windows count from here; keep=0 keeps the routing counts to
// give back at its end
void QfnEngine::index_begin(bool route, bool keep) {
    index_give_back();   // a keep=0 request that ended before its index_end (an error)
    std::fill(drive.d.tally.begin(), drive.d.tally.end(), 0.0f);
    index_route = route;
    index_keep = keep;
    route_prompt.clear();
    tally_at_decode.clear();
    if (!keep) usage_kept = drive.d.usage;
    else place_prior.clear();   // this request's routing decides from here
}

// --expert-index, before DONE: route= writes the prompt's routing (the batched read's counts and the windows before
// the decode's first) and the decode's apart; keep=0 gives the routing counts back
void QfnEngine::index_end(const std::string& route, uint32_t flags) {
    index_give_back();
    if (route.empty() || drive.d.tally.empty()) return;
    const std::vector<float>& tally = drive.d.tally;
    const size_t n = tally.size();
    const std::vector<float>& before = tally_at_decode.size() == n ? tally_at_decode : tally;
    basalt::core::RouteVector v;
    v.flags = flags;
    v.parts.resize(2);
    v.parts[0].count.assign(n, 0.0f);
    v.parts[1].count.assign(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        v.parts[0].count[i] = (i < route_prompt.size() ? route_prompt[i] : 0.0f) + before[i];
        v.parts[1].count[i] = tally[i] - before[i];
    }
    // a part's rows: its busiest layer's routed entries over the router's picks per token
    const int64_t L = g.n_layers, E = g.n_expert;
    for (auto& part : v.parts) {
        double most = 0.0;
        for (int64_t l = 0; l < L; ++l) {
            double s = 0.0;
            for (int64_t x = 0; x < E; ++x) s += part.count[(size_t) (l * E + x)];
            most = std::max(most, s);
        }
        part.rows = (uint64_t) std::llround(most / (double) std::max<int64_t>(1, g.n_expert_used));
    }
    std::string e;
    const std::string path = (std::filesystem::path(o.expert_index) / (route + ".route")).string();
    if (!basalt::core::write_route_vector(path, L, E, v, e)) basalt::log::warn("basalt serve", "%s", e.c_str());
    route_prompt.clear();
    tally_at_decode.clear();
}

}  // namespace basalt::models::qwen4exp::serve
