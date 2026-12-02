// --expert-index's route files (write_route_vector / read_route_vector: the round trip, every refusal) and a
// placement's swaps (place_swaps: the wanted set, the victims' order, the hot bar, across or per layer, the cap).
// CPU only: no device is touched.
#include "basalt/core/expert_cache.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

std::vector<uint8_t> slurp(const std::string& path) {
    std::vector<uint8_t> b;
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        for (int c; (c = std::fgetc(f)) != EOF;) b.push_back((uint8_t) c);
        std::fclose(f);
    }
    return b;
}

void spill(const std::string& path, const std::vector<uint8_t>& b) {
    if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(b.data(), 1, b.size(), f);
        std::fclose(f);
    }
}
}  // namespace

int main() {
    using basalt::core::RouteVector;
    const int64_t L = 3, E = 8;   // 24 pairs, index = layer * 8 + expert
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "route_vector_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "7.route").string();
    std::string err;

    // ---- the round trip: two parts, sparse, flags kept
    RouteVector v;
    v.flags = RouteVector::kMixed | RouteVector::kStopped;
    v.parts.resize(2);
    v.parts[0].rows = 12;
    v.parts[0].count.assign(24, 0.0f);
    v.parts[0].count[0] = 3.0f;
    v.parts[0].count[23] = 1.5f;
    v.parts[1].rows = 40;
    v.parts[1].count.assign(24, 0.0f);
    v.parts[1].count[9] = 40.0f;
    check(basalt::core::write_route_vector(path, L, E, v, err), "written");
    check(!std::filesystem::exists(path + ".tmp"), "no temporary file left");
    // the bytes: the header, then each part's rows, nonzero count and (index, count) pairs
    std::vector<uint8_t> want;
    auto u32 = [&](uint32_t x) { for (int b = 0; b < 4; ++b) want.push_back((uint8_t) (x >> (8 * b))); };
    auto u64 = [&](uint64_t x) { for (int b = 0; b < 8; ++b) want.push_back((uint8_t) (x >> (8 * b))); };
    auto f32 = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); u32(u); };
    want.push_back('B'); want.push_back('R'); want.push_back('T'); want.push_back('E');
    for (uint32_t x : {1u, 3u, 8u, 5u, 2u}) u32(x);
    u64(12); u32(2); u32(0); f32(3.0f); u32(23); f32(1.5f);
    u64(40); u32(1); u32(9); f32(40.0f);
    const std::vector<uint8_t> got = slurp(path);
    check(got == want, "the route file's bytes");
    RouteVector r;
    check(basalt::core::read_route_vector(path, L, E, r, err), "read back");
    check(r.flags == v.flags && r.parts.size() == 2 && r.parts[0].rows == 12 && r.parts[1].rows == 40 &&
          r.parts[0].count == v.parts[0].count && r.parts[1].count == v.parts[1].count, "the same vector back");
    // a want file: one part of weights
    RouteVector w1;
    w1.parts.resize(1);
    w1.parts[0].count.assign(24, 0.25f);
    check(basalt::core::write_route_vector(path, L, E, w1, err) && basalt::core::read_route_vector(path, L, E, r, err) &&
          r.parts.size() == 1 && r.parts[0].count == w1.parts[0].count, "a one-part want file round trip");

    // ---- refusals
    RouteVector bad;
    bad.parts.resize(3, {0, std::vector<float>(24, 0.0f)});
    check(!basalt::core::write_route_vector(path, L, E, bad, err), "three parts are not written");
    bad.parts.resize(1);
    bad.parts[0].count.resize(23);
    check(!basalt::core::write_route_vector(path, L, E, bad, err), "a part of the wrong size is not written");
    spill(path, want);
    check(!basalt::core::read_route_vector(path, L, 9, r, err), "another layout is refused");
    std::vector<uint8_t> b = want;
    b[0] = 'X';
    spill(path, b);
    check(!basalt::core::read_route_vector(path, L, E, r, err), "a wrong magic is refused");
    b = want;
    b[4] = 2;
    spill(path, b);
    check(!basalt::core::read_route_vector(path, L, E, r, err), "another version is refused");
    b = want;
    b.resize(b.size() - 3);
    spill(path, b);
    check(!basalt::core::read_route_vector(path, L, E, r, err), "a truncated file is refused");
    b = want;
    b.push_back(0);
    spill(path, b);
    check(!basalt::core::read_route_vector(path, L, E, r, err), "bytes past the last part are refused");
    b = want;
    b[24 + 12 + 8] = 24;   // part 0's second index: 23 -> 24, past the 24 pairs
    spill(path, b);
    check(!basalt::core::read_route_vector(path, L, E, r, err), "an index out of range is refused");
    b = want;
    b[24 + 12 + 8] = 0;    // the same index as the one before it
    spill(path, b);
    check(!basalt::core::read_route_vector(path, L, E, r, err), "an index out of order is refused");
    b = want;
    b[24 + 12 + 7] = 0xBF; // part 0's first count: 3.0 -> negative
    spill(path, b);
    check(!basalt::core::read_route_vector(path, L, E, r, err), "a negative count is refused");
    b = want;
    b[20] = 3;             // three parts
    spill(path, b);
    check(!basalt::core::read_route_vector(path, L, E, r, err), "three parts are refused");
    check(!basalt::core::read_route_vector((dir / "none.route").string(), L, E, r, err), "a missing file is refused");
    // the format's largest file (two parts, every pair nonzero) is read; one byte more is refused unread
    RouteVector full;
    full.parts.resize(2, {1, std::vector<float>(24, 1.0f)});
    check(basalt::core::write_route_vector(path, L, E, full, err) && slurp(path).size() == 24 + 2 * (12 + 8 * 24) &&
          basalt::core::read_route_vector(path, L, E, r, err), "the largest route file of the layout is read");
    b = slurp(path);
    b.resize(b.size() + 1 + (1 << 20), 0);
    spill(path, b);
    err.clear();
    check(!basalt::core::read_route_vector(path, L, E, r, err) && err.find("larger") != std::string::npos,
          "a file past the layout's largest is refused by its size");

    // ---- place_swaps.  Layer l's residents: experts 0..3 (slots), the rest in RAM.
    const size_t n = (size_t) (L * E);
    std::vector<int32_t> res(n, -1), rank(n, 100);
    for (int64_t l = 0; l < L; ++l)
        for (int32_t e = 0; e < 4; ++e) res[(size_t) (l * E + e)] = (int32_t) (l * 4 + e);
    std::vector<float> usage(n, 0.0f), wantv(n, 0.0f);
    // layer 0 wants 4, 5, 6 (4 most) and 0, which it holds; layer 1 wants 7; layer 2 nothing
    wantv[4] = 8.0f; wantv[5] = 4.0f; wantv[6] = 2.0f; wantv[0] = 6.0f;
    wantv[8 + 7] = 1.0f;
    usage[1] = 0.5f;           // (0, 1) routed a little lately
    usage[2] = 3.0f;           // (0, 2) hot: never a victim
    usage[3] = 0.0f;
    rank[3] = 5;               // (0, 3) ranked better than the rest
    // per layer, top 3: layer 0's set is 4, 0, 5 (6 left out); 0 is kept, 4 then 5 come in
    auto p = basalt::core::place_swaps(L, E, wantv, res, usage, rank, false, 3, 2.0f, 100);
    check(p.wanted == 4 && p.kept == 1, "the wanted set: top 3 of layer 0 and layer 1's one; one held already");
    check(p.swaps.size() == 3, "three missing wanted pairs, each with a victim in its layer");
    if (p.swaps.size() == 3) {
        // shares: (0,4) 8/20, (0,5) 4/20, (1,7) 1/1 - layer 1's whole want comes first
        check(p.swaps[0].layer == 1 && p.swaps[0].in == 7 && p.swaps[0].lout == 1, "the best share first");
        check(p.swaps[1].layer == 0 && p.swaps[1].in == 4 && p.swaps[2].in == 5, "then by share within the plan");
        // layer 0's victims: (0,3) and (0,1) are free; (0,3) routed 0 but ranked better than... both usage-ordered:
        // (0,3) at 0.0 goes before (0,1) at 0.5; (0,2) is hot and (0,0) is wanted
        check(p.swaps[1].out == 3 && p.swaps[2].out == 1, "victims by ascending usage, never hot or wanted ones");
        check(p.swaps[0].out == 0 && p.swaps[1].lout == 0, "a victim of the candidate's own layer, ties by index");
    }
    // ties in usage and want: the worse profile rank leaves first
    std::vector<float> u2(n, 0.0f);
    std::vector<int32_t> r2(n, 7);
    r2[3] = 100;
    auto p2 = basalt::core::place_swaps(L, E, wantv, res, u2, r2, false, 1, 2.0f, 100);
    check(p2.swaps.size() == 2 && p2.swaps[0].layer == 1 && p2.swaps[1].in == 4 && p2.swaps[1].out == 3,
          "top 1 per layer; of equal usage and want the worse-ranked resident goes");
    // the cap
    auto p3 = basalt::core::place_swaps(L, E, wantv, res, usage, rank, false, 3, 2.0f, 2);
    check(p3.swaps.size() == 2 && p3.wanted == 4, "max_swaps caps the swaps, not the wanted set");
    // across layers: layer 2's idle residents go first (usage 0, want 0, then index order)
    std::vector<float> u4(n, 1.0f);
    for (int32_t e = 0; e < 4; ++e) u4[(size_t) (2 * E + e)] = 0.0f;
    auto p4 = basalt::core::place_swaps(L, E, wantv, res, u4, rank, true, 3, 2.0f, 100);
    check(p4.swaps.size() == 3, "across: every missing wanted pair placed");
    bool all_l2 = true;
    std::set<std::pair<int32_t, int32_t>> outs, ins;
    for (const auto& s : p4.swaps) {
        all_l2 = all_l2 && s.lout == 2;
        outs.insert({s.lout, s.out});
        ins.insert({s.layer, s.in});
    }
    check(all_l2, "across: the least routed residents of any layer give their slots");
    check(outs.size() == p4.swaps.size() && ins.size() == p4.swaps.size(), "no victim and no candidate twice");
    // a layer with no victim below the hot bar places nothing there
    std::vector<float> hot(n, 5.0f);
    auto p5 = basalt::core::place_swaps(L, E, wantv, res, hot, rank, false, 3, 2.0f, 100);
    check(p5.swaps.empty() && p5.wanted == 4, "every resident hot: no swap");
    // everything wanted already resident: no swap
    std::vector<float> w6(n, 0.0f);
    w6[0] = 1.0f; w6[9] = 2.0f;
    auto p6 = basalt::core::place_swaps(L, E, w6, res, usage, rank, true, 32, 2.0f, 100);
    check(p6.swaps.empty() && p6.wanted == 2 && p6.kept == 2, "a want already resident gives no swap");
    // a bad table gives nothing
    auto p7 = basalt::core::place_swaps(L, E, std::vector<float>(5, 1.0f), res, usage, rank, true, 3, 2.0f, 100);
    check(p7.swaps.empty() && p7.wanted == 0, "tables of the wrong size give no plan");

    std::filesystem::remove_all(dir);
    if (fails) {
        std::fprintf(stderr, "route_vector_test: %d checks failed\n", fails);
        return 1;
    }
    std::printf("route_vector_test: PASS\n");
    return 0;
}
