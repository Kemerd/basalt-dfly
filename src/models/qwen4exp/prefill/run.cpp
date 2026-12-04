#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/spin_wait.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Run run(*this, tokens, n, pos0, err);
    return run.execute();
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    owner.rows_in_place_ = false;
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int64_t l = LB; l < LE; ++l) {
        if (stop_now()) return abandon();
        if (!layer(l)) return stop_seen ? abandon() : false;
    }
    return true;
}

// The compute stream is waited for as cudaStreamSynchronize waits, with a look at the stop between two looks at the
// stream.  False: a stop came first.
bool Prefill::Run::Chunk::wait_gpu() {
    if (!owner.should_stop || m.sync_ev == nullptr || cudaEventRecord(m.sync_ev, m.cs) != cudaSuccess) {
        cudaStreamSynchronize(m.cs);
        return true;
    }
    core::SpinWait spin;
    while (cudaEventQuery(m.sync_ev) == cudaErrorNotReady) {
        if (stop_now()) return false;
        spin();
    }
    return true;
}

// A stop inside a chunk. The chunk's rows are in no state a later read can continue from, so nothing of it is
// reported (no on_chunk): the caller treats it as a stop before the chunk and rewinds to a checkpoint. The stream's
// thread ends and the streams drain here, so nothing of the chunk still runs when the next request starts; the
// expert kernels still queued return as they start (the flag), which is what makes the drain short.
bool Prefill::Run::Chunk::abandon() {
    a_stop.store(true, std::memory_order_release);
    const bool raised = m.d_stop != nullptr && cudaMemsetAsync(m.d_stop, 1, sizeof(int32_t), m.flag) == cudaSuccess;
    if (issuer.joinable()) issuer.join();
    bool drained = cudaStreamSynchronize(m.cs) == cudaSuccess && cudaStreamSynchronize(m.copy) == cudaSuccess &&
                   (m.cpu_s == nullptr || cudaStreamSynchronize(m.cpu_s) == cudaSuccess) &&
                   (!m.dq_live || cudaStreamSynchronize(m.dq_s) == cudaSuccess);
    // lowered before the next read's first kernel can be queued
    if (raised) drained = cudaMemsetAsync(m.d_stop, 0, sizeof(int32_t), m.flag) == cudaSuccess &&
                          cudaStreamSynchronize(m.flag) == cudaSuccess && drained;
    err = drained ? "cancelled" : std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
    return false;
}

}  // namespace basalt::prefill
