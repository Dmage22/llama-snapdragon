// Tests of the MoE cache's expert prefetch (src/llama-moe-cache-prefetch.h) and of the slot reservations in its lru
// (src/llama-moe-cache-lru.h). Usage: prefetch_test <folder>
// llama-moe-cache.cpp's copy() does, for a one-token ubatch of layer il: collect(), resolve(il, its selection), plan(il) and the
// demand reads, then guess(il + 1); step() below does the same, with the device's reads of the selected slots checked.
#include "llama-moe-cache-prefetch.h"
#include "lru_ref.h"

#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <fcntl.h>
#include <functional>
#include <future>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <string>

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + msg);
}

static int fails = 0;
#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s\n", __LINE__, #x); fails++; } } while (0)

using pfr = llama_moe_prefetcher;
using job = pfr::job;

static const int    N_EXP = 32, N_LAYER = 8, N_USED = 8;
static const size_t ALIGN = 4096;

// tiled size and stride of the two tensors of a layer in the file: one with padding between the experts, one without
static const size_t TILED[2]  = { 3*ALIGN - 512, 2*ALIGN };
static const size_t STRIDE[2] = { 3*ALIGN, 2*ALIGN };
static const size_t LAYER     = (STRIDE[0] + STRIDE[1])*N_EXP;

static uint8_t value(int il, int t, int e, size_t i) {
    return (uint8_t) (il*41 + t*101 + e*7 + i*13 + (i >> 8)*3);
}

static size_t file_offs(int il, int t, int e) {
    return il*LAYER + (t ? STRIDE[0]*N_EXP : 0) + e*STRIDE[t];
}

static std::vector<uint8_t> file_data;
static int file_fd = -1;

static bool base_read(const job & j, uint8_t * buf) {
#if defined(_WIN32)
    if (j.offs + j.stride > file_data.size()) {
        return false;
    }
    memcpy(buf, file_data.data() + j.offs, j.stride);
    return true;
#else
    return pfr::read_all(j, buf);
#endif
}

// the banks of a group: the slots of the two tensors
struct bank {
    std::vector<uint8_t> mem[2];
    explicit bank(int n_slots) {
        for (int t = 0; t < 2; ++t) {
            mem[t].assign(TILED[t]*n_slots, 0xee);
        }
    }
    uint8_t * at(int t, int s) { return mem[t].data() + s*TILED[t]; }
    void write(int t, int s, int il, int e) {
        for (size_t i = 0; i < TILED[t]; ++i) {
            at(t, s)[i] = value(il, t, e, i);
        }
    }
    bool right(int t, int s, int il, int e, bool all = true) {
        for (size_t i = 0; i < TILED[t]; i += all || i < 64 || i + 64 >= TILED[t] ? 1 : 97) {
            if (at(t, s)[i] != value(il, t, e, i)) return false;
        }
        return true;
    }
    bool right(int s, int il, int e, bool all = true) { return right(0, s, il, e, all) && right(1, s, il, e, all); }
    bool untouched(int t, int s) {
        for (size_t i = 0; i < TILED[t]; ++i) {
            if (at(t, s)[i] != 0xee) return false;
        }
        return true;
    }
};

// the reads wait until their key is let through; records the order in which they start
struct gate {
    std::mutex m;
    std::condition_variable cv;
    bool all = true;
    std::set<int32_t> open;
    std::vector<std::pair<int32_t, int32_t>> started; // key, tensor
    int n_returned = 0;

    void allow(int32_t key) { { std::lock_guard<std::mutex> l(m); open.insert(key); } cv.notify_all(); }
    void allow_all()        { { std::lock_guard<std::mutex> l(m); all = true; } cv.notify_all(); }
    void close()            { std::lock_guard<std::mutex> l(m); all = false; open.clear(); }
    void wait_started(size_t n) { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return started.size() >= n; }); }
    void wait_returned(int n) {
        { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return n_returned >= n; }); }
        std::this_thread::sleep_for(std::chrono::milliseconds(30)); // the worker marks the job done after the copy
    }

    pfr::read_t reader() {
        return [this](const job & j, uint8_t * buf) {
            {
                std::unique_lock<std::mutex> l(m);
                started.emplace_back(j.key, j.tensor);
                cv.notify_all();
                cv.wait(l, [&] { return all || open.count(j.key) > 0; });
            }
            const bool res = base_read(j, buf);
            { std::lock_guard<std::mutex> l(m); n_returned++; }
            cv.notify_all();
            return res;
        };
    }
};

static std::vector<job> expert_jobs(bank & b, int32_t group, int32_t il, int32_t e, int32_t s) {
    std::vector<job> res;
    for (int t = 0; t < 2; ++t) {
        res.push_back({ file_fd, file_offs(il, t, e), STRIDE[t], TILED[t], e, b.at(t, s), s, group, il*N_EXP + e, il, t });
    }
    return res;
}

static void after(int ms, std::function<void()> f, std::vector<std::thread> & ts) {
    ts.emplace_back([ms, f] { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); f(); });
}

static void test_prefetcher() {
    printf("prefetcher: reads, need, poll\n");
    {
        bank b(8);
        pfr p(4, STRIDE[0], ALIGN, nullptr, base_read);
        CHECK(p.ok());
        std::vector<job> js;
        for (int i = 0; i < 3; ++i) {
            auto e = expert_jobs(b, 0, 1, 5 + i, i);
            js.insert(js.end(), e.begin(), e.end());
        }
        p.issue(js);
        CHECK(p.need(0, { 1*N_EXP + 6 }));
        CHECK(b.right(1, 1, 6));
        p.drain();
        std::vector<pfr::result> res;
        p.poll(res);
        CHECK(res.size() == 6);
        for (const auto & r : res) CHECK(r.state == pfr::DONE);
        for (int i = 0; i < 3; ++i) CHECK(b.right(i, 1, 5 + i));
        CHECK(p.live() == 0);
        res.clear();
        p.poll(res);
        CHECK(res.empty()); // each is reported once
        CHECK(p.stats().bytes == 3*(STRIDE[0] + STRIDE[1]));
    }

    printf("prefetcher: need() runs a job not started first\n");
    {
        bank b(8);
        gate g;
        g.close();
        pfr p(1, STRIDE[0], ALIGN, nullptr, g.reader());
        std::vector<job> js;
        for (int i = 0; i < 4; ++i) {
            auto e = expert_jobs(b, 0, 2, i, i);
            js.insert(js.end(), e.begin(), e.end());
        }
        p.issue(js);
        g.wait_started(1); // expert 0, tensor 0 holds the only worker
        std::vector<std::thread> ts;
        after(50, [&] { g.allow_all(); }, ts);
        CHECK(p.need(0, { 2*N_EXP + 3 }));
        CHECK(b.right(3, 2, 3));
        const auto started = [&] { std::lock_guard<std::mutex> l(g.m); return g.started; }();
        CHECK(started.size() >= 3 && started[1] == std::make_pair(2*N_EXP + 3, 0) && started[2] == std::make_pair(2*N_EXP + 3, 1));
        CHECK(p.stats().n_late == 1 && p.stats().t_need > 0);
        p.drain();
        for (auto & t : ts) t.join();
        for (int i = 0; i < 4; ++i) CHECK(b.right(i, 2, i));
    }

    printf("prefetcher: drop_pending() does not wait for a running read\n");
    {
        bank b(8);
        gate g;
        g.close();
        pfr p(1, STRIDE[0], ALIGN, nullptr, g.reader());
        std::vector<job> js;
        for (auto e : { expert_jobs(b, 0, 2, 0, 0), expert_jobs(b, 0, 2, 1, 1), expert_jobs(b, 0, 3, 2, 2) }) {
            js.insert(js.end(), e.begin(), e.end());
        }
        p.issue(js);
        g.wait_started(1);
        auto f = std::async(std::launch::async, [&] { return p.drop_pending(2); });
        const bool returned = f.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
        CHECK(returned);
        g.allow_all();
        CHECK(f.get() == 3);
        std::vector<pfr::result> res;
        p.drain();
        p.poll(res);
        int n_dropped = 0;
        int n_done = 0;
        for (const auto & r : res) {
            n_dropped += r.state == pfr::DROPPED;
            n_done    += r.state == pfr::DONE;
            if (r.j.layer == 2 && r.state == pfr::DROPPED) CHECK(b.untouched(r.j.tensor, r.j.slot));
            if (r.state == pfr::DONE) CHECK(b.right(r.j.tensor, r.j.slot, r.j.layer, r.j.expert));
        }
        CHECK(res.size() == 6);
        CHECK(n_dropped >= 3 && n_done >= 1);
        CHECK(b.right(0, 0, 2, 0) && b.untouched(1, 0)); // the running read was finished, the rest of its expert dropped
    }

    printf("prefetcher: failed reads, with and without a fallback\n");
    {
        bank b(8);
        auto bad = [](const job &, uint8_t *) { return false; };
        pfr p(2, STRIDE[0], ALIGN, [&](const job & j) { if (j.expert % 2) return false; b.write(j.tensor, j.slot, j.layer, j.expert); return true; }, bad);
        std::vector<job> js;
        for (int i = 0; i < 2; ++i) {
            auto e = expert_jobs(b, 0, 4, i, i);
            js.insert(js.end(), e.begin(), e.end());
        }
        p.issue(js);
        CHECK(p.need(0, { 4*N_EXP + 0 }));
        CHECK(!p.need(0, { 4*N_EXP + 1 }));
        CHECK(b.right(0, 4, 0));
        p.drain();
        std::vector<pfr::result> res;
        p.poll(res);
        for (const auto & r : res) CHECK(r.state == (r.j.expert == 0 ? pfr::DONE : pfr::FAILED));
        CHECK(p.stats().n_failed == 4);
    }
}

// a cache of groups over the layers as llama-moe-cache.cpp has it: group 0 the first layers, group 1 (spare) the last ones
struct cache {
    std::vector<moe_cache_lru> lrus;
    std::vector<bank> banks;
    std::vector<std::vector<int32_t>> maps; // [layer] the slot maps
    std::vector<int> group_of;              // [layer]
    std::unique_ptr<pfr> pf;
    moe_cache_prefetch pfx;
    std::vector<moe_cache_lru::fill> fills, cpu;
    std::vector<int32_t> in_flight;         // [n] group, slot read by the split computed meanwhile
    int32_t in_flight_il = -1;
    std::vector<int32_t> in_flight_ids;
    uint64_t n_hit = 0, n_miss = 0, n_wrong = 0;

    cache(const std::vector<int> & slots, int n_split, int n_threads, pfr::read_t read, pfr::fallback_t fallback = nullptr) {
        lrus.resize(slots.size());
        maps.assign(N_LAYER, std::vector<int32_t>(N_EXP));
        for (size_t ig = 0; ig < slots.size(); ++ig) {
            lrus[ig].init(N_LAYER, N_EXP, slots[ig]);
            banks.emplace_back(slots[ig]);
        }
        for (int il = 0; il < N_LAYER; ++il) {
            const int ig = il < n_split ? 0 : (int) slots.size() - 1;
            group_of.push_back(ig);
            lrus[ig].slot_map[il] = maps[il].data();
        }
        for (auto & l : lrus) l.clear();
        pf = std::make_unique<pfr>(n_threads, STRIDE[0], ALIGN, std::move(fallback), std::move(read));
        pfx.pf = pf.get();
        for (auto & l : lrus) pfx.lrus.push_back(&l);
    }

    moe_cache_prefetch::make_jobs_t make_jobs() {
        return [this](int32_t ig, int32_t il, int32_t e, int32_t s, std::vector<job> & js) {
            for (int t = 0; t < 2; ++t) {
                js.push_back({ file_fd, file_offs(il, t, e), STRIDE[t], TILED[t], -1, banks[ig].at(t, s), -1, -1, -1, -1, t });
            }
        };
    }

    // wait until the guesses not looked up yet are read
    void wait_reads() {
        for (size_t ig = 0; ig < lrus.size(); ++ig) {
            std::vector<int32_t> keys;
            for (const auto & r : pfx.resv) {
                if (!r.resolved && r.group == (int32_t) ig) keys.push_back(r.layer*N_EXP + r.expert);
            }
            if (!keys.empty()) pf->need((int32_t) ig, keys);
        }
    }

    const char * check() {
        for (auto & l : lrus) {
            if (const char * err = l.check()) return err;
        }
        return pfx.check();
    }

    // the device has computed the layer of the last step: what it read was right and stayed so
    void device_done(bool all) {
        if (in_flight_il < 0) return;
        const int ig = group_of[in_flight_il];
        for (int32_t e : in_flight_ids) {
            const int32_t s = maps[in_flight_il][e];
            if (s >= lrus[ig].n_slots || !banks[ig].right(s, in_flight_il, e, all)) n_wrong++;
        }
        in_flight_il = -1;
    }

    // the copy of layer il selecting ids (n_tok tokens), then the guesses pred of layer il + 1 if any; returns the hits
    size_t step(int il, const std::vector<int32_t> & ids, const int32_t * pred, int k, int budget, bool all = true) {
        device_done(all);
        const int ig = group_of[il];
        pfx.collect();
        pfx.resolve(ig, il, ids.data(), ids.size());
        size_t hits = 0;
        moe_cache_lru & lru = lrus[ig];
        const int64_t n_tok = (int64_t) ids.size()/N_USED;
        if (!lru.plan(il, ids.data(), ids.size(), n_tok, N_USED, 0, [](size_t) { return (size_t) 0; }, fills, cpu, hits)) {
            throw std::runtime_error("plan failed");
        }
        for (const auto & f : fills) {
            if (lru.pending[f.slot]) n_wrong++; // a slot being written handed out
            banks[ig].write(0, f.slot, il, f.expert);
            banks[ig].write(1, f.slot, il, f.expert);
        }
        n_hit  += hits;
        n_miss += fills.size();
        // the split computed from now on reads these slots
        in_flight.clear();
        in_flight_il  = il;
        in_flight_ids = ids;
        for (int32_t e : ids) {
            const int32_t s = maps[il][e];
            if (s >= lru.n_slots || lru.pending[s]) n_wrong++;
            in_flight.push_back(s);
        }
        if (pred != nullptr && il + 1 < N_LAYER) {
            const int ig1 = group_of[il + 1];
            const size_t n0 = pfx.resv.size();
            pfx.guess(il, ig1, il + 1, pred, k, budget, make_jobs());
            for (size_t i = n0; i < pfx.resv.size(); ++i) {
                const auto & r = pfx.resv[i];
                if (r.group == ig && std::find(in_flight.begin(), in_flight.end(), r.slot) != in_flight.end()) n_wrong++;
            }
        }
        return hits;
    }
};

static std::vector<int32_t> pick(std::initializer_list<int32_t> l) { return std::vector<int32_t>(l); }

static void test_reservations() {
    printf("reservations: guesses selected, read and not selected, being read\n");
    {
        gate g;
        g.close();
        cache c({ 32 }, N_LAYER, 1, g.reader());
        c.step(2, pick({ 20, 21, 22, 23, 24, 25, 26, 27 }), nullptr, 0, 0);
        c.step(1, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0);
        const int32_t pred[8] = { 10, 11, 12, 13, 14, 15, 16, 17 };
        g.allow(2*N_EXP + 10);
        g.allow(2*N_EXP + 11);
        c.step(1, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), pred, 8, 3);
        CHECK(c.pfx.resv.size() == 3);
        CHECK(c.check() == nullptr);
        g.wait_returned(4); // 10 and 11 read, 12 running
        std::vector<std::thread> ts;
        after(50, [&] { g.allow(2*N_EXP + 12); }, ts);
        // 10 and 12 selected (12 waited for), 11 read and not selected
        const size_t hits = c.step(2, pick({ 10, 12, 20, 21, 22, 23, 24, 25 }), nullptr, 0, 0);
        for (auto & t : ts) t.join();
        CHECK(hits == 8);
        CHECK(c.lrus[0].cached(2, 11)); // a cold entry
        CHECK(c.pfx.cnt.used == 2 && c.pfx.cnt.wasted == 1 && c.pfx.cnt.dropped == 0);
        CHECK(c.pf->stats().n_late == 1);
        CHECK(c.pfx.resv.empty() && c.check() == nullptr);
        const int32_t s11 = c.maps[2][11];
        CHECK(c.banks[0].right(s11, 2, 11));
        CHECK(c.lrus[0].head[0] == s11); // first in line

        // 13 read, 14 being read when layer 3 comes and does not select it, the rest of 14 and 15 not started
        g.allow(3*N_EXP + 13);
        const int32_t pred3[3] = { 13, 14, 15 };
        c.step(2, pick({ 10, 12, 20, 21, 22, 23, 24, 25 }), pred3, 3, 3);
        g.wait_returned(8);
        c.step(3, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0);
        CHECK(c.pfx.resv.size() == 1 && c.pfx.resv[0].expert == 14 && c.pfx.resv[0].resolved);
        CHECK(c.pfx.cnt.abandoned == 1 && c.pfx.cnt.dropped == 1 && c.pfx.cnt.wasted == 2);
        const int32_t s14 = c.pfx.resv[0].slot;
        CHECK(c.lrus[0].pending[s14] && !c.lrus[0].cached(3, 14));
        CHECK(c.check() == nullptr);
        // many misses: the slot being written is not handed out
        c.step(4, pick({ 8, 9, 10, 11, 12, 13, 14, 15 }), nullptr, 0, 0);
        c.step(5, pick({ 8, 9, 10, 11, 12, 13, 14, 15 }), nullptr, 0, 0);
        c.step(6, pick({ 8, 9, 10, 11, 12, 13, 14, 15 }), nullptr, 0, 0);
        CHECK(c.lrus[0].pending[s14] && c.check() == nullptr);
        g.allow_all();
        g.wait_returned(9);
        c.step(7, pick({ 16, 17, 18, 19, 20, 21, 22, 23 }), nullptr, 0, 0);
        // half of it was read: released, not cached
        CHECK(c.pfx.resv.empty() && !c.lrus[0].cached(3, 14) && c.pfx.cnt.wasted == 3);
        CHECK(c.check() == nullptr && c.n_wrong == 0);
    }

    printf("reservations: a guess still being read when its layer does not select it is cached once read\n");
    {
        gate g;
        g.close();
        cache c({ 32 }, N_LAYER, 2, g.reader());
        const int32_t pred[1] = { 9 };
        c.step(1, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), pred, 1, 3);
        g.wait_started(2); // both tensors of 9
        c.step(2, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0);
        const int32_t s9 = c.pfx.resv.at(0).slot;
        CHECK(c.pfx.cnt.abandoned == 1 && c.lrus[0].pending[s9]);
        c.step(3, pick({ 8, 9, 10, 11, 12, 13, 14, 15 }), nullptr, 0, 0);
        g.allow_all();
        g.wait_returned(2);
        c.step(1, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0);
        CHECK(c.pfx.resv.empty() && c.maps[2][9] == s9 && c.banks[0].right(s9, 2, 9));
        CHECK(c.step(2, pick({ 9, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0) == 8);
        CHECK(c.pfx.cnt.wasted == 1 && c.check() == nullptr && c.n_wrong == 0);
    }

    printf("reservations: a late write of an expert cached meanwhile is released\n");
    {
        gate g;
        g.close();
        cache c({ 16 }, N_LAYER, 2, g.reader());
        const int32_t pred[1] = { 9 };
        c.step(1, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), pred, 1, 3);
        g.wait_started(2);
        c.step(2, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0); // 9 abandoned, being read
        const int32_t s9 = c.pfx.resv.at(0).slot;
        c.step(1, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0);
        c.step(2, pick({ 9, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0); // a demand read of 9 into another slot
        const int32_t s9d = c.maps[2][9];
        CHECK(s9d < 16 && s9d != s9);
        g.allow_all();
        g.wait_returned(2);
        c.pfx.collect();
        CHECK(c.pfx.resv.empty() && c.lrus[0].key_of[s9] < 0 && c.maps[2][9] == s9d && c.banks[0].right(s9d, 2, 9));
        CHECK(c.pfx.cnt.wasted == 1 && c.check() == nullptr && c.n_wrong == 0);
    }

    printf("reservations: a run of wrong guesses recycles the same cold slots\n");
    {
        cache c({ 64 }, N_LAYER, 2, base_read);
        // 16 slots of experts used once, then the warm ones: layers 0-5 use experts 0-7 again and again
        c.step(6, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0);
        c.step(6, pick({ 8, 9, 10, 11, 12, 13, 14, 15 }), nullptr, 0, 0);
        for (int t = 0; t < 20; ++t) {
            for (int il = 0; il < 6; ++il) c.step(il, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), nullptr, 0, 0);
        }
        const uint64_t miss0 = c.n_miss;
        std::set<int32_t> used;
        for (int t = 0; t < 50; ++t) {
            for (int il = 0; il < 6; ++il) {
                const int32_t pred[3] = { 8 + (t*3 + 0) % 24, 8 + (t*3 + 1) % 24, 8 + (t*3 + 2) % 24 };
                c.step(il, pick({ 0, 1, 2, 3, 4, 5, 6, 7 }), il + 1 < 6 ? pred : nullptr, 3, 3);
                for (const auto & r : c.pfx.resv) used.insert(r.slot);
                c.wait_reads(); // all read in the window
            }
        }
        size_t cold_lost = 0;
        for (int e = 0; e < 16; ++e) cold_lost += !c.lrus[0].cached(6, e);
        // the first guesses take the slots of 3 experts used once, from then on each guess takes the slot of one before it.
        // (A miss would take such a slot first, then the next guess the coldest other one: a guess costs one eviction at most)
        printf("  %llu wrong guesses in %zu slots: %llu misses, %zu of the experts used once lost\n", (unsigned long long) c.pfx.cnt.wasted,
            used.size(), (unsigned long long) (c.n_miss - miss0), cold_lost);
        CHECK(used.size() == 3 && cold_lost == 3 && c.n_miss == miss0);
        CHECK(c.pfx.cnt.wasted >= 700 && c.n_wrong == 0 && c.check() == nullptr);
    }

    printf("reservations: the current selection's slots are never reserved\n");
    {
        cache c({ 12 }, N_LAYER, 2, base_read);
        std::mt19937 rng(7);
        for (int t = 0; t < 300; ++t) {
            std::vector<int32_t> ids(N_EXP);
            for (int i = 0; i < N_EXP; ++i) ids[i] = i;
            std::shuffle(ids.begin(), ids.end(), rng);
            ids.resize(N_USED);
            int32_t pred[8];
            for (int i = 0; i < 8; ++i) pred[i] = (int32_t) (rng() % N_EXP);
            c.step(t % 2, ids, pred, 8, 2); // 8 selected, 2 reserved, up to 2 being read of 12 slots
            CHECK(c.check() == nullptr);
        }
        CHECK(c.n_wrong == 0);
    }

    printf("reservations: guesses go to the group of their layer, drain releases\n");
    {
        gate g;
        g.close();
        cache c({ 24, 12 }, 5, 2, g.reader());
        const int32_t pred[3] = { 1, 2, 3 };
        c.step(3, pick({ 8, 9, 10, 11, 12, 13, 14, 15 }), pred, 3, 3); // into layer 4, group 0
        CHECK(c.lrus[0].n_pending == 3 && c.lrus[1].n_pending == 0);
        g.allow_all();
        g.wait_returned(6);
        c.step(4, pick({ 1, 2, 3, 11, 12, 13, 14, 15 }), pred, 3, 3); // into layer 5, group 1
        CHECK(c.pfx.cnt.used == 3);
        CHECK(c.lrus[1].n_pending == 3 && c.lrus[0].n_pending == 0);
        for (const auto & r : c.pfx.resv) CHECK(r.group == 1);
        g.wait_returned(12);
        c.wait_reads();
        for (const auto & r : c.pfx.resv) CHECK(c.banks[1].right(r.slot, 5, r.expert));
        c.step(5, pick({ 1, 2, 3, 4, 5, 6, 7, 8 }), nullptr, 0, 0);
        CHECK(c.pfx.cnt.used == 6 && c.lrus[1].cached(5, 1));

        // drain waits for the running reads, drops the others and releases every slot
        g.close();
        const int32_t pred6[3] = { 20, 21, 22 };
        c.step(5, pick({ 1, 2, 3, 4, 5, 6, 7, 8 }), pred6, 3, 3);
        g.wait_started(14);
        c.device_done(true);
        auto f = std::async(std::launch::async, [&] { c.pfx.drain(); });
        CHECK(f.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout); // a read runs
        g.allow_all();
        f.get();
        CHECK(c.lrus[0].n_pending == 0 && c.lrus[1].n_pending == 0 && c.pfx.resv.empty() && c.check() == nullptr);
        const std::vector<uint8_t> snap = c.banks[1].mem[0];
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(snap == c.banks[1].mem[0]); // nothing writes after a drain
        c.lrus[1].clear(); // what spare_clear does after it
        CHECK(c.check() == nullptr);
        bool threw = false;
        c.step(4, pick({ 1, 2, 3, 11, 12, 13, 14, 15 }), pred6, 3, 3);
        try {
            c.lrus[1].clear(); // not drained: refused
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw);
        c.pfx.drain();
        CHECK(c.n_wrong == 0);
    }
}

// random selections and guesses, random read times and failures, drains now and then: the invariants after every step
static void test_stress(int n_tokens, uint32_t seed) {
    printf("stress: %d tokens, seed %u\n", n_tokens, seed);
    std::mt19937 rng(seed);
    std::mutex rng_m;
    auto rnd = [&](uint32_t n) { std::lock_guard<std::mutex> l(rng_m); return (uint32_t) (rng() % n); };
    auto read = [&](const job & j, uint8_t * buf) {
        const uint32_t r = rnd(1000);
        std::this_thread::sleep_for(std::chrono::microseconds(r % 400));
        return r >= 10 && base_read(j, buf); // 1 % fail
    };
    std::vector<bank> * banks = nullptr;
    auto fallback = [&](const job & j) {
        if (rnd(2)) return false;
        (*banks)[j.group].write(j.tensor, j.slot, j.layer, j.expert);
        return true;
    };
    cache c({ 40, 32 }, 5, 4, read, fallback);
    banks = &c.banks;
    // each layer prefers some experts
    auto draw = [&](int il) {
        std::vector<int32_t> ids;
        while ((int) ids.size() < N_USED) {
            const uint32_t u = rnd(100);
            const int32_t e = (int32_t) ((u < 70 ? rnd(10) : rnd(N_EXP)) + il*5) % N_EXP;
            if (std::find(ids.begin(), ids.end(), e) == ids.end()) ids.push_back(e);
        }
        return ids;
    };
    size_t n_check_fail = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const int n_tok = rnd(20) == 0 ? 2 : 1; // now and then a ubatch of two tokens: no guesses
        std::vector<std::vector<int32_t>> sel(N_LAYER);
        for (int il = 0; il < N_LAYER; ++il) {
            for (int it = 0; it < n_tok; ++it) {
                auto d = draw(il);
                sel[il].insert(sel[il].end(), d.begin(), d.end());
            }
        }
        for (int il = 0; il < N_LAYER; ++il) {
            int32_t pred[16];
            for (int i = 0; i < 16; ++i) {
                pred[i] = il + 1 < N_LAYER && rnd(100) < 60 ? sel[il + 1][rnd(N_USED)] : (int32_t) rnd(N_EXP);
            }
            c.step(il, sel[il], n_tok == 1 ? pred : nullptr, 8, (int) rnd(5), false);
            if (const char * err = c.check()) {
                if (n_check_fail++ < 5) printf("  token %d layer %d: %s\n", t, il, err);
            }
        }
        if (rnd(50) == 0) {
            // a large batch: the spare slots are lost
            c.device_done(false);
            c.pfx.drain();
            c.lrus[1].clear();
        }
    }
    c.device_done(false);
    c.pfx.drain();
    CHECK(n_check_fail == 0);
    CHECK(c.n_wrong == 0);
    const auto & k = c.pfx.cnt;
    printf("  hits %.1f %%, guesses %llu: used %llu, wasted %llu, dropped %llu, abandoned %llu; late %llu, reads failed %llu\n",
        100.0*c.n_hit/(c.n_hit + c.n_miss), (unsigned long long) k.issued, (unsigned long long) k.used, (unsigned long long) k.wasted,
        (unsigned long long) k.dropped, (unsigned long long) k.abandoned, (unsigned long long) c.pf->stats().n_late,
        (unsigned long long) c.pf->stats().n_failed);
    CHECK(k.issued == k.used + k.wasted + k.dropped && k.used > 0 && k.dropped + k.wasted > 0);
}

// with no guesses the lru plans exactly as it did before the prefetch
static void test_same_as_before(int n_tokens) {
    printf("no prefetch: the lru as before, %d tokens\n", n_tokens);
    std::mt19937 rng(3);
    const int n_slots = 50;
    moe_cache_lru a;
    ref::moe_cache_lru b;
    std::vector<std::vector<int32_t>> ma(N_LAYER, std::vector<int32_t>(N_EXP)), mb = ma;
    a.init(N_LAYER, N_EXP, n_slots);
    b.init(N_LAYER, N_EXP, n_slots);
    for (int il = 0; il < N_LAYER; ++il) {
        a.slot_map[il] = ma[il].data();
        b.slot_map[il] = mb[il].data();
    }
    a.clear();
    b.clear();
    std::vector<moe_cache_lru::fill> fa, ca;
    std::vector<ref::moe_cache_lru::fill> fb, cb;
    size_t diffs = 0;
    for (int t = 0; t < n_tokens; ++t) {
        const int n_tok = rng() % 10 == 0 ? 1 + rng() % 4 : 1;
        for (int il = 0; il < N_LAYER; ++il) {
            std::vector<int32_t> ids;
            for (int it = 0; it < n_tok; ++it) {
                std::vector<int32_t> one;
                while ((int) one.size() < N_USED) {
                    const int32_t e = (int32_t) ((rng() % 3 ? rng() % 12 : rng() % N_EXP) + il*3) % N_EXP;
                    if (std::find(one.begin(), one.end(), e) == one.end()) one.push_back(e);
                }
                ids.insert(ids.end(), one.begin(), one.end());
            }
            const int32_t n_zero = t % 7 == 0 ? 2 : 0;
            const uint32_t share = t % 3 == 0 ? 20000 : 0;
            uint32_t acc_a = 0, acc_b = 0;
            size_t ha = 0, hb = 0;
            auto cpu_a = [&](size_t n) { const uint64_t x = (uint64_t) n*share + acc_a; acc_a = x & 0xffff; return (size_t) (x >> 16); };
            auto cpu_b = [&](size_t n) { const uint64_t x = (uint64_t) n*share + acc_b; acc_b = x & 0xffff; return (size_t) (x >> 16); };
            const bool ra = a.plan(il, ids.data(), ids.size(), n_tok, N_USED, n_zero, cpu_a, fa, ca, ha);
            const bool rb = b.plan(il, ids.data(), ids.size(), n_tok, N_USED, n_zero, cpu_b, fb, cb, hb);
            bool same = ra == rb && ha == hb && fa.size() == fb.size() && ca.size() == cb.size() && ma == mb && a.key_of == b.key_of &&
                a.prev == b.prev && a.next == b.next && a.list_of == b.list_of && a.crf == b.crf && a.n_filled == b.n_filled;
            for (size_t i = 0; same && i < fa.size(); ++i) same = fa[i].expert == fb[i].expert && fa[i].slot == fb[i].slot;
            for (size_t i = 0; same && i < ca.size(); ++i) same = ca[i].expert == cb[i].expert && ca[i].slot == cb[i].slot;
            for (int c = 0; same && c < moe_cache_lru::n_class; ++c) same = a.head[c] == b.head[c] && a.tail[c] == b.tail[c];
            diffs += !same;
            // zero slots in the maps are cleared by the cache before the next plan
            for (const auto & f : ca) ma[il][f.expert] = a.empty;
            for (const auto & f : cb) mb[il][f.expert] = b.empty;
        }
        if (t % 400 == 399) {
            a.clear();
            b.clear();
        }
    }
    CHECK(diffs == 0);
}

int main(int argc, char ** argv) {
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/prefetch.bin";
    file_data.assign(LAYER*N_LAYER, 0);
    for (int il = 0; il < N_LAYER; ++il) for (int t = 0; t < 2; ++t) for (int e = 0; e < N_EXP; ++e) {
        for (size_t i = 0; i < TILED[t]; ++i) file_data[file_offs(il, t, e) + i] = value(il, t, e, i);
    }
#if !defined(_WIN32)
    {
        FILE * f = fopen(path.c_str(), "wb");
        CHECK(f != nullptr && fwrite(file_data.data(), 1, file_data.size(), f) == file_data.size());
        fclose(f);
        file_fd = open(path.c_str(), O_RDONLY);
        CHECK(file_fd >= 0);
    }
#endif
    try {
        test_prefetcher();
        test_reservations();
        test_stress(1500, 1);
        test_stress(1500, 2);
        test_same_as_before(3000);
    } catch (const std::exception & e) {
        printf("FAILED: %s\n", e.what());
        fails++;
    }
#if !defined(_WIN32)
    close(file_fd);
    remove(path.c_str());
#endif
    printf("%s: %d failed\n", fails ? "FAILED" : "OK", fails);
    return fails ? 1 : 0;
}
