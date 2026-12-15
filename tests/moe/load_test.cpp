// Tests of the background loader of the MoE cache's large batches (src/llama-moe-cache-load.h). Usage: load_test <folder>
#include "llama-moe-cache-load.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <string>

static int fails = 0;
#define CHECK(x) do { if (!(x)) { printf("FAILED line %d: %s\n", __LINE__, #x); fails++; } } while (0)

static const int    N_EXP = 64, N_LAYER = 6;
static const size_t ALIGN = 4096;

// tiled size and stride of the two tensors of a layer: one with padding between the experts, one without
static const size_t TILED[2]  = { 3*ALIGN - 512, 2*ALIGN };
static const size_t STRIDE[2] = { 3*ALIGN, 2*ALIGN };
static const size_t LAYER     = (STRIDE[0] + STRIDE[1])*N_EXP;

static uint8_t value(int il, int t, int e, size_t i) {
    return (uint8_t) (il*41 + t*101 + e*7 + i*13 + (i >> 8)*3);
}

struct bank {
    std::vector<uint8_t> mem;
    size_t offs[2];
    bank() : mem((TILED[0] + TILED[1])*N_EXP, 0xee) { offs[0] = 0; offs[1] = TILED[0]*N_EXP; }
    uint8_t * at(int t, int e) { return mem.data() + offs[t] + e*TILED[t]; }
    bool right(int il, int t, int e) {
        for (size_t i = 0; i < TILED[t]; ++i) {
            if (at(t, e)[i] != value(il, t, e, i)) return false;
        }
        return true;
    }
    bool untouched(int t, int e) {
        for (size_t i = 0; i < TILED[t]; ++i) {
            if (at(t, e)[i] != 0xee) return false;
        }
        return true;
    }
};

using loader = llama_moe_layer_loader;

static std::vector<loader::job> jobs(int fd, int il, bank & b, int run) {
    std::vector<loader::job> res;
    for (int e = 0; e < N_EXP; e += run) {
        for (int t = 0; t < 2; ++t) {
            res.push_back({ fd, il*LAYER + (t ? STRIDE[0]*N_EXP : 0) + e*STRIDE[t], STRIDE[t], TILED[t], e, std::min(run, N_EXP - e), b.at(t, e), t });
        }
    }
    return res;
}

int main(int argc, char ** argv) {
    const std::string path = std::string(argc > 1 ? argv[1] : ".") + "/load.bin";
    {
        std::vector<uint8_t> file(LAYER*N_LAYER, 0);
        for (int il = 0; il < N_LAYER; ++il) for (int t = 0; t < 2; ++t) for (int e = 0; e < N_EXP; ++e) {
            uint8_t * p = file.data() + il*LAYER + (t ? STRIDE[0]*N_EXP : 0) + e*STRIDE[t];
            for (size_t i = 0; i < TILED[t]; ++i) p[i] = value(il, t, e, i);
        }
        FILE * f = fopen(path.c_str(), "wb");
        CHECK(f && fwrite(file.data(), 1, file.size(), f) == file.size());
        fclose(f);
    }
    const int fd  = open(path.c_str(), O_RDONLY);
    const int bad = open(path.c_str(), O_WRONLY); // reads fail
    CHECK(fd >= 0 && bad >= 0);
    const std::vector<uint8_t> all(N_EXP, 1);
    const size_t buf = 4*3*ALIGN;

    // every layer in turn into two halves, the next one started while the current one is checked
    for (int run : {1, 3, 4}) for (int threads : {1, 8}) {
        bank b[2];
        loader l(threads, buf, ALIGN, [](const loader::job &) { CHECK(false); });
        CHECK(l.ok() && l.layer() == -1);
        l.start(0, jobs(fd, 0, b[0], run));
        for (int il = 0; il < 10*N_LAYER; ++il) {
            CHECK(l.layer() == il % N_LAYER);
            l.need(all);
            l.need(all); // again, for a second tensor of the same ids
            l.start((il + 1) % N_LAYER, jobs(fd, (il + 1) % N_LAYER, b[(il + 1) % 2], run));
            for (int t = 0; t < 2; ++t) for (int e = 0; e < N_EXP; ++e) CHECK(b[il % 2].right(il % N_LAYER, t, e));
        }
        l.cancel();
        CHECK(l.layer() == -1 && l.n_failed == 0 && l.bytes >= 10*N_LAYER*LAYER);
    }

    // only some experts are needed: they are there, and reads of others are dropped (one thread, so most are still queued)
    {
        size_t read = 0;
        for (int i = 0; i < 20; ++i) {
            bank b;
            loader l(1, buf, ALIGN, [](const loader::job &) { CHECK(false); });
            std::vector<uint8_t> used(N_EXP, 0);
            used[N_EXP - 1] = used[17] = 1;
            l.start(2, jobs(fd, 2, b, 1));
            l.need(used);
            CHECK(b.right(2, 0, 17) && b.right(2, 1, 17) && b.right(2, 0, N_EXP - 1) && b.right(2, 1, N_EXP - 1));
            l.cancel();
            read += l.bytes;
            for (int t = 0; t < 2; ++t) for (int e = 0; e < N_EXP; ++e) CHECK(b.right(2, t, e) || b.untouched(t, e));
        }
        CHECK(read < 20*LAYER);
    }

    // nothing is written after cancel() or start(), nor after the loader is gone, at any moment of the load
    for (int i = 0; i < 300; ++i) {
        bank b, other;
        {
            loader l(8, buf, ALIGN, [](const loader::job &) { CHECK(false); });
            l.start(1, jobs(fd, 1, b, 4));
            std::this_thread::sleep_for(std::chrono::microseconds(i*3));
            if (i % 3 == 0) l.cancel();
            if (i % 3 == 1) l.start(3, jobs(fd, 3, other, 4));
            if (i % 3 != 2) {
                const std::vector<uint8_t> before = b.mem;
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                CHECK(before == b.mem);
            }
        }
    }

    // a failed read is written by the fallback, and waited for; a job larger than the buffer too
    for (int kind = 0; kind < 2; ++kind) {
        bank b;
        std::atomic<int> n{0};
        loader l(4, kind == 0 ? buf : ALIGN, ALIGN, [&](const loader::job & j) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            for (int k = 0; k < j.n; ++k) for (size_t i = 0; i < j.tiled; ++i) j.dst[k*j.tiled + i] = value(4, j.tensor, j.first + k, i);
            n++;
        });
        auto js = jobs(kind == 0 ? bad : fd, 4, b, 4);
        const int nj = (int) js.size();
        l.start(4, std::move(js));
        l.need(all);
        for (int t = 0; t < 2; ++t) for (int e = 0; e < N_EXP; ++e) CHECK(b.right(4, t, e));
        l.cancel();
        CHECK(n == nj && l.n_failed == (uint64_t) nj && l.bytes == 0);
    }

    close(fd); close(bad); remove(path.c_str());
    printf(fails ? "%d checks failed\n" : "loader: ok\n", fails);
    return fails != 0;
}
