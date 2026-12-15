// llama-moe-cache-place.h: where the banks of the MoE cache's spare slots go, see tests/README.md
#include "llama-moe-cache-place.h"
#include <cstdio>
#include <random>

static int fails = 0;
#define CHECK(x) do { if (!(x)) { printf("%s:%d: %s\n", __FILE__, __LINE__, #x); fails++; } } while (0)

// the most slots of the given bytes per bank, and the own buffer they need
static int most(const std::vector<size_t> & slot, const std::vector<size_t> & regions, int own, size_t & used) {
    int best = 0;
    for (int n = 1; n < 4000; ++n) {
        std::vector<size_t> b; std::vector<int> res;
        for (size_t s : slot) b.push_back(((n + 1)*s + 4095)/4096*4096);
        if (!llama_moe_cache_place(b, regions, own, res)) break; // more slots never fit where fewer don't
        best = n; used = 0;
        for (size_t i = 0; i < b.size(); ++i) if (res[i] == own) used += b[i];
    }
    return best;
}

int main() {
    const size_t MiB = 1024*1024;
    std::vector<int> res;
    CHECK(!llama_moe_cache_place({10}, {}, -1, res));
    CHECK(!llama_moe_cache_place({10, 10}, {15}, -1, res));
    CHECK(llama_moe_cache_place({10, 5}, {5, 10}, -1, res) && res[0] == 1 && res[1] == 0);
    // the large one goes in the own buffer when that lets two small ones share the free room
    CHECK(llama_moe_cache_place({9, 9, 10}, {18, 30}, 1, res) && res[0] == 0 && res[1] == 0 && res[2] == 1);

    // Qwen4-35B-A3B in llama-server: 0.5625 + 0.5625 + 0.625 MiB a slot, 363 MiB of which the small graphs get 69.3
    const std::vector<size_t> slot = { MiB*9/16, MiB*9/16, MiB*5/8 };
    const size_t idle = (size_t) (293.6*MiB);
    size_t used = 0;
    CHECK(most(slot, { idle }, -1, used) < 256);
    int n = most(slot, { idle, 176*MiB }, 1, used);
    printf("idle 293.6 MiB + up to 176: %d slots, %.1f MiB of its own\n", n, used/1048576.0);
    CHECK(n >= 256 && used <= 165*MiB);
    n = most(slot, { idle, 320*MiB }, 1, used);
    printf("idle 293.6 MiB + up to 320: %d slots, %.1f MiB of its own\n", n, used/1048576.0);
    CHECK(n >= 283);

    // against every placement, counted another way
    std::mt19937 rng(1);
    for (int it = 0; it < 20000; ++it) {
        const size_t nb = 1 + rng()%4, nr = 1 + rng()%4;
        std::vector<size_t> b(nb), r(nr);
        for (auto & x : b) x = 1 + rng()%20;
        for (auto & x : r) x = rng()%40;
        const int own = (int) (rng()%(nr + 1)) - 1;
        size_t total = 1, best = SIZE_MAX;
        for (size_t i = 0; i < nb; ++i) total *= nr;
        for (size_t c = 0; c < total; ++c) {
            std::vector<size_t> u(nr, 0);
            size_t k = c;
            for (size_t i = 0; i < nb; ++i, k /= nr) u[k%nr] += b[i];
            bool ok = true;
            for (size_t i = 0; i < nr; ++i) ok = ok && u[i] <= r[i];
            if (ok) best = std::min(best, own >= 0 ? u[own] : 0);
        }
        const bool got = llama_moe_cache_place(b, r, own, res);
        CHECK(got == (best != SIZE_MAX));
        if (got) {
            std::vector<size_t> u(nr, 0);
            for (size_t i = 0; i < nb; ++i) u[res[i]] += b[i];
            for (size_t i = 0; i < nr; ++i) CHECK(u[i] <= r[i]);
            CHECK((own >= 0 ? u[own] : 0) == best);
        }
        if (fails > 10) break;
    }
    printf("place: %s\n", fails == 0 ? "ok" : "FAILED");
    return fails != 0;
}
