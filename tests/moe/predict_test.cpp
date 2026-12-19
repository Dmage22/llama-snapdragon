// llama-moe-predict.h: the counts of LLAMA_MOE_PREDICT (patch 0014), see tests/README.md
#include "llama-moe-predict.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>

static int fails = 0;
#define CHECK(x) do { if (!(x)) { printf("%s:%d: %s\n", __FILE__, __LINE__, #x); fails++; } } while (0)

int main() {
    llama_moe_predict_stats st;

    // 16 predicted, best first: picks 0..7 at ranks 0, 2, 9, 13, absent x4
    const int32_t pred[16] = { 10, 99, 11, 98, 97, 96, 95, 94, 93, 12, 92, 91, 90, 13, 89, 88 };
    const int32_t picks[8] = { 10, 11, 12, 13, 50, 51, 52, 53 };
    const uint8_t missed[8] = { 0, 1, 1, 0, 1, 0, 0, 0 }; // 11 (rank 2), 12 (rank 9), 50 (absent)
    st.add(3, pred, 16, picks, missed, 8);
    CHECK(st.layers.size() == 4 && st.layers[0].tokens == 0 && st.layers[3].tokens == 1);
    const auto & c = st.layers[3];
    CHECK(c.picks == 8 && c.misses == 3);
    CHECK(c.hit[0] == 2 && c.hit[1] == 3 && c.hit[2] == 4);           // @8: 10, 11; @12: +12; @16: +13
    CHECK(c.miss_hit[0] == 1 && c.miss_hit[1] == 2 && c.miss_hit[2] == 2); // @8: 11; @12: +12

    // fewer predictions than 16 count only those
    st.add(5, pred, 8, picks, missed, 8);
    CHECK(st.layers[5].hit[0] == 2 && st.layers[5].hit[2] == 2 && st.layers[5].miss_hit[2] == 1);

    const auto t = st.total();
    CHECK(t.tokens == 2 && t.picks == 16 && t.misses == 6 && t.hit[2] == 6 && t.miss_hit[0] == 2);
    CHECK(st.tokens() == 1);

    char buf[256];
    llama_moe_predict_stats::format(c, 1, buf, sizeof(buf));
    printf("%s\n", buf);
    CHECK(strcmp(buf, "1 tokens, recall@8/12/16 25.0/37.5/50.0 %, miss-recall 33.3/66.7/66.7 % (3.00 misses a step)") == 0);

    // random: a perfect prediction recalls everything, recall grows with k
    std::mt19937 rng(1);
    llama_moe_predict_stats r;
    for (int tok = 0; tok < 1000; ++tok) {
        int32_t p[16], s[8];
        uint8_t m[8];
        std::vector<int32_t> perm(256);
        for (int i = 0; i < 256; ++i) perm[i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < 16; ++i) p[i] = perm[i];
        std::shuffle(perm.begin(), perm.begin() + 24, rng); // the picks among the first 24 of the old order
        for (int j = 0; j < 8; ++j) { s[j] = perm[j]; m[j] = rng() & 1; }
        r.add(tok % 40, p, 16, s, m, 8);
        llama_moe_predict_stats one;
        one.add(0, s, 8, s, m, 8);
        CHECK(one.layers[0].hit[0] == 8 && one.layers[0].miss_hit[0] == one.layers[0].misses);
    }
    const auto rt = r.total();
    CHECK(rt.tokens == 1000 && r.tokens() == 25 && rt.hit[0] <= rt.hit[1] && rt.hit[1] <= rt.hit[2] && rt.miss_hit[2] <= rt.misses);
    llama_moe_predict_stats::format(rt, r.tokens(), buf, sizeof(buf));
    printf("random: %s\n", buf);

    printf("%s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
