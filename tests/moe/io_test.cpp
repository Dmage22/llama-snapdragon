// Tests of patch 0001's MoE cache reader helpers (src/llama-moe-cache-io.h), off the phone: where the direct-I/O
// pieces end (R25-llama-moe-1), the tiles header (-6), and the claim on the tiles file's temporary file (-3, -8).
// Build: tests/run.sh, or  g++ -std=c++17 -O1 -I<tree>/src io_test.cpp  ; run with a scratch folder as argument.
#include "llama-moe-cache-io.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>

static int bad = 0;
static void expect(bool ok, const char * what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    bad += !ok;
}

// the reader's piece loop (upload()) over a range of n_experts experts of unit bytes, the first at expert first,
// the tensor at file offset file_offs: how many pieces end inside an expert, and whether every read fits its slot
static void pieces(size_t unit, size_t n_experts, size_t file_offs, size_t slot_size, size_t align, size_t & inside, size_t & n, bool & fits) {
    inside = n = 0;
    fits = true;
    const size_t r_offs = 3 * unit, r_size = n_experts * unit;
    for (size_t done = 0; done < r_size; ) {
        const size_t offs = file_offs + r_offs + done;
        const size_t skew = offs & (align - 1);
        const size_t k    = llama_moe_cache_piece(r_offs + done, r_size - done, skew, slot_size, unit);
        fits = fits && llama_moe_pad(skew + k, align) <= slot_size && k > 0;
        done += k;
        n++;
        inside += (r_offs + done) % unit != 0;
    }
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    const size_t MiB = 1024 * 1024, align = 4096, base = 2 * MiB;

    // R25-llama-moe-1: every piece ends at an expert boundary, for experts smaller and larger than 2 MiB
    struct c { const char * what; size_t unit, n_experts, file_offs; };
    for (const c & k : { c{ "Qwen4-size expert (571 KiB), 4 together", 584800, 4, 123456 * 32 },
                         c{ "expert of 2 MiB - 2 KiB, file offset 3 KiB into a block", base - 2048, 2, 4096 * 10 + 3072 },
                         c{ "expert of 4.4 MiB (GPT-OSS-size), 2 together", 4406400, 2, 4096 * 7 + 32 },
                         c{ "expert of 9 MiB + 100 bytes, 3 together", 9 * MiB + 100, 3, 4096 * 3 + 100 } }) {
        // the slot as the reader sizes it for a tiled destination (a pre-tiled slice a little larger than raw)
        const size_t slot = llama_moe_cache_slot_size(base, true, k.unit, k.unit + k.unit / 8, align, 4096);
        size_t inside, n;
        bool fits;
        pieces(k.unit, k.n_experts, k.file_offs, slot, align, inside, n, fits);
        char what[256];
        snprintf(what, sizeof(what), "pieces: %-56s slot %.2f MiB, %zu pieces, %zu end inside an expert, reads fit: %s",
                 k.what, slot / (double) MiB, n, inside, fits ? "yes" : "NO");
        expect(inside == 0 && fits && slot % align == 0, what);
    }
    // an untiled destination keeps the 2 MiB slots
    expect(llama_moe_cache_slot_size(base, false, 9 * MiB, 0, align, 4096) == base, "slot: 2 MiB when the destination is not tiled");

    // R25-llama-moe-6: the header holds every entry whole, whatever their number
    for (size_t n : { 1, 28, 29, 120 }) {
        std::vector<llama_moe_tiles_entry> e(n);
        for (size_t i = 0; i < n; ++i) {
            e[i] = { "blk." + std::to_string(i) + ".ffn_down_exps.weight", 23, 2048, 512, 128, 1, 2, 4096, 0, 5, 6 };
            e[i].offs = 1000 + i;
        }
        const auto h = llama_moe_tiles_header(1, e, 4096);
        // the last entry's last field (the file size) is where the format says
        const size_t last = 24 + (n - 1) * LLAMA_MOE_TILES_ENTRY;
        uint64_t offs = 0, fsize = 0;
        memcpy(&offs, h.data() + last + 64 + 8 + 6 * 8, 8);
        memcpy(&fsize, h.data() + last + 64 + 8 + 8 * 8, 8);
        char what[160];
        snprintf(what, sizeof(what), "header: %3zu entries of %d bytes in %zu (%s), the last entry whole", n, LLAMA_MOE_TILES_ENTRY, h.size(),
                 h.size() == llama_moe_tiles_header_size(n, 4096) ? "its size" : "NOT its size");
        expect(h.size() % 4096 == 0 && h.size() >= 24 + n * LLAMA_MOE_TILES_ENTRY && offs == 1000 + n - 1 && fsize == 6, what);
    }

#if defined(__linux__)
    // R25-llama-moe-3, -8: the claim on <path>.tmp
    const std::string path = dir + "/r25-test.htp-tiles", tmp = path + ".tmp";
    auto write_file = [](const std::string & p, size_t n) { FILE * f = fopen(p.c_str(), "wb"); std::string s(n, 'x'); fwrite(s.data(), 1, n, f); fclose(f); };
    auto exists = [](const std::string & p) { struct stat sb; return stat(p.c_str(), &sb) == 0; };
    unlink(path.c_str());
    unlink(tmp.c_str());

    std::string why;
    // more than the disk has: refused before a byte is written, nothing left behind
    int fd = llama_moe_tiles_claim(path, 1ull << 60, 0, why);
    expect(fd < 0 && !exists(tmp) && why.find("needs") != std::string::npos, ("claim: a build larger than the free space is refused at once: " + why).c_str());

    // a stale file and a killed build's leftover: both reclaimed, the room reserved
    write_file(path, 12345);
    write_file(tmp, 6789);
    fd = llama_moe_tiles_claim(path, 8 * MiB, 0, why);
    struct stat sb = {};
    const bool reserved = fd >= 0 && fstat(fd, &sb) == 0 && (uint64_t) sb.st_blocks * 512 >= 8 * MiB;
    expect(fd >= 0 && !exists(path) && sb.st_size == (off_t) (8 * MiB), "claim: the stale file goes first, the leftover is truncated, the file is sized");
    printf("     (blocks reserved by fallocate: %s)\n", reserved ? "yes" : "no, the filesystem does not support it");

    // a second build while the first holds it: refused, the first one's file untouched
    std::string why2;
    const int fd2 = llama_moe_tiles_claim(path, 8 * MiB, 0, why2);
    struct stat sb2 = {};
    expect(fd2 < 0 && why2 == "another process is writing it" && stat(tmp.c_str(), &sb2) == 0 && sb2.st_size == (off_t) (8 * MiB),
           ("claim: a second build is refused while the first writes: " + why2).c_str());
    // and the cleanup of a leftover leaves a build in progress alone
    llama_moe_tiles_clean_tmp(path);
    expect(exists(tmp), "clean: a temporary file being written is kept");
    close(fd);
    // once nobody holds it, it is a leftover
    llama_moe_tiles_clean_tmp(path);
    expect(!exists(tmp), "clean: a leftover nobody writes is removed");
    if (fd2 >= 0) {
        close(fd2);
    }
    unlink(tmp.c_str());
    unlink(path.c_str());
#endif

    printf(bad ? "FAIL: %d\n" : "all passed\n", bad);
    return bad != 0;
}
