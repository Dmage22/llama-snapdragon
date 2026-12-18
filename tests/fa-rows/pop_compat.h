// fa_pop_tile before the phone's fix (lsd a3efe78) took the queue only and always popped up to a sentinel;
// since, it takes whether the tile came from a list. build.sh defines FA_POP_HAS_ROWS for the source it cut.
#pragma once
#ifdef FA_POP_HAS_ROWS
#define POP_TILE(q, rows) fa_pop_tile((q), (rows))
#else
#define POP_TILE(q, rows) fa_pop_tile((q))
#endif
