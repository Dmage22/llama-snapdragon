"""summary.py <chunks> <control> <run>...: reads <run>.f32 (LLAMA_KLD_DUMP: per-token KLD, raw f32, chunk by chunk) in this folder.
Mean KLD per run and per chunk, and each run minus the control token by token, with the standard error from blocks of 256 tokens
(neighbouring tokens are not independent). Plain Python 3."""
import math, struct, sys
chunks, names = int(sys.argv[1]), sys.argv[2:]
D = {}
for n in names:
    b = open(n + '.f32', 'rb').read(); D[n] = struct.unpack('<%df' % (len(b) // 4), b)
N = len(D[names[0]]); assert all(len(v) == N for v in D.values()) and N % chunks == 0, {n: len(v) for n, v in D.items()}
per = N // chunks
def stat(x):
    m = sum(x) / len(x)
    bl = [sum(x[c * per + i:c * per + i + 256]) / 256 for c in range(chunks) for i in range(0, per - 255, 256)]
    mb = sum(bl) / len(bl)
    return m, math.sqrt(sum((v - mb) ** 2 for v in bl) / (len(bl) - 1) / len(bl))
print('%d tokens scored; mean KLD +- se (blocks), then each chunk, median, 99 %%' % N)
for n in names:
    m, se = stat(D[n]); s = sorted(D[n])
    print('%-8s %.5f +- %.5f | %s | %.5f %.4f' % (n, m, se, ' '.join('%.5f' % (sum(D[n][c * per:(c + 1) * per]) / per) for c in range(chunks)), s[N // 2], s[N * 99 // 100]))
print('minus ' + names[0] + ': mean +- se (blocks), then each chunk')
for n in names[1:]:
    d = [a - b for a, b in zip(D[n], D[names[0]])]; m, se = stat(d)
    print('%-8s %+.5f +- %.5f (%.1f se) | %s' % (n, m, se, m / se if se else 0, ' '.join('%+.5f' % (sum(d[c * per:(c + 1) * per]) / per) for c in range(chunks))))
