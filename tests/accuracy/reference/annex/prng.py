"""xoshiro256** 1.0, SplitMix64 and the 2^128 jump, transcribed from Blackman & Vigna's reference C code
(prng.di.unimi.it: xoshiro256starstar.c, splitmix64.c) in Python integers (Proving scientific accuracy §3.3.3).
Integers are compared exactly, as decimal strings."""
import json, sys

M = (1 << 64) - 1


def rotl(x, k):
    return ((x << k) | (x >> (64 - k))) & M


def splitmix64(state):
    state = (state + 0x9E3779B97F4A7C15) & M
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
    return state, z ^ (z >> 31)


class Xoshiro:
    def __init__(self, s):
        self.s = list(s)

    def next(self):
        s = self.s
        result = (rotl((s[1] * 5) & M, 7) * 9) & M
        t = (s[1] << 17) & M
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 45)
        return result

    def jump(self):
        JUMP = [0x180EC6D33CFD0ABA, 0xD5A61266F0C9392C, 0xA9582618E03FC9AA, 0x39ABDC4529B1661C]
        t = [0, 0, 0, 0]
        for j in JUMP:
            for b in range(64):
                if j & (1 << b):
                    t = [a ^ c for a, c in zip(t, self.s)]
                self.next()
        self.s = t


def seed_state(seed):
    st, out = seed & M, []
    for _ in range(4):
        st, z = splitmix64(st)
        out.append(z)
    if not any(out):
        out = [0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0x2545F4914F6CDD1D]
    return out


def bounded(g, n):
    limit = (M // n) * n
    while True:
        x = g.next()
        if x < limit:
            return x % n


def one(item, c):
    if item == "splitmix64":
        st, out = int(c["seed"]), []
        for _ in range(c["n"]):
            st, z = splitmix64(st)
            out.append(str(z))
        return [str(v) for v in seed_state(int(c["seed"]))] + out
    g = Xoshiro([int(v) for v in c["state"]])
    if item == "jump":
        out = []
        for _ in range(c["jumps"]):
            g.jump()
            out += [str(v) for v in g.s]
        return out + [str(g.next()) for _ in range(4)]
    out = [str(g.next()) for _ in range(c["n"])]
    out += [repr((g.next() >> 11) * (1.0 / 9007199254740992.0)) for _ in range(c["n"])]
    out += [str(bounded(g, int(n))) for n in c["bounds"]]
    return out


d = json.load(sys.stdin)
print(json.dumps({"results": [one(d["item"], c) for c in d["cases"]]}))
