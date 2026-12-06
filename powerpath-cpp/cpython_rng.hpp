// Bit-exact clone of CPython's random.Random for the methods PowerPath uses.
// Reproduces Modules/_randommodule.c (MT19937, init_by_array seeding) and
// Lib/random.py (seed-from-int, seed-from-str via SHA-512, getrandbits,
// _randbelow_with_getrandbits, shuffle, randrange, choice).
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <openssl/sha.h>

class CPythonRandom {
public:
    CPythonRandom() { seed_int(0); }

private:
    struct NoSeedTag {};
    explicit CPythonRandom(NoSeedTag) {}  // state set by init_by_array below

public:
    static CPythonRandom from_int(uint64_t seed) {
        CPythonRandom r(NoSeedTag{});
        r.seed_int(seed);
        return r;
    }

    static CPythonRandom from_string(const std::string &seed) {
        // CPython random.seed(str) (version 2):
        //   a = int.from_bytes(a.encode() + _sha512(a.encode()).digest(), 'big')
        // then the int is split into 32-bit limbs, least significant first.
        uint8_t digest[SHA512_DIGEST_LENGTH];
        SHA512(reinterpret_cast<const uint8_t *>(seed.data()), seed.size(), digest);
        const size_t L = seed.size() + SHA512_DIGEST_LENGTH;
        const size_t n_limbs = (L + 3) / 4;
        // Byte b of the virtual concatenation seed||digest.
        auto byte_at = [&](size_t b) -> uint8_t {
            return b < seed.size()
                       ? (uint8_t)seed[b]
                       : digest[b - seed.size()];
        };
        CPythonRandom r(NoSeedTag{});
        if (n_limbs <= 64) {  // stack path, covers all short seed strings
            uint32_t limbs[64];
            for (size_t j = 0; j < n_limbs; j++) {
                const size_t hi = L - 4 * j;               // exclusive
                const size_t lo = (hi >= 4) ? hi - 4 : 0;  // inclusive
                uint32_t v = 0;
                for (size_t b = lo; b < hi; b++)
                    v = (v << 8) | byte_at(b);
                limbs[j] = v;
            }
            r.init_by_array(limbs, n_limbs);
        } else {
            std::vector<uint32_t> limbs(n_limbs, 0);
            for (size_t j = 0; j < n_limbs; j++) {
                const size_t hi = L - 4 * j;
                const size_t lo = (hi >= 4) ? hi - 4 : 0;
                uint32_t v = 0;
                for (size_t b = lo; b < hi; b++)
                    v = (v << 8) | byte_at(b);
                limbs[j] = v;
            }
            r.init_by_array(limbs.data(), limbs.size());
        }
        return r;
    }

    void seed_int(uint64_t seed) {
        uint32_t limbs[2];
        size_t n = 0;
        if (seed == 0) {
            limbs[0] = 0;
            n = 1;
        } else {
            while (seed) {
                limbs[n++] = (uint32_t)(seed & 0xffffffffu);
                seed >>= 32;
            }
        }
        init_by_array(limbs, n);
    }

    uint32_t genrand_int32() {
        static const uint32_t mag01[2] = {0x0u, 0x9908b0dfu};
        if (index_ >= N) {
            int kk;
            for (kk = 0; kk < N - M; kk++) {
                uint32_t y = (mt_[kk] & 0x80000000u) | (mt_[kk + 1] & 0x7fffffffu);
                mt_[kk] = mt_[kk + M] ^ (y >> 1) ^ mag01[y & 1u];
            }
            for (; kk < N - 1; kk++) {
                uint32_t y = (mt_[kk] & 0x80000000u) | (mt_[kk + 1] & 0x7fffffffu);
                mt_[kk] = mt_[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 1u];
            }
            uint32_t y = (mt_[N - 1] & 0x80000000u) | (mt_[0] & 0x7fffffffu);
            mt_[N - 1] = mt_[M - 1] ^ (y >> 1) ^ mag01[y & 1u];
            index_ = 0;
        }
        uint32_t y = mt_[index_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }

    // CPython _random.Random.getrandbits(k): words are generated low-order
    // first; each word is genrand_int32() truncated to the remaining bits.
    uint64_t getrandbits(int k) {
        if (k == 0) return 0;
        uint64_t result = 0;
        int shift = 0;
        while (k > 0) {
            uint32_t r = genrand_int32();
            if (k < 32) {
                result |= (uint64_t)(r >> (32 - k)) << shift;
            } else {
                result |= (uint64_t)r << shift;
            }
            shift += 32;
            k -= 32;
        }
        return result;
    }

    uint64_t randbelow(uint64_t n) {
        int k = 0;
        uint64_t t = n;
        while (t) { k++; t >>= 1; }  // n.bit_length()
        uint64_t r = getrandbits(k);
        while (r >= n) r = getrandbits(k);
        return r;
    }

    long randrange(long n) { return (long)randbelow((uint64_t)n); }

    template <typename T>
    T choice(const std::vector<T> &seq) { return seq[randbelow(seq.size())]; }

    template <typename T>
    void shuffle(std::vector<T> &x) {
        for (size_t i = x.size() - 1; i >= 1; i--) {
            size_t j = randbelow(i + 1);
            std::swap(x[i], x[j]);
        }
    }

private:
    static constexpr int N = 624;
    static constexpr int M = 397;
    uint32_t mt_[N];
    int index_ = N;

    void init_genrand(uint32_t s) {
        mt_[0] = s;
        for (int i = 1; i < N; i++)
            mt_[i] = 1812433253u * (mt_[i - 1] ^ (mt_[i - 1] >> 30)) + (uint32_t)i;
        index_ = N;
    }

    void init_by_array(const uint32_t *key, size_t key_length) {
        init_genrand(19650218u);
        int i = 1, j = 0;
        size_t k = (key_length > (size_t)N) ? key_length : (size_t)N;
        for (; k; k--) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525u)) +
                     key[j] + (uint32_t)j;
            i++;
            j++;
            if (i >= N) { mt_[0] = mt_[N - 1]; i = 1; }
            if ((size_t)j >= key_length) j = 0;
        }
        for (k = N - 1; k; k--) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941u)) -
                     (uint32_t)i;
            i++;
            if (i >= N) { mt_[0] = mt_[N - 1]; i = 1; }
        }
        mt_[0] = 0x80000000u;
    }
};
