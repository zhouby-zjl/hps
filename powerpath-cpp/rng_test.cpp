// Verify cpython_rng.hpp against CPython outputs emitted by rng_expected.py.
// Parses the JSON with a minimal extractor (the file structure is fixed).
#include "cpython_rng.hpp"
#include <fstream>
#include <iostream>
#include <regex>
#include <sstream>
#include <string>

static std::string read_all(const std::string &path) {
    std::ifstream fh(path);
    std::ostringstream ss;
    ss << fh.rdbuf();
    return ss.str();
}

static std::vector<uint64_t> extract_numbers(const std::string &block) {
    std::vector<uint64_t> out;
    static const std::regex num("-?\\d+");
    for (std::sregex_iterator it(block.begin(), block.end(), num), end; it != end; ++it)
        out.push_back(std::stoull(it->str()));
    return out;
}

int main(int argc, char **argv) {
    std::string text = read_all(argv[1]);
    long mismatches = 0, checks = 0;

    // int streams: {"seed": S, "words": [...]}
    static const std::regex int_re("\\{\"seed\": (\\d+), \"words\": \\[([\\d, ]+)\\]");
    for (std::sregex_iterator it(text.begin(), text.end(), int_re), end; it != end; ++it) {
        uint64_t seed = std::stoull((*it)[1]);
        auto expected = extract_numbers((*it)[2]);
        auto r = CPythonRandom::from_int(seed);
        for (uint64_t w : expected) {
            checks++;
            if (r.getrandbits(32) != w) mismatches++;
        }
    }

    // string streams
    static const std::regex str_re("\\{\"seed\": \"([^\"]+)\", \"words\": \\[([\\d, ]+)\\]");
    for (std::sregex_iterator it(text.begin(), text.end(), str_re), end; it != end; ++it) {
        std::string seed = (*it)[1];
        auto expected = extract_numbers((*it)[2]);
        auto r = CPythonRandom::from_string(seed);
        for (uint64_t w : expected) {
            checks++;
            if (r.getrandbits(32) != w) mismatches++;
        }
    }

    // shuffles: {"node": N, "dst": D, "k": K, "result": [...]}
    static const std::regex shuf_re("\\{\"node\": (\\d+), \"dst\": (\\d+), \"k\": (\\d+), \"result\": \\[([\\d, ]*)\\]");
    for (std::sregex_iterator it(text.begin(), text.end(), shuf_re), end; it != end; ++it) {
        int node = std::stoi((*it)[1]), dst = std::stoi((*it)[2]), k = std::stoi((*it)[3]);
        auto expected = extract_numbers((*it)[4]);
        auto r = CPythonRandom::from_string("20240501-" + std::to_string(node) + "-" + std::to_string(dst));
        std::vector<uint64_t> idx(k);
        for (int i = 0; i < k; i++) idx[i] = i;
        r.shuffle(idx);
        checks++;
        if (idx.size() != expected.size() ||
            !std::equal(idx.begin(), idx.end(), expected.begin())) mismatches++;
    }

    // randranges: {"node": N, "dst": D, "n": M, "result": R}
    static const std::regex rr_re("\\{\"node\": (\\d+), \"dst\": (\\d+), \"n\": (\\d+), \"result\": (\\d+)\\}");
    for (std::sregex_iterator it(text.begin(), text.end(), rr_re), end; it != end; ++it) {
        int node = std::stoi((*it)[1]), dst = std::stoi((*it)[2]), n = std::stoi((*it)[3]);
        uint64_t expected = std::stoull((*it)[4]);
        auto r = CPythonRandom::from_string("20240501-size-" + std::to_string(node) + "-" + std::to_string(dst));
        checks++;
        if ((uint64_t)r.randrange(n) != expected) mismatches++;
    }

    std::cout << "rng clone: " << checks << " checks, " << mismatches << " mismatches\n";
    return mismatches ? 1 : 0;
}
