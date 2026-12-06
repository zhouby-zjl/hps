CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wno-deprecated-declarations
LDLIBS = -lcrypto

all: powerpath rng_test

powerpath: powerpath.cpp cpython_rng.hpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDLIBS)

rng_test: rng_test.cpp cpython_rng.hpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDLIBS)

check: rng_test
	python3 bench/rng_expected.py
	./rng_test rng-expected.json

clean:
	rm -f powerpath rng_test

.PHONY: all check clean
