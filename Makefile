CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fPIC -fopenmp -Iinclude

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LIBEXT := dylib
else
    LIBEXT := so
endif

all: libaura.$(LIBEXT) bench_aura

libaura.$(LIBEXT): src/aura.cpp src/aura_sci.cpp src/aura_physics.cpp src/aura_v06.cpp src/aura_v07_biomed.cpp src/aura_v08_render.cpp src/aura_v09_quant.cpp src/aura_v10_rapids.cpp src/aura_v11_zk.cpp src/aura_v12_video.cpp src/aura_v13_net5g.cpp src/aura_v14_robotics.cpp include/aura.h
	$(CXX) $(CXXFLAGS) -shared -o $@ src/aura.cpp src/aura_sci.cpp src/aura_physics.cpp src/aura_v06.cpp src/aura_v07_biomed.cpp src/aura_v08_render.cpp src/aura_v09_quant.cpp src/aura_v10_rapids.cpp src/aura_v11_zk.cpp src/aura_v12_video.cpp src/aura_v13_net5g.cpp src/aura_v14_robotics.cpp

bench_aura: tests/bench_aura.cpp libaura.$(LIBEXT)
	$(CXX) $(CXXFLAGS) -Wl,-rpath,'$$ORIGIN' -o $@ tests/bench_aura.cpp -L. -laura

test: bench_aura
	./bench_aura

clean:
	rm -f libaura.$(LIBEXT) bench_aura
