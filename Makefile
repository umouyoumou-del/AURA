CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fPIC -fopenmp -Wall -Wextra -Wno-uninitialized -Wno-maybe-uninitialized -Iinclude

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LIBEXT := dylib
    LDFLAGS_DL :=
else
    LIBEXT := so
    LDFLAGS_DL := -ldl -pthread
endif

SRCS := \
	src/aura.cpp \
	src/aura_sci.cpp \
	src/aura_physics.cpp \
	src/aura_v06.cpp \
	src/aura_v07_biomed.cpp \
	src/aura_v08_render.cpp \
	src/aura_v09_quant.cpp \
	src/aura_v10_rapids.cpp \
	src/aura_v11_zk.cpp \
	src/aura_v12_video.cpp \
	src/aura_v13_net5g.cpp \
	src/aura_v14_robotics.cpp \
	src/aura_v15_pro.cpp \
	src/aura_v16_ultra.cpp \
	src/aura_v17_apex.cpp \
	src/aura_v18_zenith.cpp \
	src/aura_v19_npu.cpp \
	src/aura_v20_runtime.cpp \
	src/aura_v21_ling3_int4.cpp \
	src/aura_v22_deepgemm.cpp

OBJS := $(patsubst src/%.cpp,build/%.o,$(SRCS))

TEST_SUITES := \
	test_sci.py \
	test_physics.py \
	test_v06_industrial.py \
	test_biomed.py \
	test_init_ae_ctrl.py \
	test_render.py \
	test_quant.py \
	test_rapids.py \
	test_zk.py \
	test_video.py \
	test_net5g.py \
	test_robotics.py \
	test_v15_pro.py \
	test_init_ae_orchestration.py \
	test_v16_ultra.py \
	test_v17_apex.py \
	test_v18_zenith.py \
	test_v19_npu_hal.py \
	test_v20_flagship.py \
	test_v21_ling3_int4.py \
	test_v22_deepgemm.py

.PHONY: all ctrl test test-all clean

all: libaura.$(LIBEXT) bench_aura

build/%.o: src/%.cpp include/aura.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

libaura.$(LIBEXT): $(OBJS)
	$(CXX) $(CXXFLAGS) -shared -o $@ $(OBJS) $(LDFLAGS_DL)

bench_aura: tests/bench_aura.cpp libaura.$(LIBEXT)
	$(CXX) $(CXXFLAGS) -Wl,-rpath,'$$ORIGIN' -o $@ tests/bench_aura.cpp -L. -laura

AETHER_BIN ?= $(CURDIR)/../tmp_go/aether
AETHER_REPO ?= $(CURDIR)/../gh_repo
GO_BIN ?= /home/spark/go-sdk/go/bin/go

ctrl:
	@rm -rf ctrl_bridge/_build && mkdir -p ctrl_bridge/_build
	$(AETHER_BIN) emit init.ae > ctrl_bridge/_build/aura_init_gen.go
	@cp ctrl_bridge/export.go ctrl_bridge/_build/export.go
	@printf 'module aura_ctrl\n\ngo 1.22\n\nrequire aether v0.0.0\n\nreplace aether => %s\n' "$(AETHER_REPO)" > ctrl_bridge/_build/go.mod
	cd ctrl_bridge/_build && CGO_ENABLED=1 $(GO_BIN) build -mod=mod -buildmode=c-shared -o ../../libaura_ctrl.$(LIBEXT) .
	@rm -rf ctrl_bridge/_build

test: bench_aura
	./bench_aura

clean:
	rm -rf build libaura.$(LIBEXT) bench_aura

test-all: libaura.$(LIBEXT)
	@for t in $(TEST_SUITES); do \
		echo ">>> Running tests/$$t"; \
		python3 tests/$$t > /dev/null || exit 1; \
	done
	@echo "ALL 21 AURA v2.2 DEEPGEMM VERIFICATION SUITES PASSED!"
