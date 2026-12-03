CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fPIC -fopenmp -Iinclude

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LIBEXT := dylib
else
    LIBEXT := so
endif

all: libaura.$(LIBEXT) bench_aura

libaura.$(LIBEXT): src/aura.cpp src/aura_sci.cpp src/aura_physics.cpp src/aura_v06.cpp src/aura_v07_biomed.cpp src/aura_v08_render.cpp src/aura_v09_quant.cpp src/aura_v10_rapids.cpp src/aura_v11_zk.cpp src/aura_v12_video.cpp src/aura_v13_net5g.cpp src/aura_v14_robotics.cpp src/aura_v15_pro.cpp src/aura_v16_ultra.cpp src/aura_v17_apex.cpp src/aura_v18_zenith.cpp src/aura_v19_npu.cpp include/aura.h
	$(CXX) $(CXXFLAGS) -shared -o $@ src/aura.cpp src/aura_sci.cpp src/aura_physics.cpp src/aura_v06.cpp src/aura_v07_biomed.cpp src/aura_v08_render.cpp src/aura_v09_quant.cpp src/aura_v10_rapids.cpp src/aura_v11_zk.cpp src/aura_v12_video.cpp src/aura_v13_net5g.cpp src/aura_v14_robotics.cpp src/aura_v15_pro.cpp src/aura_v16_ultra.cpp src/aura_v17_apex.cpp src/aura_v18_zenith.cpp src/aura_v19_npu.cpp -ldl

bench_aura: tests/bench_aura.cpp libaura.$(LIBEXT)
	$(CXX) $(CXXFLAGS) -Wl,-rpath,'$$ORIGIN' -o $@ tests/bench_aura.cpp -L. -laura

test: bench_aura
	./bench_aura

clean:
	rm -f libaura.$(LIBEXT) bench_aura

test-all: libaura.$(LIBEXT)
	@for t in test_sci.py test_physics.py test_v06_industrial.py test_biomed.py test_init_ae_ctrl.py test_render.py test_quant.py test_rapids.py test_zk.py test_video.py test_net5g.py test_robotics.py test_v15_pro.py test_init_ae_orchestration.py test_v16_ultra.py test_v17_apex.py test_v18_zenith.py test_v19_npu_hal.py; do \
		echo ">>> Running tests/$$t"; \
		python3 tests/$$t > /dev/null || exit 1; \
	done
	@echo "ALL 18 AURA v1.9 NPU-HAL VERIFICATION SUITES PASSED!"
