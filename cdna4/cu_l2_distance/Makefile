ARCH ?= gfx950

l2_pointer_chase: l2_pointer_chase.hip
	hipcc --offload-arch=$(ARCH) -O2 -std=c++17 -o $@ $<

run: l2_pointer_chase
	python3 benchmark.py

plot:
	for p in plot_*.py; do python3 $$p; done

clean:
	rm -f l2_pointer_chase

.PHONY: run plot clean
