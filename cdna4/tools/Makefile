ARCH ?= gfx950

cu_query: cu_query.hip
	hipcc --offload-arch=$(ARCH) -O2 -std=c++17 -o $@ $<

clean:
	rm -f cu_query

.PHONY: clean
