
CC      ?= cc
CFLAGS  += -std=gnu99 -O2 -g -Wall -Wextra -Iinclude -fopenmp
LDLIBS  := -lm -ldl -lpthread

BUILD   := build
PLUGDIR := $(BUILD)/plugins

CORE_SRC := src/core/registry.c src/core/llama2c_layout.c src/core/expert_cache.c src/core/gguf.c src/core/pipeline.c src/core/kv_cache.c src/core/kvpool.c src/core/matmul_opt.c src/core/attention_opt.c src/core/chat_template.c
CORE_OBJS := $(BUILD)/registry.o $(BUILD)/llama2c_layout.o $(BUILD)/expert_cache.o $(BUILD)/gguf.o $(BUILD)/pipeline.o $(BUILD)/kv_cache.o $(BUILD)/kvpool.o $(BUILD)/matmul_opt.o $(BUILD)/attention_opt.o $(BUILD)/chat_template.o
OPT_OBJS  := $(BUILD)/attention_opt.o
HELP_OBJS := $(BUILD)/llama2c_layout.o $(BUILD)/expert_cache.o $(BUILD)/gguf.o $(BUILD)/kv_cache.o $(BUILD)/kvpool.o $(BUILD)/matmul_opt.o $(BUILD)/attention_opt.o $(BUILD)/chat_template.o
PLUGINS  := kernel_ref kernel_sse2 kernel_avx2 kernel_avx512 model_llama2c model_moesyn model_mla model_moe_gguf tok_byte tok_bpe tok_gguf sampler_basic loop_generate bench_generate io_cli io_http cache_response loop_batch
TESTS    := test_core test_kernels test_avx2 test_simd test_quant test_mxfp4 test_moe test_mla test_gguf test_safetensors test_tokgguf test_bench test_kv test_pipeline test_http test_chat_template test_e2e test_json test_kv_cache test_kvpool test_mem_pool test_batch test_prefill

VERSION := 0.1.4
ARCHIVE := prism-v$(VERSION)-linux-x86_64
RUNTIME := $(BUILD)/prism $(BUILD)/pack_model $(foreach p,$(PLUGINS),$(PLUGDIR)/libprism_$(p).so)

.PHONY: all plugins tests test demo demo-q8 version release dist clean
all: $(BUILD)/prism $(BUILD)/pack_model $(BUILD)/parity_probe $(OPT_OBJS) plugins tests

$(BUILD)/%.o: src/core/%.c include/prism/prism.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -fPIC -c $< -o $@

$(BUILD)/attention_opt.o: src/core/attention_opt.c include/prism/prism.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -mavx2 -mfma -fPIC -c $< -o $@

$(BUILD)/matmul_opt.o: src/core/matmul_opt.c include/prism/prism.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -mavx2 -mfma -fPIC -c $< -o $@

$(BUILD)/main.o: src/main.c include/prism/prism.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/prism: $(BUILD)/main.o $(CORE_OBJS)
	$(CC) $(CFLAGS) $(filter %.o,$^) -o $@ $(LDLIBS)

$(BUILD)/pack_model $(BUILD)/parity_probe $(BUILD)/bench_kernels: $(BUILD)/%: tools/%.c $(CORE_OBJS) include/prism/prism.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(filter %.c %.o,$^) -o $@ $(LDLIBS)

# Optional, outside the default build: see the matched decode benchmark in README.
LLAMA_BUILD ?= $(LLAMA_DIR)/build
$(BUILD)/compare: tools/compare.c $(CORE_OBJS) include/prism/prism.h
	$(CC) $(CFLAGS) -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include \
	    $(filter %.c %.o,$^) -L$(LLAMA_BUILD)/bin -Wl,-rpath,$(abspath $(LLAMA_BUILD)/bin) \
	    -o $@ -lllama $(LDLIBS)

kernel_avx2_FLAGS := -mavx2 -mfma
attention_opt_FLAGS := -mavx2 -mfma

ifdef MBEDTLS_PATH
  io_http_FLAGS := -DPRISM_HTTP_USE_MBEDTLS -I$(MBEDTLS_PATH)/include
  io_http_LIBS := -L$(MBEDTLS_PATH)/lib -lmbedtls -lmbedx509 -lmbedcrypto -Wl,--exclude-libs,ALL
endif

define PLUGIN_RULE
$(PLUGDIR)/libprism_$(1).so: $$(wildcard src/plugins/$(1)/*.c) $(HELP_OBJS) include/prism/prism.h src/core/kvpool.h
	@mkdir -p $(PLUGDIR)
	$$(CC) $$(CFLAGS) -Isrc/core $$($(1)_FLAGS) -fPIC -shared $$(filter %.c %.o,$$^) -o $$@ $$(LDLIBS) $$($(1)_LIBS)
endef
$(foreach p,$(PLUGINS),$(eval $(call PLUGIN_RULE,$(p))))

$(BUILD)/prism_json.o: src/core/prism_json.h
$(PLUGDIR)/libprism_io_http.so $(PLUGDIR)/libprism_model_llama2c.so: $(BUILD)/prism_json.o
$(PLUGDIR)/libprism_model_llama2c.so: src/plugins/model_llama2c/dense.h src/plugins/model_llama2c/vnni.h
$(PLUGDIR)/libprism_kernel_sse2.so $(PLUGDIR)/libprism_kernel_avx512.so: src/plugins/kernel_simd.h
$(BUILD)/test_simd: src/plugins/model_llama2c/vnni.h

# Switching between plaintext and TLS builds must not reuse the other plugin.
$(PLUGDIR)/libprism_io_http.so: $(wildcard src/plugins/io_http/*.h) $(BUILD)/.http-tls
.PHONY: FORCE
$(BUILD)/.http-tls: FORCE
	@mkdir -p $(BUILD)
	@printf '%s\n' '$(MBEDTLS_PATH)' | cmp -s - $@ || printf '%s\n' '$(MBEDTLS_PATH)' > $@

plugins: $(foreach p,$(PLUGINS),$(PLUGDIR)/libprism_$(p).so)

TESTS_GENERIC := $(filter-out test_json,$(TESTS))

define TEST_RULE
$(BUILD)/$(1): tests/$(1).c $(CORE_OBJS) include/prism/prism.h
	@mkdir -p $(BUILD)
	$$(CC) $$(CFLAGS) $$(filter %.c %.o,$$^) -o $$@ $$(LDLIBS)
endef
$(foreach t,$(TESTS_GENERIC),$(eval $(call TEST_RULE,$(t))))

$(BUILD)/test_json: tests/test_json.c $(BUILD)/prism_json.o $(CORE_OBJS) include/prism/prism.h
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) $(filter %.c %.o,$^) -o $@ $(LDLIBS)

tests: $(foreach t,$(TESTS),$(BUILD)/$(t))

test: tests plugins
	@for t in $(TESTS); do echo "--- $$t"; ./$(BUILD)/$$t || exit 1; done

demo: $(BUILD)/prism plugins tests
	./$(BUILD)/test_e2e --gen.model /tmp/prism-demo.bin
	./$(BUILD)/prism --boot.plugins "kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate,io.cli" \
		--model.path /tmp/prism-demo.bin --tokenizer.active tok.byte \
		--sampler.temperature 0 --generate.max_new 12 "once upon a time"

demo-q8: $(BUILD)/pack_model plugins
	./$(BUILD)/test_e2e --gen.model /tmp/prism-demo.bin
	./$(BUILD)/pack_model /tmp/prism-demo.bin /tmp/prism-demo.q8.prism
	./$(BUILD)/prism --boot.plugins "kernel.avx2,model.llama2c,tok.byte,sampler.basic,loop.generate,io.cli" \
		--kernels.active kernel.avx2 --model.path /tmp/prism-demo.q8.prism \
		--tokenizer.active tok.byte --sampler.temperature 0 \
		--generate.max_new 12 "once upon a time"

clean:
	rm -rf $(BUILD)

version:
	@echo $(VERSION)

release:
	$(MAKE) clean
	$(MAKE) CFLAGS="-std=gnu99 -O3 -fno-math-errno -Wall -Wextra -Iinclude -fopenmp" all
	strip $(RUNTIME) $(BUILD)/parity_probe $(addprefix $(BUILD)/,$(TESTS))
	@echo "release build ready in $(BUILD)/ (optimized, stripped)"

dist: release
	$(MAKE) test
	mkdir -p dist
	tar --sort=name --owner=0 --group=0 --numeric-owner --mtime=@0 \
	    --transform='s,^,$(ARCHIVE)/,' -czf dist/$(ARCHIVE).tar.gz \
	    LICENSE LICENSE.mbedtls README.md RELEASE.md benchmarks/README.md benchmarks/generation.csv \
	    benchmarks/decode.csv benchmarks/kernels.csv benchmarks/flame-15m-avx2.svg tools/fetch_models.sh \
	    tools/benchmark.py tools/check_models.py $(RUNTIME)
	cd dist && sha256sum $(ARCHIVE).tar.gz > $(ARCHIVE).tar.gz.sha256
