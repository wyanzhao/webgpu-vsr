# webgpu-vsr native Metal benchmark
#
#   make            export model specs/weights, compile kernels and the CLI into build/
#   make metallib   compile shaders/*.metal -> build/vsr_kernels.metallib
#   make bench      build, then run the full benchmark table (--all)
#   make validate   build, then run every correctness check (exit status != 0 on failure)
#   make clean      remove build/
#   make coreml     ANE experiment: export low/medium U-Net bodies to Core ML and compile them into
#                   build/coreml (needs uv; coremltools runs in an isolated environment)

BUILD    := build
SDK      := macosx
METAL    := xcrun -sdk $(SDK) metal
METALLIB := xcrun -sdk $(SDK) metallib
SWIFTC   := xcrun -sdk $(SDK) swiftc
PYTHON   := python3

METAL_FLAGS := -std=metal3.2 -O3 -fno-fast-math -ffp-contract=off -Wall -Werror
SWIFT_FLAGS := -O -wmo -swift-version 5 -warnings-as-errors

SHADERS  := shaders/vsr_kernels.metal
SOURCES  := $(wildcard Sources/*.swift)
BIN      := $(BUILD)/vsr-bench
LIB      := $(BUILD)/vsr_kernels.metallib
SPECS    := $(BUILD)/models/low.json $(BUILD)/models/medium.json $(BUILD)/models/high.json $(BUILD)/models/ultra.json
PACKED   := $(BUILD)/weights/high.bin $(BUILD)/weights/high_manifest.json $(BUILD)/weights/ultra.bin $(BUILD)/weights/ultra_manifest.json

.PHONY: all metallib bench validate clean coreml

all: $(SPECS) $(PACKED) $(LIB) $(BIN)

# One exporter run writes every spec and packed weight file. A pattern rule with several
# targets is the form make 3.81 (the macOS /usr/bin/make) runs ONCE for all of them (they share
# the stem $* = $(BUILD)); grouped targets (&:) need make >= 4.3 and are parsed by 3.81 as
# independent targets, which ran four concurrent exporters under -j.
%/models/low.json %/models/medium.json %/models/high.json %/models/ultra.json %/weights/high.bin %/weights/high_manifest.json %/weights/ultra.bin %/weights/ultra_manifest.json: tools/export_models.py ../extension/public/weights/low.bin ../extension/public/weights/medium.bin
	$(PYTHON) tools/export_models.py $*

metallib: $(LIB)

$(BUILD)/vsr_kernels.air: $(SHADERS)
	@mkdir -p $(BUILD)
	$(METAL) $(METAL_FLAGS) -c $< -o $@

$(LIB): $(BUILD)/vsr_kernels.air
	$(METALLIB) $< -o $@

$(BIN): $(SOURCES)
	@mkdir -p $(BUILD)
	$(SWIFTC) $(SWIFT_FLAGS) $(SOURCES) -o $@ -framework Metal -framework ImageIO -framework CoreGraphics \
		-framework CoreML -framework CoreVideo -framework IOSurface

bench: all
	./$(BIN) --all

validate: all
	./$(BIN) --validate

clean:
	rm -rf $(BUILD)

# Not part of `all`: coremltools is not a dependency of the regular build.
COREML_PY    := uv run --python 3.12 --with coremltools==9.0 --with numpy
COREML_SIZES := 960x540,1280x720,1920x1080

coreml: all
	$(COREML_PY) tools/export_coreml.py $(BUILD) --models low,medium --sizes $(COREML_SIZES) --cut d3
	$(COREML_PY) tools/export_coreml.py $(BUILD) --models low,medium --sizes $(COREML_SIZES) --cut logits
	for p in $(BUILD)/coreml/*.mlpackage; do xcrun coremlcompiler compile "$$p" $(BUILD)/coreml > /dev/null || exit 1; done

.PHONY: host host-models host-test
host: $(BUILD)/host/metal-vsr-host

$(BUILD)/host/metal-vsr-host: Host/main.swift Host/pack.h
	@mkdir -p $(BUILD)/host
	$(SWIFTC) -O -swift-version 5 -import-objc-header Host/pack.h $< -o $@ -framework CoreML

# ARGS selects a subset, for example ARGS="--sizes 1920x1080 --models streaming-medium". The last step
# has the system create the fast form of every network, which it keeps until the next macOS update.
host-models: host
	$(COREML_PY) tools/export_host.py $(ARGS)
	$(BUILD)/host/metal-vsr-host --prepare

# Wire protocol and tensor checks on the built host. Needs Streaming Low at 640x360 and 854x480 and
# the flow and debander networks.
host-test: host
	xcrun clang -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all Host/test_pack.c -o $(BUILD)/host-test-pack
	$(BUILD)/host-test-pack
	node Host/test_host.mjs
