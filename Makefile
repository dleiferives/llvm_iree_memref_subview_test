IREE_COMPILE   := iree-compile
IREE_IMPORT    := iree-import-onnx
PYTHON         := python3

IREE_FLAGS     := --iree-hal-target-device=local \
                  --iree-hal-local-target-device-backends=llvm-cpu \
                  --iree-llvmcpu-target-cpu=host

DUMP_FLAG      := --mlir-print-ir-after=iree-codegen-iree-comprehensive-bufferize

BENCHMARKS     := polybench_2mm batched_matmul bert_block resnet_like
ONNX_FILES     := $(BENCHMARKS:%=%.onnx)
MLIRBC_FILES   := $(BENCHMARKS:%=%.mlirbc) matmul.mlirbc
VMFB_FILES     := $(BENCHMARKS:%=%.vmfb) matmul.vmfb
OUTPUT_MLIRS   := $(BENCHMARKS:%=%_after_bufferize.mlir) matmul_after_bufferize.mlir

.PHONY: all onnx import compile dump clean

# Default: build everything and dump post-bufferize MLIR
all: dump

# Step 1: generate .onnx files from Python
onnx: $(ONNX_FILES)

$(ONNX_FILES): gen_benchmarks.py
	$(PYTHON) gen_benchmarks.py

# Step 2: import .onnx -> .mlirbc
%.mlirbc: %.onnx
	$(IREE_IMPORT) $< -o $@

# matmul has no .onnx — import directly from hand-written .mlir
matmul.mlirbc: matmul.mlir
	cp matmul.mlir matmul.mlirbc

# Step 3: compile to .vmfb (runnable binary)
compile: $(VMFB_FILES)

%.vmfb: %.mlirbc
	$(IREE_COMPILE) $< $(IREE_FLAGS) -o $@

# Step 4: dump post-bufferize MLIR (the interesting output)
dump: $(OUTPUT_MLIRS)

%_after_bufferize.mlir: %.mlirbc
	$(IREE_COMPILE) $< $(IREE_FLAGS) $(DUMP_FLAG) -o $*.vmfb 2>$@

matmul_after_bufferize.mlir: matmul.mlir
	$(IREE_COMPILE) $< $(IREE_FLAGS) $(DUMP_FLAG) -o matmul.vmfb 2>$@

# Count subviews in all output files
count:
	@for f in $(OUTPUT_MLIRS); do \
	  if [ -f $$f ]; then \
	    printf "%-45s %s subviews\n" $$f $$(grep -c memref.subview $$f); \
	  fi; \
	done

clean:
	rm -f $(ONNX_FILES) $(MLIRBC_FILES) $(VMFB_FILES) $(OUTPUT_MLIRS)
