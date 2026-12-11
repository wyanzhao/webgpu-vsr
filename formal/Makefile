# Formal verification suite for WebGPU VSR.
# Run `make -C formal` to execute every model checker and SMT proof.

PYTHON ?= python3
Z3_PY  ?= uv run --with z3-solver python3
CBMC   ?= cbmc

.PHONY: all model1 model2 model3 model4

all: model1 model2 model3 model4

model1:
	$(PYTHON) model1_ane_scheduler.py

model2:
	$(PYTHON) model2_device_and_ring.py

model3:
	$(Z3_PY) model3_z3_geometry_memory_wgsl.py

model4:
	$(CBMC) model4_cbmc_degrader.c --unwind 24 --unwinding-assertions --bounds-check --signed-overflow-check
