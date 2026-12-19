CC ?= gcc
ZCVID_SIMD ?= AUTO

ifeq ($(OS),Windows_NT)
	HOST_ARCH := $(PROCESSOR_ARCHITECTURE)
	EXE := .exe
	RM := del /Q /F
	LDFLAGS := -lm
	RUN_PACKING = $(subst /,\,$(TARGET_PACKING))
	RUN_CODEC = $(subst /,\,$(TARGET_CODEC))
	RUN_PROOFS = $(subst /,\,$(TARGET_PROOFS))
	RUN_SIMD = $(subst /,\,$(TARGET_SIMD))
else
	HOST_ARCH := $(shell uname -m)
	EXE :=
	RM := rm -f
	LDFLAGS := -lpthread -lm
	RUN_PACKING = ./$(TARGET_PACKING)
	RUN_CODEC = ./$(TARGET_CODEC)
	RUN_PROOFS = ./$(TARGET_PROOFS)
	RUN_SIMD = ./$(TARGET_SIMD)
endif

ifeq ($(ZCVID_SIMD),PORTABLE)
	ifneq (,$(filter x86_64 AMD64 amd64 i386 i686 x86,$(HOST_ARCH)))
		SIMD_FLAGS ?= -mno-avx2
	else
		SIMD_FLAGS ?=
	endif
else ifeq ($(ZCVID_SIMD),SCALAR)
	ifneq (,$(filter x86_64 AMD64 amd64 i386 i686 x86,$(HOST_ARCH)))
		SIMD_FLAGS ?= -mno-avx2
	else
		SIMD_FLAGS ?=
	endif
else ifeq ($(ZCVID_SIMD),AVX2)
	ifneq (,$(filter x86_64 AMD64 amd64,$(HOST_ARCH)))
		SIMD_FLAGS ?= -mavx2
	else
		SIMD_FLAGS ?=
	endif
else ifeq ($(ZCVID_SIMD),NEON)
	ifneq (,$(filter arm armv7 armv7l,$(HOST_ARCH)))
		SIMD_FLAGS ?= -mfpu=neon
	else
		SIMD_FLAGS ?=
	endif
else
	ifneq (,$(filter x86_64 AMD64 amd64,$(HOST_ARCH)))
		SIMD_FLAGS ?= -mavx2
	else
		SIMD_FLAGS ?=
	endif
endif

CFLAGS ?= -Wall -Wextra -O3 -std=c11 -Iinclude $(SIMD_FLAGS)

TARGET_PACKING := tests/test_zcvid_packing$(EXE)
TARGET_CODEC   := tests/test_zcvid_codec$(EXE)
TARGET_PROOFS  := tests/test_zcvid_proofs$(EXE)
TARGET_SIMD    := tests/test_zcvid_simd_parity$(EXE)
TARGET_LATENT  := tests/bench_latent_hybrid$(EXE)

all: test

test: $(TARGET_PACKING) $(TARGET_CODEC) $(TARGET_PROOFS) $(TARGET_SIMD)
	$(RUN_PACKING)
	$(RUN_CODEC)
	$(RUN_PROOFS)
	$(RUN_SIMD)

$(TARGET_PACKING): tests/test_zcvid_packing.c include/protocol_zcvid.h
	$(CC) $(CFLAGS) $< -o $@

$(TARGET_CODEC): tests/test_zcvid_codec.c include/zcvid_codec.h include/zcvid_simd.h include/zcvid_entropy.h include/zcvid_mt.h include/zcvid_zcrudp_bridge.h include/protocol_zcvid.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(TARGET_PROOFS): tests/test_zcvid_proofs.c include/zcvid_codec.h include/zcvid_simd.h include/zcvid_entropy.h include/protocol_zcvid.h include/zcvid_gpu_cpu_dec.h include/zcvid_latent_hybrid.h include/zcvid_galois_dct8.h include/zcvid_tropical_simplicial.h include/zcvid_parallel_intra_mv.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(TARGET_SIMD): tests/test_zcvid_simd_parity.c include/zcvid_simd.h include/zcvid_codec.h include/zcvid_mt.h include/zcvid_galois_dct8.h include/zcvid_latent_hybrid.h include/protocol_zcvid.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

sanitize: tests/test_zcvid_packing.c tests/test_zcvid_codec.c tests/test_zcvid_proofs.c tests/test_zcvid_simd_parity.c include/protocol_zcvid.h include/zcvid_simd.h include/zcvid_codec.h include/zcvid_entropy.h include/zcvid_gpu_cpu_dec.h include/zcvid_latent_hybrid.h include/zcvid_galois_dct8.h include/zcvid_tropical_simplicial.h include/zcvid_parallel_intra_mv.h
	$(CC) -Wall -Wextra -O1 -g -std=c11 -Iinclude -fsanitize=address,undefined tests/test_zcvid_packing.c -o tests/test_zcvid_packing_san$(EXE)
	$(CC) -Wall -Wextra -O1 -g -std=c11 -Iinclude -fsanitize=address,undefined tests/test_zcvid_codec.c -o tests/test_zcvid_codec_san$(EXE) $(LDFLAGS)
	$(CC) -Wall -Wextra -O1 -g -std=c11 -Iinclude -fsanitize=address,undefined tests/test_zcvid_proofs.c -o tests/test_zcvid_proofs_san$(EXE) $(LDFLAGS)
	$(CC) -Wall -Wextra -O1 -g -std=c11 -Iinclude -fsanitize=address,undefined tests/test_zcvid_simd_parity.c -o tests/test_zcvid_simd_parity_san$(EXE) $(LDFLAGS)
	$(if $(filter Windows_NT,$(OS)),tests\test_zcvid_packing_san$(EXE),./tests/test_zcvid_packing_san$(EXE))
	$(if $(filter Windows_NT,$(OS)),tests\test_zcvid_codec_san$(EXE),./tests/test_zcvid_codec_san$(EXE))
	$(if $(filter Windows_NT,$(OS)),tests\test_zcvid_proofs_san$(EXE),./tests/test_zcvid_proofs_san$(EXE))
	$(if $(filter Windows_NT,$(OS)),tests\test_zcvid_simd_parity_san$(EXE),./tests/test_zcvid_simd_parity_san$(EXE))

# Formal Lean 4 verification of the DCT8/2D Galois circuits, CLADM, Morgenstern & Tropical-Simplicial
LEAN ?= lean
test-lean: proofs/lean4/ZcvidCore.lean proofs/lean4/ZcvidCLADM.lean proofs/lean4/ZcvidDCT8Circuit.lean proofs/lean4/ZcvidGalois2D.lean proofs/lean4/ZcvidTropicalSimplicial.lean proofs/lean4/ZcvidHahnWeil.lean proofs/lean4/ZcvidFourParadigms.lean
	$(LEAN) proofs/lean4/ZcvidCore.lean
	$(LEAN) proofs/lean4/ZcvidCLADM.lean
	$(LEAN) proofs/lean4/ZcvidDCT8Circuit.lean
	$(LEAN) proofs/lean4/ZcvidGalois2D.lean
	$(LEAN) proofs/lean4/ZcvidTropicalSimplicial.lean
	$(LEAN) proofs/lean4/ZcvidHahnWeil.lean
	$(LEAN) proofs/lean4/ZcvidFourParadigms.lean

# Token vs entropy-coded size on a real picture: make bench-image IMG=photo.pgm
bench-image: tests/bench_image.c include/zcvid_codec.h include/zcvid_entropy.h include/protocol_zcvid.h
	$(CC) $(CFLAGS) $< -o tests/bench_image$(EXE) $(LDFLAGS)
	$(if $(filter Windows_NT,$(OS)),tests\bench_image$(EXE),./tests/bench_image) $(IMG)

# Latent factorization & hybrid RD benchmark
bench-latent: $(TARGET_LATENT)
	$(if $(filter Windows_NT,$(OS)),$(subst /,\,$(TARGET_LATENT)),./$(TARGET_LATENT))

$(TARGET_LATENT): tests/bench_latent_hybrid.c include/zcvid_latent_hybrid.h include/zcvid_entropy.h include/zcvid_gpu_cpu_dec.h include/zcvid_galois_dct8.h include/zcvid_tropical_simplicial.h include/zcvid_parallel_intra_mv.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

# 4-paradigm zero-float proof & benchmark suite
TARGET_4P := tests/bench_and_prove_4paradigms$(EXE)
bench-4p: $(TARGET_4P)
	$(if $(filter Windows_NT,$(OS)),$(subst /,\,$(TARGET_4P)),./$(TARGET_4P))

$(TARGET_4P): tests/bench_and_prove_4paradigms.c include/zcvid_causal_vm.h include/zcvid_ot_warp.h include/zcvid_rateless_iv.h include/zcvid_st_grammar.h include/zcvid_entropy.h include/zcvid_latent_hybrid.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

clean:
ifeq ($(OS),Windows_NT)
	@for %%f in ($(subst /,\,$(TARGET_PACKING) $(TARGET_CODEC) $(TARGET_PROOFS) $(TARGET_SIMD) $(TARGET_LATENT) $(TARGET_4P) tests/test_zcvid_packing_san.exe tests/test_zcvid_codec_san.exe tests/test_zcvid_proofs_san.exe tests/test_zcvid_simd_parity_san.exe tests/bench_image.exe)) do @if exist "%%f" del /Q /F "%%f"
else
	$(RM) $(TARGET_PACKING) $(TARGET_CODEC) $(TARGET_PROOFS) $(TARGET_SIMD) $(TARGET_LATENT) $(TARGET_4P) tests/test_zcvid_packing_san tests/test_zcvid_codec_san tests/test_zcvid_proofs_san tests/test_zcvid_simd_parity_san tests/bench_image
endif

.PHONY: all test test-lean sanitize bench-image bench-latent clean
