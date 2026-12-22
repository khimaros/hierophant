BUILD_DIR ?= build
JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
# reuse a local llama.cpp checkout instead of fetching the pinned commit
LLAMA_CPP_DIR ?=
CMAKE_ARGS ?=

CMAKE_FLAGS := -G Ninja -DCMAKE_BUILD_TYPE=Release $(CMAKE_ARGS)
ifneq ($(LLAMA_CPP_DIR),)
CMAKE_FLAGS += -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=$(abspath $(LLAMA_CPP_DIR))
endif

PYTHON := python3 -I
# the last set fetch_datasets.py writes; present means all of them are
DATASETS := data/harmful-lat.txt

LEVEL ?= minor

.PHONY: build configure lint test test-e2e precommit format datasets models media release release-tarball bump clean clean-intermediates

build: configure
	cmake --build $(BUILD_DIR) -j $(JOBS) --target hierophant-core llama-server llama-cli llama-perplexity

configure: $(BUILD_DIR)/build.ninja

$(BUILD_DIR)/build.ninja: CMakeLists.txt
	cmake -S . -B $(BUILD_DIR) $(CMAKE_FLAGS)

test: test-e2e

test-e2e: build models $(DATASETS)
	$(PYTHON) -m unittest discover -s tests -v

datasets:
	$(PYTHON) hierophant data fetch data --more

$(DATASETS):
	$(PYTHON) hierophant data fetch data --more

models:
	$(PYTHON) hierophant data models models

media:
	$(PYTHON) scripts/make_media.py

lint:
	ruff check hierophant scripts tests
	clang-format --dry-run --Werror src/*.cpp src/*.h

precommit: build lint
	$(PYTHON) tests/test_release.py

release: build
	$(PYTHON) scripts/package_release.py --build-dir $(BUILD_DIR) --version "$${VERSION:-v$$(tr -d '[:space:]' < VERSION)}" $${TARGET:+--target "$$TARGET"}
	cd dist && LC_ALL=C $$(command -v sha256sum >/dev/null 2>&1 && echo sha256sum || echo "shasum -a 256") hierophant-*.tar.gz > SHA256SUMS

release-tarball: release

bump:
	$(PYTHON) scripts/bump.py --level "$(LEVEL)" $(if $(VERSION),--version "$(VERSION)")

format:
	clang-format -i src/*.cpp src/*.h

clean-intermediates:
	rm -rf $(BUILD_DIR)/CMakeFiles $(BUILD_DIR)/_deps/*-build $(BUILD_DIR)/_deps/*-subbuild \
		$(BUILD_DIR)/_deps/boringssl-src $(BUILD_DIR)/build.ninja $(BUILD_DIR)/.ninja_* \
		$(BUILD_DIR)/CMakeCache.txt $(BUILD_DIR)/cmake_install.cmake \
		$(BUILD_DIR)/compile_commands.json $(BUILD_DIR)/ui \
		scripts/__pycache__ tests/__pycache__

clean:
	rm -rf $(BUILD_DIR) dist scripts/__pycache__ tests/__pycache__
