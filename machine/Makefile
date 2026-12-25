PYTHON ?= python3
BUILD = cargo build --release --locked
BIN = target/release/tiny-machine

.PHONY: all programs check bench

all: programs
	TINY_PROGRAM="$(CURDIR)/dist/fold.tsm" $(BUILD)
	cp $(BIN) dist/fold
	$(BUILD)
	cp $(BIN) dist/tiny-machine

programs:
	mkdir -p dist
	for name in fold clock lookup; do \
		$(PYTHON) taskc.py examples/$$name.task -o dist/$$name.tsm || exit 1; \
	done

check: all
	cargo test --locked
	$(PYTHON) check.py

bench: all
	for opt in s z 3; do \
		CARGO_PROFILE_RELEASE_OPT_LEVEL=$$opt TINY_PROGRAM="$(CURDIR)/dist/fold.tsm" $(BUILD) || exit 1; \
		cp $(BIN) dist/fold-$$opt || exit 1; \
	done
	$(BUILD)
	$(PYTHON) measure.py
