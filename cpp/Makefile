CXX ?= g++
CXXFLAGS ?= -O3 -fno-math-errno -std=c++17 -pthread -Wall -Wextra -Iinclude

BUILD_DIR = build
BIN_DIR = bin

TARGETS = $(BIN_DIR)/evimo2_viewer $(BIN_DIR)/imo_detect $(BIN_DIR)/hil_replay $(BIN_DIR)/test_numerics

HEADERS = $(wildcard include/*.hpp)

all: $(TARGETS)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/evimo2_viewer: apps/viewer/main.cpp $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/imo_detect: apps/imo_detect/main.cpp $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/hil_replay: apps/hil_replay/main.cpp $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/test_numerics: tests/test_numerics.cpp $(HEADERS) | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

test: $(BIN_DIR)/test_numerics
	./$(BIN_DIR)/test_numerics tests/data

clean:
	rm -rf $(BIN_DIR) $(BUILD_DIR) tests/test_numerics

.PHONY: all test clean
