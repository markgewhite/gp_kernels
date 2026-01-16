CC = gcc
CFLAGS = -Wall -Wextra -O2 -fPIC
LDFLAGS = -shared -lm

# Output shared library
ifeq ($(shell uname), Linux)
	LIB_EXT = .so
else ifeq ($(shell uname), Darwin)
	LIB_EXT = .dylib
else
	LIB_EXT = .dll
endif

TARGET = libgpkernels$(LIB_EXT)

all: $(TARGET)

$(TARGET): src/kernels.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean