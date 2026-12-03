#!/usr/bin/env python3
"""Re-enable the int8 kernels the person-detection model needs inside the Edge Impulse library.

Edge Impulse generates src/tflite-model/trained_model_ops_define.h with one
"#define EI_TFLITE_DISABLE_<OP>_<IN|OUT>_<TYPE> 1" line per kernel/data type that its own model does
not use, and those code paths are compiled out. The MultiModal sketch runs the camera person model
on the same TensorFlow Lite Micro copy, and that model needs int8 Conv2D, DepthwiseConv2D,
AveragePool2D and Softmax. This script comments out exactly those lines. Nothing else in the
library is touched, and running it twice is harmless.

Run it again every time you re-export / re-install the library from Edge Impulse:

    python tools/patch_ei_library.py                       (patches the installed Arduino library)
    python tools/patch_ei_library.py <path to library>     (patches a specific copy)
    python tools/patch_ei_library.py --undo [<path>]       (restores the original lines)
"""
import os
import re
import sys

LIB_NAME = "MultiModal-Person-Detection_inferencing"
# Kernels and data types the person model needs. A new camera model with other operations
# needs them added here as well as in PersonModel.h.
OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "AVERAGE_POOL_2D", "SOFTMAX")
TYPES = ("I8", "U8")
MARK = "// [person-model patch] "              # prefix added to each disabled line, removed by --undo
LINE = re.compile(r"^#define EI_TFLITE_DISABLE_(%s)_(IN|OUT)_(%s)\s+1\s*$" % ("|".join(OPS), "|".join(TYPES)))


def default_library():
    """Default Arduino libraries folder. Pass the path instead if Documents is redirected (e.g., OneDrive)."""
    return os.path.join(os.path.expanduser("~"), "Documents", "Arduino", "libraries", LIB_NAME)


def main():
    args = [a for a in sys.argv[1:] if a != "--undo"]
    undo = "--undo" in sys.argv[1:]
    lib = args[0] if args else default_library()
    path = os.path.join(lib, "src", "tflite-model", "trained_model_ops_define.h")
    if not os.path.isfile(path):
        sys.exit(f"Not found: {path}\nPass the folder of the {LIB_NAME} library as the first argument.")

    # The file contains non-ASCII bytes (license header); read/write as UTF-8 and keep any odd bytes as-is.
    with open(path, "r", newline="", encoding="utf-8", errors="surrogateescape") as f:
        lines = f.read().split("\n")
    # Comment out (or, with --undo, restore) only the matching lines. Line endings are kept.
    changed = 0
    for i, line in enumerate(lines):
        bare = line.rstrip("\r")
        tail = line[len(bare):]
        if undo:
            if bare.startswith(MARK):
                lines[i] = bare[len(MARK):] + tail
                changed += 1
        elif LINE.match(bare):
            lines[i] = MARK + bare + tail
            changed += 1
    if changed:
        with open(path, "w", newline="", encoding="utf-8", errors="surrogateescape") as f:
            f.write("\n".join(lines))
    already = sum(1 for line in lines if line.startswith(MARK))
    if undo:
        print(f"{path}\n  restored {changed} line(s).")
    else:
        print(f"{path}\n  disabled {changed} line(s) now, {already} patched in total. "
              + ("Library is ready for the person model." if already else
                 "Nothing to patch: this export does not compile those kernels out."))


if __name__ == "__main__":
    main()
