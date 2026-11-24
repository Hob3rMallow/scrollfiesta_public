zconf.h = deps/src/zlib/zconf.h.in (zlib 1.3.2.1): the configuration header of the prebuilt deps/lib/win64/<cfg>/zs.lib,
which zlib's CMake build copies unchanged into its (untracked) build directory. Kept here so annotator.vcxproj builds
in any checkout. libtiff's own deps/src/tiff-4.7.1/libtiff/tiffconf.h is used as it is by every project.
