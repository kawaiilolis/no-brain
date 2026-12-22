// Single translation unit for stb_image (PNG/JPG/etc. loader).
// Warnings are disabled for this file in CMakeLists.txt because it is third-party code.

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#endif
