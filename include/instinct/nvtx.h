#pragma once

#include <cstdint>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#elif __has_include(<nvToolsExt.h>)
#include <nvToolsExt.h>
#else
#define INSTINCT_NO_NVTX 1
#endif
#else
#include <nvToolsExt.h>
#endif

namespace instinct {

class NvtxRange {
 public:
  explicit NvtxRange(const char* name, std::uint32_t color = 0xff4c78a8U) {
#if !defined(INSTINCT_NO_NVTX)
    nvtxEventAttributes_t attributes{};
    attributes.version = NVTX_VERSION;
    attributes.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    attributes.colorType = NVTX_COLOR_ARGB;
    attributes.color = color;
    attributes.messageType = NVTX_MESSAGE_TYPE_ASCII;
    attributes.message.ascii = name;
    nvtxRangePushEx(&attributes);
#else
    (void)name;
    (void)color;
#endif
  }
  ~NvtxRange() {
#if !defined(INSTINCT_NO_NVTX)
    nvtxRangePop();
#endif
  }
  NvtxRange(const NvtxRange&) = delete;
  NvtxRange& operator=(const NvtxRange&) = delete;
};

}  // namespace instinct

