{
  "targets": [{
    "target_name": "texture_renderer",
    "cflags_cc": ["-fexceptions"],
    "cflags!": [ "-fno-exceptions" ],
    "cflags_cc!": [ "-fno-exceptions" ],
    "sources": [
      "texture-renderer.mm",
      "texture-wrapper.cpp"
    ],
    "include_dirs": [
      "<!@(node -p \"require('node-addon-api').include\")",
      "<!@(node -p \"require('nan')\")"
    ],
    "libraries": [
      "-framework Foundation",
      "-framework AppKit",
      "-framework Metal",
      "-framework IOSurface",
      "-framework CoreVideo"
    ],
    "xcode_settings": {
      "GCC_ENABLE_CPP_EXCEPTIONS": "YES",
      "CLANG_CXX_LIBRARY": "libc++",
      "MACOSX_DEPLOYMENT_TARGET": "10.13",
      "OTHER_CFLAGS": [
        "-fobjc-arc",
        "-std=c++17"
      ],
      "OTHER_CPLUSPLUSFLAGS": [
        "-fobjc-arc",
        "-std=c++17"
      ],
      "OTHER_LDFLAGS": [
        "-fobjc-arc"
      ]
    }
  }]
}
