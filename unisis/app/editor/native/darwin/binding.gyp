{
  "targets": [
    {
      "target_name": "unity_loader",
      "cflags!": [ "-fno-exceptions" ],
      "cflags_cc!": [ "-fno-exceptions" ],
      "sources": [
        "unity-process-loader.mm",
        "unity-loader-wrapper.cpp"
      ],
      "include_dirs": [
        "<!@(node -p \"require('node-addon-api').include\")",
        "<!@(node -p \"require('nan')\")"
      ],
      "libraries": [
        "-framework Foundation",
        "-framework AppKit",
        "-framework Carbon",
        "-framework CoreGraphics",
        "-framework ApplicationServices"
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
    },
    {
      "target_name": "texture_renderer",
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
    },
    {
      "target_name": "iosurface_display",
      "cflags!": [ "-fno-exceptions" ],
      "cflags_cc!": [ "-fno-exceptions" ],
      "sources": [
        "iosurface-display.mm",
        "iosurface-display-wrapper.cpp"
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
        "-framework CoreVideo",
        "-framework QuartzCore"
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
    },
    {
      "target_name": "native_ui",
      "cflags!": [ "-fno-exceptions" ],
      "cflags_cc!": [ "-fno-exceptions" ],
      "sources": [
        "native-ui.mm",
        "native-ui-wrapper.cpp"
      ],
      "include_dirs": [
        "<!@(node -p \"require('node-addon-api').include\")",
        "<!@(node -p \"require('nan')\")"
      ],
      "libraries": [
        "-framework Foundation",
        "-framework AppKit",
        "-framework WebKit",
        "-framework Metal",
        "-framework IOSurface",
        "-framework QuartzCore"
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
    },
    {
      "target_name": "app_launcher",
      "cflags!": [ "-fno-exceptions" ],
      "cflags_cc!": [ "-fno-exceptions" ],
      "sources": [
        "app-launcher.mm",
        "app-launcher-wrapper.cpp"
      ],
      "include_dirs": [
        "<!@(node -p \"require('node-addon-api').include\")",
        "<!@(node -p \"require('nan')\")"
      ],
      "libraries": [
        "-framework Foundation",
        "-framework AppKit"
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
    }
  ]
}
