#include <napi.h>
#include <memory>

extern "C" {
    void* createNativeUIWindow(uint32_t windowId, float width, float height);
    void getCenterViewBounds(float* x, float* y, float* width, float* height);
    void updateNativeUILayout(float width, float height);
    void setPanelContentURLs(const char* leftPath, const char* rightPath, const char* resourcesPath, const char* consolePath);
    void setLayerFrameFromNative(void* layerPtr, float x, float y, float w, float h);
    void setLayerHiddenFromNative(void* layerPtr, bool hidden);
    void getLayout(float* leftW, float* rightW, float* bottomH);
    int getBottomTabIndex();
    void executeJavaScriptInConsole(const char* script);
    void executeJavaScriptInResources(const char* script);
    void executeJavaScriptInLeft(const char* script);
    void openFileWithSystemDefaultApp(const char* filePath);
    void setUnityGameResolution(uint32_t width, uint32_t height);
}

static std::unique_ptr<Napi::ThreadSafeFunction> gLayoutChangeTsfn;
static std::unique_ptr<Napi::ThreadSafeFunction> gInputEventTsfn;
static std::unique_ptr<Napi::ThreadSafeFunction> gWebViewMessageTsfn;
static void* gLayerPtr = nullptr;

static void updateCenterLayerFrameSync() {
    // NOTE:
    // Layer frame sync is now handled by iosurface-display's container path
    // via textureBridge.updateNativeIOSurfaceLayerFrame(...).
    // Doing direct setLayerFrameFromNative() here will conflict with container-relative framing
    // and cause drift after splitter resize.
    (void)0;
}

// 供 native-ui.mm 在 splitter 拖拽时调用
void NativeUIDragStarted(void) {
    if (gLayerPtr) setLayerHiddenFromNative(gLayerPtr, true);
}
void NativeUIDragEnded(void) {
    if (gLayerPtr) {
        setLayerHiddenFromNative(gLayerPtr, false);
    }
}

void NativeUINotifyLayoutChanged(void) {
    updateCenterLayerFrameSync();
    if (gLayoutChangeTsfn) {
        float l = 0, r = 0, b = 0;
        getLayout(&l, &r, &b);
        gLayoutChangeTsfn->NonBlockingCall([l, r, b](Napi::Env env, Napi::Function jsCallback) {
            jsCallback.Call({ Napi::Number::New(env, l), Napi::Number::New(env, r), Napi::Number::New(env, b) });
        });
    }
}

// 供 native-ui.mm 调用，通知 Electron 主进程发送输入事件到 Unity
extern "C" void NativeUINotifyInputEvent(const char* jsonMessage) {
    if (gInputEventTsfn && jsonMessage) {
        std::string message(jsonMessage);
        gInputEventTsfn->NonBlockingCall([message](Napi::Env env, Napi::Function jsCallback) {
            jsCallback.Call({ Napi::String::New(env, message) });
        });
    } else {
        // Log error if callback not set
        if (!gInputEventTsfn) {
            fprintf(stderr, "ERROR: NativeUINotifyInputEvent called but gInputEventTsfn is NULL!\n");
        }
        if (!jsonMessage) {
            fprintf(stderr, "ERROR: NativeUINotifyInputEvent called with NULL jsonMessage!\n");
        }
    }
}

// 供 native-ui.mm 调用，通知 Electron 主进程处理来自 WebView 的 IPC 消息
extern "C" void NativeUINotifyWebViewMessage(const char* jsonMessage) {
    if (gWebViewMessageTsfn && jsonMessage) {
        std::string message(jsonMessage);
        gWebViewMessageTsfn->NonBlockingCall([message](Napi::Env env, Napi::Function jsCallback) {
            jsCallback.Call({ Napi::String::New(env, message) });
        });
    } else {
        // Log error if callback not set
        if (!gWebViewMessageTsfn) {
            fprintf(stderr, "ERROR: NativeUINotifyWebViewMessage called but gWebViewMessageTsfn is NULL!\n");
        }
        if (!jsonMessage) {
            fprintf(stderr, "ERROR: NativeUINotifyWebViewMessage called with NULL jsonMessage!\n");
        }
    }
}

// Create native UI window
Napi::Value CreateNativeUIWindow(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 3) {
        Napi::TypeError::New(env, "Need 3 parameters: windowHandle (Buffer), width, height")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    // First parameter should be a Buffer containing NSWindow* pointer
    if (!info[0].IsBuffer()) {
        // Fallback: if it's a number, use it directly
        if (info[0].IsNumber()) {
            uint32_t windowId = info[0].As<Napi::Number>().Uint32Value();
            float width = info[1].As<Napi::Number>().FloatValue();
            float height = info[2].As<Napi::Number>().FloatValue();
            
            void* centerView = createNativeUIWindow(windowId, width, height);
            if (centerView == nullptr) {
                return env.Null();
            }
            // Return as a number (pointer value) instead of External object
            // This avoids conversion issues
            return Napi::Number::New(env, reinterpret_cast<uintptr_t>(centerView));
        } else {
            Napi::TypeError::New(env, "First parameter must be a Buffer or Number")
                .ThrowAsJavaScriptException();
            return env.Null();
        }
    }
    
    Napi::Buffer<uint8_t> buffer = info[0].As<Napi::Buffer<uint8_t>>();
    // Read the pointer from buffer (8 bytes for 64-bit, 4 bytes for 32-bit)
    // Buffer contains NSWindow* pointer, we need to read it correctly
    uintptr_t windowPtr = 0;
    if (buffer.Length() >= 8) {
        // 64-bit pointer - read as little-endian
        const uint8_t* data = buffer.Data();
        windowPtr = static_cast<uintptr_t>(data[0]) |
                   (static_cast<uintptr_t>(data[1]) << 8) |
                   (static_cast<uintptr_t>(data[2]) << 16) |
                   (static_cast<uintptr_t>(data[3]) << 24) |
                   (static_cast<uintptr_t>(data[4]) << 32) |
                   (static_cast<uintptr_t>(data[5]) << 40) |
                   (static_cast<uintptr_t>(data[6]) << 48) |
                   (static_cast<uintptr_t>(data[7]) << 56);
    } else if (buffer.Length() >= 4) {
        // 32-bit pointer
        const uint8_t* data = buffer.Data();
        windowPtr = static_cast<uintptr_t>(data[0]) |
                   (static_cast<uintptr_t>(data[1]) << 8) |
                   (static_cast<uintptr_t>(data[2]) << 16) |
                   (static_cast<uintptr_t>(data[3]) << 24);
    }
    
    float width = info[1].As<Napi::Number>().FloatValue();
    float height = info[2].As<Napi::Number>().FloatValue();
    
    // Pass the pointer value (as uint32_t for compatibility, but we'll cast it back in native code)
    void* centerView = createNativeUIWindow(static_cast<uint32_t>(windowPtr), width, height);
    
    if (centerView == nullptr) {
        return env.Null();
    }
    
    // Return as a number (pointer value) instead of External object
    // This avoids conversion issues
    return Napi::Number::New(env, reinterpret_cast<uintptr_t>(centerView));
}

// Get center view bounds
Napi::Value GetCenterViewBounds(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    float x = 0, y = 0, width = 0, height = 0;
    getCenterViewBounds(&x, &y, &width, &height);
    
    Napi::Object result = Napi::Object::New(env);
    result.Set("x", Napi::Number::New(env, x));
    result.Set("y", Napi::Number::New(env, y));
    result.Set("width", Napi::Number::New(env, width));
    result.Set("height", Napi::Number::New(env, height));
    
    return result;
}

// Update native UI layout
Napi::Value UpdateNativeUILayout(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 2) {
        Napi::TypeError::New(env, "Need 2 parameters: width, height")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    
    if (!info[0].IsNumber() || !info[1].IsNumber()) {
        Napi::TypeError::New(env, "Both parameters must be numbers")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    
    float width = info[0].As<Napi::Number>().FloatValue();
    float height = info[1].As<Napi::Number>().FloatValue();
    
    updateNativeUILayout(width, height);
    return env.Undefined();
}

// Get bottom tab index
Napi::Value GetBottomTabIndex(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    int index = getBottomTabIndex();
    return Napi::Number::New(env, index);
}

// Get current layout (left width, right width, bottom height)
Napi::Value GetLayout(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    float leftW = 0, rightW = 0, bottomH = 0;
    getLayout(&leftW, &rightW, &bottomH);
    Napi::Object o = Napi::Object::New(env);
    o.Set("leftPanelWidth", Napi::Number::New(env, leftW));
    o.Set("rightPanelWidth", Napi::Number::New(env, rightW));
    o.Set("bottomPanelHeight", Napi::Number::New(env, bottomH));
    return o;
}

// Set panel HTML paths and create WKWebViews as subviews (left, right, resources, console)
Napi::Value SetPanelContentURLs(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 4) {
        Napi::TypeError::New(env, "Need 4 parameters: leftPath, rightPath, resourcesPath, consolePath (strings)")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    auto str = [](const Napi::Value& v) -> std::string {
        if (!v.IsString()) return "";
        return v.As<Napi::String>().Utf8Value();
    };
    std::string left = str(info[0]);
    std::string right = str(info[1]);
    std::string resources = str(info[2]);
    std::string console = str(info[3]);
    setPanelContentURLs(left.empty() ? nullptr : left.c_str(),
                        right.empty() ? nullptr : right.c_str(),
                        resources.empty() ? nullptr : resources.c_str(),
                        console.empty() ? nullptr : console.c_str());
    return env.Undefined();
}

// 主进程设置 3D 层指针，拖拽时在原生侧直接 setFrame，同步更新无延迟
// createNativeIOSurfaceLayer 返回 Napi::External，不是 Number，必须兼容
Napi::Value SetIOSurfaceLayerPtr(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1) return env.Undefined();
    if (info[0].IsNull() || info[0].IsUndefined()) {
        gLayerPtr = nullptr;
    } else if (info[0].IsExternal()) {
        gLayerPtr = info[0].As<Napi::External<void>>().Data();
    } else if (info[0].IsNumber()) {
        int64_t v = info[0].As<Napi::Number>().Int64Value();
        gLayerPtr = (v != 0) ? (void*)(uintptr_t)v : nullptr;
    } else {
        gLayerPtr = nullptr;
    }
    return env.Undefined();
}

Napi::Value SetLayerHidden(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsBoolean()) return env.Undefined();
    bool hidden = info[0].As<Napi::Boolean>().Value();
    if (gLayerPtr) setLayerHiddenFromNative(gLayerPtr, hidden);
    return env.Undefined();
}

// Set callback when user drags a splitter (leftPanelWidth, rightPanelWidth, bottomPanelHeight)
Napi::Value SetLayoutChangeCallback(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsFunction()) {
        if (gLayoutChangeTsfn) gLayoutChangeTsfn.reset();
        return env.Undefined();
    }
    gLayoutChangeTsfn = std::make_unique<Napi::ThreadSafeFunction>(
        Napi::ThreadSafeFunction::New(env, info[0].As<Napi::Function>(), "LayoutChange", 0, 1));
    return env.Undefined();
}

// Set callback for input events from native code
Napi::Value SetInputEventCallback(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsFunction()) {
        if (gInputEventTsfn) gInputEventTsfn.reset();
        return env.Undefined();
    }
    gInputEventTsfn = std::make_unique<Napi::ThreadSafeFunction>(
        Napi::ThreadSafeFunction::New(env, info[0].As<Napi::Function>(), "InputEvent", 0, 1));
    return env.Undefined();
}

// Set callback for WebView IPC messages
Napi::Value SetWebViewMessageCallback(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsFunction()) {
        if (gWebViewMessageTsfn) gWebViewMessageTsfn.reset();
        return env.Undefined();
    }
    gWebViewMessageTsfn = std::make_unique<Napi::ThreadSafeFunction>(
        Napi::ThreadSafeFunction::New(env, info[0].As<Napi::Function>(), "WebViewMessage", 0, 1));
    return env.Undefined();
}

Napi::Value ExecuteJavaScriptInConsole(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsString()) {
        Napi::TypeError::New(env, "Need 1 parameter: script (string)")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    std::string script = info[0].As<Napi::String>().Utf8Value();
    executeJavaScriptInConsole(script.c_str());
    return env.Undefined();
}

Napi::Value ExecuteJavaScriptInResources(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsString()) {
        Napi::TypeError::New(env, "Need 1 parameter: script (string)")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    std::string script = info[0].As<Napi::String>().Utf8Value();
    executeJavaScriptInResources(script.c_str());
    return env.Undefined();
}

Napi::Value ExecuteJavaScriptInLeft(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsString()) {
        Napi::TypeError::New(env, "Need 1 parameter: script (string)")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    std::string script = info[0].As<Napi::String>().Utf8Value();
    executeJavaScriptInLeft(script.c_str());
    return env.Undefined();
}

Napi::Value OpenFileWithSystemDefaultApp(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 1 || !info[0].IsString()) {
        Napi::TypeError::New(env, "Need 1 parameter: filePath (string)")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    std::string filePath = info[0].As<Napi::String>().Utf8Value();
    openFileWithSystemDefaultApp(filePath.c_str());
    return env.Undefined();
}

Napi::Value SetUnityGameResolution(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    if (info.Length() < 2 || !info[0].IsNumber() || !info[1].IsNumber()) {
        Napi::TypeError::New(env, "Need 2 parameters: width, height (numbers)")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    uint32_t width = static_cast<uint32_t>(info[0].As<Napi::Number>().Uint32Value());
    uint32_t height = static_cast<uint32_t>(info[1].As<Napi::Number>().Uint32Value());
    setUnityGameResolution(width, height);
    return env.Undefined();
}

Napi::Object Init(Napi::Env env, Napi::Object exports) {
    exports.Set(Napi::String::New(env, "createNativeUIWindow"),
                Napi::Function::New(env, CreateNativeUIWindow));
    exports.Set(Napi::String::New(env, "getCenterViewBounds"),
                Napi::Function::New(env, GetCenterViewBounds));
    exports.Set(Napi::String::New(env, "updateNativeUILayout"),
                Napi::Function::New(env, UpdateNativeUILayout));
    exports.Set(Napi::String::New(env, "getLayout"), Napi::Function::New(env, GetLayout));
    exports.Set(Napi::String::New(env, "setPanelContentURLs"), Napi::Function::New(env, SetPanelContentURLs));
    exports.Set(Napi::String::New(env, "setIOSurfaceLayerPtr"), Napi::Function::New(env, SetIOSurfaceLayerPtr));
    exports.Set(Napi::String::New(env, "setLayerHidden"), Napi::Function::New(env, SetLayerHidden));
    exports.Set(Napi::String::New(env, "setLayoutChangeCallback"), Napi::Function::New(env, SetLayoutChangeCallback));
    exports.Set(Napi::String::New(env, "setInputEventCallback"), Napi::Function::New(env, SetInputEventCallback));
    exports.Set(Napi::String::New(env, "setWebViewMessageCallback"), Napi::Function::New(env, SetWebViewMessageCallback));
    exports.Set(Napi::String::New(env, "getBottomTabIndex"),
                Napi::Function::New(env, GetBottomTabIndex));
    exports.Set(Napi::String::New(env, "executeJavaScriptInConsole"),
                Napi::Function::New(env, ExecuteJavaScriptInConsole));
    exports.Set(Napi::String::New(env, "executeJavaScriptInResources"),
                Napi::Function::New(env, ExecuteJavaScriptInResources));
    exports.Set(Napi::String::New(env, "executeJavaScriptInLeft"),
                Napi::Function::New(env, ExecuteJavaScriptInLeft));
    exports.Set(Napi::String::New(env, "openFileWithSystemDefaultApp"),
                Napi::Function::New(env, OpenFileWithSystemDefaultApp));
    exports.Set(Napi::String::New(env, "setUnityGameResolution"),
                Napi::Function::New(env, SetUnityGameResolution));
    return exports;
}

NODE_API_MODULE(native_ui, Init)
