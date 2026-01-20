#include <napi.h>

// Declare C functions from native-ui.mm
extern "C" {
    void* createNativeUIWindow(uint32_t windowId, float width, float height);
    void getCenterViewBounds(float* x, float* y, float* width, float* height);
    void updateNativeUILayout(float width, float height);
    int getBottomTabIndex();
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

// Module initialization
Napi::Object Init(Napi::Env env, Napi::Object exports) {
    exports.Set(Napi::String::New(env, "createNativeUIWindow"),
                Napi::Function::New(env, CreateNativeUIWindow));
    exports.Set(Napi::String::New(env, "getCenterViewBounds"),
                Napi::Function::New(env, GetCenterViewBounds));
    exports.Set(Napi::String::New(env, "updateNativeUILayout"),
                Napi::Function::New(env, UpdateNativeUILayout));
    exports.Set(Napi::String::New(env, "getBottomTabIndex"),
                Napi::Function::New(env, GetBottomTabIndex));
    return exports;
}

NODE_API_MODULE(native_ui, Init)
