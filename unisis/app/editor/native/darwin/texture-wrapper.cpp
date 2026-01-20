#include <napi.h>
#include <string>

// Declare C functions from texture-renderer.mm
extern "C" {
    int initTextureRenderer(uint32_t width, uint32_t height);
    uint32_t getIOSurfaceID();
    void cleanupTextureRenderer();
}

// Initialize texture renderer
Napi::Value InitTextureRenderer(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 2) {
        Napi::TypeError::New(env, "Need 2 parameters: width, height")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    if (!info[0].IsNumber() || !info[1].IsNumber()) {
        Napi::TypeError::New(env, "Both parameters must be numbers")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    uint32_t width = info[0].As<Napi::Number>().Uint32Value();
    uint32_t height = info[1].As<Napi::Number>().Uint32Value();
    
    int result = initTextureRenderer(width, height);
    return Napi::Number::New(env, result);
}

// Get IOSurface ID
Napi::Value GetIOSurfaceID(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    uint32_t surfaceID = getIOSurfaceID();
    return Napi::Number::New(env, surfaceID);
}

// Cleanup texture renderer
Napi::Value CleanupTextureRenderer(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    cleanupTextureRenderer();
    return env.Undefined();
}

// Module initialization
Napi::Object Init(Napi::Env env, Napi::Object exports) {
    exports.Set(Napi::String::New(env, "initTextureRenderer"),
                Napi::Function::New(env, InitTextureRenderer));
    exports.Set(Napi::String::New(env, "getIOSurfaceID"),
                Napi::Function::New(env, GetIOSurfaceID));
    exports.Set(Napi::String::New(env, "cleanupTextureRenderer"),
                Napi::Function::New(env, CleanupTextureRenderer));
    return exports;
}

NODE_API_MODULE(texture_renderer, Init)
