#include <napi.h>
#include <string>

// Declare C functions from iosurface-display.mm
extern "C" {
    int initIOSurfaceDisplay(uint32_t surfaceID, uint32_t width, uint32_t height);
    int initIOSurfaceDisplayFromMachPort(uint32_t machPort, uint32_t width, uint32_t height);
    void* getIOSurfacePixelData(uint32_t* outWidth, uint32_t* outHeight, uint32_t* outBytesPerRow);
    void unlockIOSurface();
    void* createNativeIOSurfaceLayer(uint32_t windowId, float x, float y, float width, float height);
    void updateNativeIOSurfaceLayerFrame(void* layerPtr, float x, float y, float width, float height);
    void updateNativeIOSurfaceLayerZPosition(float zPosition);
    void cleanupIOSurfaceDisplay();
}

// Initialize IOSurface display
Napi::Value InitIOSurfaceDisplay(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 3) {
        Napi::TypeError::New(env, "Need 3 parameters: surfaceID/machPort, width, height")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    if (!info[0].IsNumber() || !info[1].IsNumber() || !info[2].IsNumber()) {
        Napi::TypeError::New(env, "All parameters must be numbers")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    uint32_t surfaceID = info[0].As<Napi::Number>().Uint32Value();
    uint32_t width = info[1].As<Napi::Number>().Uint32Value();
    uint32_t height = info[2].As<Napi::Number>().Uint32Value();
    
    // Try ID lookup first
    int result = initIOSurfaceDisplay(surfaceID, width, height);
    return Napi::Number::New(env, result);
}

// Initialize IOSurface display from Mach Port
Napi::Value InitIOSurfaceDisplayFromMachPort(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 3) {
        Napi::TypeError::New(env, "Need 3 parameters: machPort, width, height")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    if (!info[0].IsNumber() || !info[1].IsNumber() || !info[2].IsNumber()) {
        Napi::TypeError::New(env, "All parameters must be numbers")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    uint32_t machPort = info[0].As<Napi::Number>().Uint32Value();
    uint32_t width = info[1].As<Napi::Number>().Uint32Value();
    uint32_t height = info[2].As<Napi::Number>().Uint32Value();
    
    int result = initIOSurfaceDisplayFromMachPort(machPort, width, height);
    return Napi::Number::New(env, result);
}

// Get IOSurface pixel data
Napi::Value GetIOSurfacePixelData(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    uint32_t width = 0, height = 0, bytesPerRow = 0;
    void* pixelData = getIOSurfacePixelData(&width, &height, &bytesPerRow);
    
    if (pixelData == nullptr) {
        return env.Null();
    }
    
    // Create buffer from pixel data
    size_t bufferSize = bytesPerRow * height;
    Napi::Buffer<uint8_t> buffer = Napi::Buffer<uint8_t>::Copy(env, (uint8_t*)pixelData, bufferSize);
    
    // Unlock IOSurface
    unlockIOSurface();
    
    // Return object with buffer and metadata
    Napi::Object result = Napi::Object::New(env);
    result.Set("buffer", buffer);
    result.Set("width", Napi::Number::New(env, width));
    result.Set("height", Napi::Number::New(env, height));
    result.Set("bytesPerRow", Napi::Number::New(env, bytesPerRow));
    
    return result;
}

// Unlock IOSurface
Napi::Value UnlockIOSurface(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    unlockIOSurface();
    return env.Undefined();
}

// Create native IOSurface layer (bypasses JS completely)
Napi::Value CreateNativeIOSurfaceLayer(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 5) {
        Napi::TypeError::New(env, "Need 5 parameters: windowId, x, y, width, height")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    if (!info[0].IsNumber() || !info[1].IsNumber() || !info[2].IsNumber() || 
        !info[3].IsNumber() || !info[4].IsNumber()) {
        Napi::TypeError::New(env, "All parameters must be numbers")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    uint32_t windowId = info[0].As<Napi::Number>().Uint32Value();
    float x = info[1].As<Napi::Number>().FloatValue();
    float y = info[2].As<Napi::Number>().FloatValue();
    float width = info[3].As<Napi::Number>().FloatValue();
    float height = info[4].As<Napi::Number>().FloatValue();
    
    void* layerPtr = createNativeIOSurfaceLayer(windowId, x, y, width, height);
    
    if (layerPtr == nullptr) {
        return env.Null();
    }
    
    // Return as external pointer (caller must manage lifetime)
    return Napi::External<void>::New(env, layerPtr);
}

// Update native layer frame
Napi::Value UpdateNativeIOSurfaceLayerFrame(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 5) {
        Napi::TypeError::New(env, "Need 5 parameters: layerPtr, x, y, width, height")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    
    if (!info[0].IsExternal() || !info[1].IsNumber() || !info[2].IsNumber() || 
        !info[3].IsNumber() || !info[4].IsNumber()) {
        Napi::TypeError::New(env, "Invalid parameters")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    
    void* layerPtr = info[0].As<Napi::External<void>>().Data();
    float x = info[1].As<Napi::Number>().FloatValue();
    float y = info[2].As<Napi::Number>().FloatValue();
    float width = info[3].As<Napi::Number>().FloatValue();
    float height = info[4].As<Napi::Number>().FloatValue();
    
    updateNativeIOSurfaceLayerFrame(layerPtr, x, y, width, height);
    return env.Undefined();
}

// Update native layer zPosition
Napi::Value UpdateNativeIOSurfaceLayerZPosition(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 1) {
        Napi::TypeError::New(env, "Need 1 parameter: zPosition")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    
    if (!info[0].IsNumber()) {
        Napi::TypeError::New(env, "zPosition must be a number")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    
    float zPosition = info[0].As<Napi::Number>().FloatValue();
    updateNativeIOSurfaceLayerZPosition(zPosition);
    return env.Undefined();
}

// Cleanup
Napi::Value CleanupIOSurfaceDisplay(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    cleanupIOSurfaceDisplay();
    return env.Undefined();
}

// Module initialization
Napi::Object Init(Napi::Env env, Napi::Object exports) {
    exports.Set(Napi::String::New(env, "initIOSurfaceDisplay"),
                Napi::Function::New(env, InitIOSurfaceDisplay));
    exports.Set(Napi::String::New(env, "initIOSurfaceDisplayFromMachPort"),
                Napi::Function::New(env, InitIOSurfaceDisplayFromMachPort));
    exports.Set(Napi::String::New(env, "getIOSurfacePixelData"),
                Napi::Function::New(env, GetIOSurfacePixelData));
    exports.Set(Napi::String::New(env, "unlockIOSurface"),
                Napi::Function::New(env, UnlockIOSurface));
    exports.Set(Napi::String::New(env, "createNativeIOSurfaceLayer"),
                Napi::Function::New(env, CreateNativeIOSurfaceLayer));
    exports.Set(Napi::String::New(env, "updateNativeIOSurfaceLayerFrame"),
                Napi::Function::New(env, UpdateNativeIOSurfaceLayerFrame));
    exports.Set(Napi::String::New(env, "updateNativeIOSurfaceLayerZPosition"),
                Napi::Function::New(env, UpdateNativeIOSurfaceLayerZPosition));
    exports.Set(Napi::String::New(env, "cleanupIOSurfaceDisplay"),
                Napi::Function::New(env, CleanupIOSurfaceDisplay));
    return exports;
}

NODE_API_MODULE(iosurface_display, Init)
