#include <napi.h>
#include <string>

// Declare C functions
extern "C" {
    void* getNSViewFromWindowId(uint32_t windowId);
    int initUnity(const char* appPath, uint32_t windowId);
    void sendMessageToUnity(const char* gameObject, const char* method, const char* message);
    void quitUnity();
    int isUnityReady();
}

// Get NSView (helper function)
Napi::Value GetNSViewFromWindowId(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 1 || !info[0].IsNumber()) {
        Napi::TypeError::New(env, "Need 1 number parameter: windowId")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    uint32_t windowId = info[0].As<Napi::Number>().Uint32Value();
    void* viewPtr = getNSViewFromWindowId(windowId);
    
    if (viewPtr == nullptr) {
        return env.Null();
    }
    
    return Napi::Number::New(env, reinterpret_cast<uintptr_t>(viewPtr));
}

// Initialize Unity
Napi::Value InitUnity(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 2) {
        Napi::TypeError::New(env, "Need 2 parameters: appPath, windowId")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    if (!info[0].IsString()) {
        Napi::TypeError::New(env, "First parameter must be string (appPath)")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    if (!info[1].IsNumber()) {
        Napi::TypeError::New(env, "Second parameter must be number (windowId)")
            .ThrowAsJavaScriptException();
        return env.Null();
    }
    
    std::string appPath = info[0].As<Napi::String>().Utf8Value();
    uint32_t windowId = info[1].As<Napi::Number>().Uint32Value();
    
    int result = initUnity(appPath.c_str(), windowId);
    return Napi::Number::New(env, result);
}

// Send message to Unity
Napi::Value SendMessageToUnity(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    
    if (info.Length() < 3) {
        Napi::TypeError::New(env, "Need 3 parameters: gameObject, method, message")
            .ThrowAsJavaScriptException();
        return env.Undefined();
    }
    
    std::string gameObject = info[0].As<Napi::String>().Utf8Value();
    std::string method = info[1].As<Napi::String>().Utf8Value();
    std::string message = info[2].As<Napi::String>().Utf8Value();
    
    sendMessageToUnity(gameObject.c_str(), method.c_str(), message.c_str());
    return env.Undefined();
}

// Quit Unity
Napi::Value QuitUnity(const Napi::CallbackInfo& info) {
    quitUnity();
    return info.Env().Undefined();
}

// Check if Unity is ready
Napi::Value IsUnityReady(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    int ready = isUnityReady();
    return Napi::Boolean::New(env, ready == 1);
}

// Initialize module
Napi::Object Init(Napi::Env env, Napi::Object exports) {
    exports.Set(
        Napi::String::New(env, "getNSViewFromWindowId"),
        Napi::Function::New(env, GetNSViewFromWindowId)
    );
    exports.Set(
        Napi::String::New(env, "initUnity"),
        Napi::Function::New(env, InitUnity)
    );
    exports.Set(
        Napi::String::New(env, "sendMessageToUnity"),
        Napi::Function::New(env, SendMessageToUnity)
    );
    exports.Set(
        Napi::String::New(env, "quitUnity"),
        Napi::Function::New(env, QuitUnity)
    );
    exports.Set(
        Napi::String::New(env, "isUnityReady"),
        Napi::Function::New(env, IsUnityReady)
    );
    return exports;
}

NODE_API_MODULE(unity_loader, Init)
