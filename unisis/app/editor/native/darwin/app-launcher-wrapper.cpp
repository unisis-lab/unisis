#include <napi.h>

// External function declarations
extern "C" int launchApplication(const char* appPath, const char** args, int argCount);
extern "C" int killApplicationByName(const char* processName);

// Launch application wrapper
Napi::Value LaunchApplication(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    if (info.Length() < 1 || !info[0].IsString()) {
        Napi::TypeError::New(env, "Expected at least 1 string argument: appPath")
            .ThrowAsJavaScriptException();
        return env.Null();
    }

    std::string appPath = info[0].As<Napi::String>().Utf8Value();
    std::vector<std::string> args;

    // Parse arguments array if provided
    if (info.Length() >= 2 && info[1].IsArray()) {
        Napi::Array argsArray = info[1].As<Napi::Array>();
        for (uint32_t i = 0; i < argsArray.Length(); i++) {
            Napi::Value argVal = argsArray[i];
            if (argVal.IsString()) {
                args.push_back(argVal.As<Napi::String>().Utf8Value());
            }
        }
    }

    // Convert to C arrays
    std::vector<const char*> cArgs;
    for (const auto& arg : args) {
        cArgs.push_back(arg.c_str());
    }

    // Call native function
    int result = launchApplication(appPath.c_str(), cArgs.data(), static_cast<int>(cArgs.size()));

    return Napi::Number::New(env, result);
}

// Kill application by name wrapper
Napi::Value KillApplicationByName(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();

    if (info.Length() < 1 || !info[0].IsString()) {
        Napi::TypeError::New(env, "Expected 1 string argument: processName")
            .ThrowAsJavaScriptException();
        return env.Null();
    }

    std::string processName = info[0].As<Napi::String>().Utf8Value();
    int result = killApplicationByName(processName.c_str());

    return Napi::Number::New(env, result);
}

Napi::Object Init(Napi::Env env, Napi::Object exports) {
    exports.Set(Napi::String::New(env, "launchApplication"),
                Napi::Function::New(env, LaunchApplication));
    exports.Set(Napi::String::New(env, "killApplicationByName"),
                Napi::Function::New(env, KillApplicationByName));
    return exports;
}

NODE_API_MODULE(app_launcher, Init)