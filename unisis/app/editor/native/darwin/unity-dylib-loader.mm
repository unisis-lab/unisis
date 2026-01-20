#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <dlfcn.h>

// Unity runtime types
typedef void* (*UnityInitFunc)(int argc, char* argv[]);
typedef void (*UnityUnloadFunc)();
typedef void (*UnityRenderFunc)();
typedef void (*UnityPauseFunc)(int pause);
typedef void (*UnitySendMessageFunc)(const char* obj, const char* method, const char* msg);

// Unity runtime handle
static void* gUnityHandle = nil;
static NSView* gUnityView = nil;
static NSView* gParentView = nil;
static UnityInitFunc gUnityInit = nil;
static UnityUnloadFunc gUnityUnload = nil;
static UnityRenderFunc gUnityRender = nil;
static UnityPauseFunc gUnityPause = nil;
static UnitySendMessageFunc gUnitySendMessage = nil;

// Forward declarations
void* getNSViewFromWindowId(uint32_t windowId);

extern "C" {
    // Get NSView from window ID
    void* getNSViewFromWindowId(uint32_t windowId) {
        @autoreleasepool {
            NSArray* windows = [NSApplication sharedApplication].windows;
            for (NSWindow* window in windows) {
                NSInteger winNum = [window windowNumber];
                if (winNum == windowId) {
                    return (__bridge void*)[window contentView];
                }
            }
            // Fallback: get first Electron window
            for (NSWindow* window in windows) {
                NSString* className = NSStringFromClass([window class]);
                if ([className containsString:@"Electron"] || [className containsString:@"Browser"]) {
                    return (__bridge void*)[window contentView];
                }
            }
            return nil;
        }
    }
    
    // Initialize Unity by loading dylib
    int initUnity(const char* dylibPath, const char* dataPath, uint32_t windowId) {
        @autoreleasepool {
            if (gUnityHandle != nil) {
                NSLog(@"Unity already initialized");
                return 1;
            }
            
            // Get parent view
            void* viewPtr = getNSViewFromWindowId(windowId);
            if (viewPtr == nil) {
                NSLog(@"Error: Cannot get view from window ID");
                return 0;
            }
            
            gParentView = (__bridge NSView*)viewPtr;
            if (gParentView == nil) {
                NSLog(@"Error: Parent view is nil");
                return 0;
            }
            
            // Load UnityPlayer.dylib
            NSString* dylibPathStr = [NSString stringWithUTF8String:dylibPath];
            gUnityHandle = dlopen([dylibPathStr UTF8String], RTLD_LAZY | RTLD_GLOBAL);
            
            if (gUnityHandle == nil) {
                NSLog(@"Error loading UnityPlayer.dylib: %s", dlerror());
                return 0;
            }
            
            // Get Unity function pointers
            gUnityInit = (UnityInitFunc)dlsym(gUnityHandle, "UnityInit");
            gUnityUnload = (UnityUnloadFunc)dlsym(gUnityHandle, "UnityUnload");
            gUnityRender = (UnityRenderFunc)dlsym(gUnityHandle, "UnityRender");
            gUnityPause = (UnityPauseFunc)dlsym(gUnityHandle, "UnityPause");
            gUnitySendMessage = (UnitySendMessageFunc)dlsym(gUnityHandle, "UnitySendMessage");
            
            if (gUnityInit == nil) {
                NSLog(@"Error: UnityInit function not found in dylib");
                dlclose(gUnityHandle);
                gUnityHandle = nil;
                return 0;
            }
            
            // Set data path
            NSString* dataPathStr = [NSString stringWithUTF8String:dataPath];
            setenv("UNITY_DATA_PATH", [dataPathStr UTF8String], 1);
            
            // Initialize Unity
            int argc = 0;
            char* argv[] = {nil};
            void* result = gUnityInit(argc, argv);
            
            if (result == nil) {
                NSLog(@"Error: UnityInit failed");
                dlclose(gUnityHandle);
                gUnityHandle = nil;
                return 0;
            }
            
            // Get Unity view (this might need to be adjusted based on Unity API)
            // For now, we'll create a placeholder view
            gUnityView = [[NSView alloc] initWithFrame:[gParentView bounds]];
            [gUnityView setAutoresizingMask:NSViewWidthSizable | NSViewHeightSizable];
            [gParentView addSubview:gUnityView];
            
            NSLog(@"Unity initialized successfully");
            return 1;
        }
    }
    
    // Send message to Unity
    void sendMessageToUnity(const char* gameObject, const char* method, const char* message) {
        if (gUnitySendMessage == nil) {
            NSLog(@"Warning: Unity not initialized, cannot send message");
            return;
        }
        gUnitySendMessage(gameObject, method, message);
    }
    
    // Quit Unity
    void quitUnity() {
        if (gUnityHandle != nil) {
            if (gUnityView != nil) {
                [gUnityView removeFromSuperview];
                gUnityView = nil;
            }
            if (gUnityUnload != nil) {
                gUnityUnload();
            }
            dlclose(gUnityHandle);
            gUnityHandle = nil;
            gParentView = nil;
            NSLog(@"Unity quit");
        }
    }
    
    // Check if Unity is ready
    int isUnityReady() {
        return (gUnityHandle != nil) ? 1 : 0;
    }
}
