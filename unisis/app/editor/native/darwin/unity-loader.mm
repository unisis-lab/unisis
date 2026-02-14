#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <UnityFramework/UnityFramework.h>

// Unity Framework instance
static UnityFramework* gUFW = nil;
static NSView* gUnityView = nil;
static NSView* gParentView = nil;

// Get Electron window's NSView (via window ID)
extern "C" {
    void* getNSViewFromWindowId(uint32_t windowId) {
        @autoreleasepool {
            // Find corresponding NSWindow via window ID
            // Electron uses window ID to identify windows
            NSArray* windows = [NSApplication sharedApplication].windows;
            for (NSWindow* window in windows) {
                // Try to get via window's contentView
                // Note: This requires Electron window to be already created
                if ([window contentView]) {
                    return (__bridge void*)[window contentView];
                }
            }
            return nil;
        }
    }
    
    int initUnity(const char* frameworkPath, uint32_t windowId) {
        @autoreleasepool {
            if (gUFW != nil) {
                NSLog(@"Unity already initialized");
                return 1;
            }
            
            // Get NSView via window ID
            void* viewPtr = getNSViewFromWindowId(windowId);
            if (viewPtr == nil) {
                NSLog(@"Error: Cannot get view via window ID");
                return 0;
            }
            
            NSView* parentView = (__bridge NSView*)viewPtr;
            if (parentView == nil) {
                NSLog(@"Error: Parent view is null");
                return 0;
            }
            
            // Load Unity Framework
            NSString* frameworkPathStr = [NSString stringWithUTF8String:frameworkPath];
            NSBundle* bundle = [NSBundle bundleWithPath:frameworkPathStr];
            
            if (bundle == nil) {
                NSLog(@"Error: Cannot find Unity Framework: %@", frameworkPathStr);
                return 0;
            }
            
            if (![bundle load]) {
                NSLog(@"Error: Cannot load Unity Framework");
                return 0;
            }
            
            // Get Unity Framework instance
            Class principalClass = [bundle principalClass];
            if (principalClass == nil) {
                NSLog(@"Error: Cannot get Unity Framework principal class");
                return 0;
            }
            
            UnityFramework* ufw = [principalClass getInstance];
            if (ufw == nil) {
                NSLog(@"Error: Cannot get Unity Framework instance");
                return 0;
            }
            
            // Launch Unity (headless mode)
            if (![ufw appLaunch]) {
                NSLog(@"Error: Unity launch failed");
                return 0;
            }
            
            gUFW = ufw;
            gParentView = parentView;
            
            // Get Unity view
            gUnityView = [[ufw appController] unityView];
            if (gUnityView == nil) {
                NSLog(@"Error: Cannot get Unity view");
                return 0;
            }
            
            // Set Unity view's frame and autoresizing
            [gUnityView setFrame:[parentView bounds]];
            [gUnityView setAutoresizingMask:NSViewWidthSizable | NSViewHeightSizable];
            
            // Add Unity view to parent view
            [parentView addSubview:gUnityView];
            
            NSLog(@"Unity initialized successfully");
            return 1;
        }
    }
    
    // Send message to Unity
    void sendMessageToUnity(const char* gameObject, const char* method, const char* message) {
        @autoreleasepool {
            if (gUFW == nil) {
                NSLog(@"Warning: Unity not initialized, cannot send message");
                return;
            }
            
            NSString* go = [NSString stringWithUTF8String:gameObject];
            NSString* func = [NSString stringWithUTF8String:method];
            NSString* msg = [NSString stringWithUTF8String:message];
            
            [gUFW sendMessageToGOWithName:go functionName:func message:msg];
        }
    }
    
    // Quit Unity
    void quitUnity() {
        @autoreleasepool {
            if (gUFW != nil) {
                // Remove Unity view from parent view
                if (gUnityView != nil && gParentView != nil) {
                    [gUnityView removeFromSuperview];
                }
                
                // Unload Unity
                [gUFW unloadApplication];
                gUFW = nil;
                gUnityView = nil;
                gParentView = nil;
                
                NSLog(@"Unity has quit");
            }
        }
    }
    
    // Check if Unity is initialized
    int isUnityReady() {
        return (gUFW != nil) ? 1 : 0;
    }
}
