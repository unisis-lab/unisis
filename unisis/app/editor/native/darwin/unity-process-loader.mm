#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <Carbon/Carbon.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ApplicationServices/ApplicationServices.h>

// Unity process and window
static NSRunningApplication* gUnityApp = nil;
static NSWindow* gUnityWindow = nil;
static NSView* gUnityView = nil;
static NSView* gParentView = nil;
static NSWindow* gParentWindow = nil;
static pid_t gUnityPID = 0;
static CGWindowID gUnityWindowID = 0;
static AXUIElementRef gUnityAXWindow = nil;
static NSTimer* gPositionTimer = nil;
static id gWindowObserver = nil;

// Forward declarations
void waitForUnityWindow();
void embedUnityWindow();

// Get NSView from window ID
extern "C" {
    void* getNSViewFromWindowId(uint32_t windowId) {
        @autoreleasepool {
            NSArray* windows = [NSApplication sharedApplication].windows;
            for (NSWindow* window in windows) {
                NSInteger winNum = [window windowNumber];
                if (winNum == windowId) {
                    NSView* contentView = [window contentView];
                    if (contentView != nil) {
                        // In Electron, we need to get the web view
                        // The Unity view container is in the HTML, we'll calculate its position
                        // For now, return the content view - we'll calculate the Unity view bounds in embedUnityWindow
                        return (__bridge void*)contentView;
                    }
                }
            }
            // Fallback: return first window's content view
            for (NSWindow* window in windows) {
                if ([window contentView]) {
                    return (__bridge void*)[window contentView];
                }
            }
            return nil;
        }
    }
    
    // Launch Unity app and embed its window
    int initUnity(const char* appPath, uint32_t windowId) {
        @autoreleasepool {
            if (gUnityApp != nil) {
                NSLog(@"Unity already initialized");
                return 1;
            }
            
            // Get parent view from Electron window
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
            
            gParentWindow = [gParentView window];
            if (gParentWindow == nil) {
                NSLog(@"Error: Parent view has no window");
                return 0;
            }
            
            // Launch Unity app
            NSString* appPathStr = [NSString stringWithUTF8String:appPath];
            NSURL* appURL = [NSURL fileURLWithPath:appPathStr];
            
            NSError* error = nil;
            NSWorkspace* workspace = [NSWorkspace sharedWorkspace];
            
            NSRunningApplication* app = [workspace launchApplicationAtURL:appURL
                                                                 options:NSWorkspaceLaunchDefault
                                                                   configuration:@{
                                                                       NSWorkspaceLaunchConfigurationArguments: @[@"-parentHWND", [NSString stringWithFormat:@"%u", windowId]]
                                                                   }
                                                                     error:&error];
            
            if (error != nil || app == nil) {
                NSLog(@"Error launching Unity app: %@", error);
                return 0;
            }
            
            gUnityApp = app;
            gUnityPID = [app processIdentifier];
            
            // Wait for Unity window to appear
            dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
                waitForUnityWindow();
            });
            
            NSLog(@"Unity app launched, PID: %d", gUnityPID);
            return 1;
        }
    }
}

void waitForUnityWindow() {
    int attempts = 0;
    while (attempts < 100) { // Wait up to 10 seconds
        @autoreleasepool {
            // Use CGWindowListCopyWindowInfo to find Unity windows by PID
            CFArrayRef windowList = CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, kCGNullWindowID);
            if (windowList != nil) {
                NSArray* windowsInfo = (__bridge NSArray*)windowList;
                
                for (NSDictionary* windowInfo in windowsInfo) {
                    NSNumber* pid = windowInfo[(id)kCGWindowOwnerPID];
                    if (pid && [pid intValue] == gUnityPID) {
                        NSNumber* windowID = windowInfo[(id)kCGWindowNumber];
                        NSDictionary* bounds = windowInfo[(id)kCGWindowBounds];
                        
                        gUnityWindowID = [windowID unsignedIntValue];
                        NSLog(@"Found Unity window: PID=%d, CGWindowID=%u, Bounds=%@", 
                              [pid intValue], gUnityWindowID, bounds);
                        
                        // Try to get NSWindow from CGWindowID
                        // Use Accessibility API to get the window
                        AXUIElementRef appRef = AXUIElementCreateApplication(gUnityPID);
                        if (appRef != nil) {
                            CFArrayRef windows;
                            if (AXUIElementCopyAttributeValues(appRef, kAXWindowsAttribute, 0, 100, &windows) == kAXErrorSuccess) {
                                if (windows != nil && CFArrayGetCount(windows) > 0) {
                                    // Get the first (main) window
                                    AXUIElementRef axWindow = (AXUIElementRef)CFArrayGetValueAtIndex(windows, 0);
                                    
                                    // Try to get NSWindow from AXUIElement
                                    // This is tricky, we'll use a different approach
                                    CFRelease(windows);
                                }
                                CFRelease(appRef);
                            }
                        }
                        
                        // Directly embed using CGWindowID
                        CFRelease(windowList);
                        embedUnityWindow();
                        return;
                    }
                }
                CFRelease(windowList);
            }
            
            if (attempts % 10 == 0) {
                // Check if Unity process is still running
                NSRunningApplication* unityApp = [NSRunningApplication runningApplicationWithProcessIdentifier:gUnityPID];
                if (unityApp == nil) {
                    NSLog(@"Error: Unity process (PID: %d) is not running", gUnityPID);
                    return;
                }
                NSLog(@"Waiting for Unity window... (attempt %d/100, PID: %d, App: %@)", 
                      attempts, gUnityPID, [unityApp localizedName]);
            }
            usleep(100000); // Wait 100ms
            attempts++;
        }
    }
    NSLog(@"Warning: Unity window not found after timeout");
}

void embedUnityWindow() {
    // Must run on main thread
    if (![NSThread isMainThread]) {
        dispatch_sync(dispatch_get_main_queue(), ^{
            embedUnityWindow();
        });
        return;
    }
    
    @autoreleasepool {
        if (gUnityWindowID == 0 || gParentView == nil || gParentWindow == nil) {
            NSLog(@"Error: Missing Unity window ID or parent view/window");
            return;
        }
        
        // Calculate parent view's screen position and size
        NSRect parentFrame = [gParentView bounds];
        NSRect parentFrameInWindow = [gParentView convertRect:parentFrame toView:nil];
        NSRect parentFrameInScreen = [gParentWindow convertRectToScreen:parentFrameInWindow];
        
        // Use Accessibility API to control Unity window
        AXUIElementRef appRef = AXUIElementCreateApplication(gUnityPID);
        if (appRef != nil) {
            CFArrayRef windows;
            if (AXUIElementCopyAttributeValues(appRef, kAXWindowsAttribute, 0, 100, &windows) == kAXErrorSuccess) {
                if (windows != nil && CFArrayGetCount(windows) > 0) {
                    AXUIElementRef axWindow = (AXUIElementRef)CFArrayGetValueAtIndex(windows, 0);
                    
                    // Store reference to AX window for timer updates
                    gUnityAXWindow = axWindow;
                    CFRetain(gUnityAXWindow); // Retain since we'll use it in timer
                    
                    // Function to update window position and size
                    void (^updateWindowPosition)(void) = ^{
                        if (gParentView == nil || gParentWindow == nil || gUnityAXWindow == nil) {
                            return;
                        }
                        
                        // Calculate Unity view container bounds
                        // The Unity view is in .unity-view-placeholder div
                        // We need to estimate its position based on the window layout
                        // Toolbar height: ~40px, Unity view header: ~40px
                        // Left panel: ~250px, Right panel: ~300px
                        NSRect windowFrame = [gParentWindow frame];
                        CGFloat toolbarHeight = 40;
                        CGFloat unityHeaderHeight = 40;
                        CGFloat leftPanelWidth = 250;
                        CGFloat rightPanelWidth = 300;
                        CGFloat statusBarHeight = 20;
                        
                        // Calculate Unity view container bounds in window coordinates
                        CGFloat unityViewX = leftPanelWidth;
                        CGFloat unityViewY = toolbarHeight + unityHeaderHeight;
                        CGFloat unityViewWidth = windowFrame.size.width - leftPanelWidth - rightPanelWidth;
                        CGFloat unityViewHeight = windowFrame.size.height - toolbarHeight - unityHeaderHeight - statusBarHeight;
                        
                        // DRASTICALLY REDUCE SIZE - use fixed small size for testing
                        // Set to a fixed small size (e.g., 400x300)
                        CGFloat fixedWidth = 400;
                        CGFloat fixedHeight = 300;
                        
                        // Center it in the original area
                        CGFloat originalWidth = windowFrame.size.width - leftPanelWidth - rightPanelWidth;
                        CGFloat originalHeight = windowFrame.size.height - toolbarHeight - unityHeaderHeight - statusBarHeight;
                        unityViewX = leftPanelWidth + (originalWidth - fixedWidth) / 2;
                        unityViewY = toolbarHeight + unityHeaderHeight + (originalHeight - fixedHeight) / 2;
                        unityViewWidth = fixedWidth;
                        unityViewHeight = fixedHeight;
                        
                        NSRect unityViewBounds = NSMakeRect(
                            unityViewX,
                            unityViewY,
                            unityViewWidth,
                            unityViewHeight
                        );
                        
                        // Convert to screen coordinates
                        NSRect unityViewInScreen = [gParentWindow convertRectToScreen:unityViewBounds];
                        
                        // macOS screen coordinates: origin is at bottom-left
                        NSScreen* screen = [gParentWindow screen];
                        if (screen == nil) {
                            screen = [NSScreen mainScreen];
                        }
                        NSRect screenFrame = [screen frame];
                        
                        // Calculate Y position (macOS uses bottom-left origin)
                        CGFloat screenY = screenFrame.size.height - unityViewInScreen.origin.y - unityViewInScreen.size.height;
                        
                        // Set window position
                        CGPoint position = CGPointMake(unityViewInScreen.origin.x, screenY);
                        AXValueRef positionValue = AXValueCreate(kAXValueTypeCGPoint, &position);
                        if (positionValue != nil) {
                            AXError err = AXUIElementSetAttributeValue(gUnityAXWindow, kAXPositionAttribute, positionValue);
                            if (err != kAXErrorSuccess) {
                                NSLog(@"Failed to set Unity window position: %d", err);
                            }
                            CFRelease(positionValue);
                        }
                        
                        // Find Unity NSWindow and set size directly (Accessibility API fails)
                        NSArray* allWindows = [NSApplication sharedApplication].windows;
                        for (NSWindow* window in allWindows) {
                            if ([window windowNumber] == gUnityWindowID) {
                                gUnityWindow = window;
                                
                                // Set window size DIRECTLY using NSWindow (not Accessibility API)
                                NSRect newFrame = NSMakeRect(
                                    unityViewInScreen.origin.x,
                                    unityViewInScreen.origin.y,
                                    unityViewInScreen.size.width,
                                    unityViewInScreen.size.height
                                );
                                [window setFrame:newFrame display:YES];
                                
                                // Make it borderless (remove title bar)
                                [window setStyleMask:NSWindowStyleMaskBorderless];
                                [window setOpaque:YES];
                                [window setBackgroundColor:[NSColor blackColor]];
                                [window setHasShadow:NO];
                                
                                // Make it a child window of Electron (this makes it move with parent)
                                if (![[gParentWindow childWindows] containsObject:window]) {
                                    [gParentWindow addChildWindow:window ordered:NSWindowAbove];
                                }
                                
                                // Set window level to be MUCH HIGHER than parent (always on top)
                                // Use a very high level to ensure it stays above Electron
                                [window setLevel:NSModalPanelWindowLevel]; // Modal panel level = very high, above normal windows
                                
                                // Force window to front immediately
                                [window orderFront:nil];
                                [window makeKeyAndOrderFront:nil];
                                
                                // Set collection behavior
                                [window setCollectionBehavior:NSWindowCollectionBehaviorCanJoinAllSpaces | 
                                                              NSWindowCollectionBehaviorStationary];
                                
                                // Make window ignore activation (so clicking Electron doesn't hide it)
                                [window setIgnoresMouseEvents:NO]; // Unity content should receive mouse events
                                
                                NSLog(@"Unity window frame set directly: %.0f,%.0f %.0fx%.0f", 
                                      newFrame.origin.x, newFrame.origin.y, 
                                      newFrame.size.width, newFrame.size.height);
                                
                                break;
                            }
                        }
                        
                        // Also try to set size via Accessibility API (as backup)
                        CGSize size = CGSizeMake(unityViewInScreen.size.width, 
                                                unityViewInScreen.size.height);
                        AXValueRef sizeValue = AXValueCreate(kAXValueTypeCGSize, &size);
                        if (sizeValue != nil) {
                            AXError err = AXUIElementSetAttributeValue(gUnityAXWindow, kAXSizeAttribute, sizeValue);
                            if (err != kAXErrorSuccess) {
                                // Ignore error - we set it directly via NSWindow above
                            }
                            CFRelease(sizeValue);
                        }
                        
                        NSLog(@"Unity window positioned: x=%.0f, y=%.0f, w=%.0f, h=%.0f (Unity view bounds: %.0f,%.0f %.0fx%.0f)", 
                              position.x, position.y, size.width, size.height,
                              unityViewBounds.origin.x, unityViewBounds.origin.y, 
                              unityViewBounds.size.width, unityViewBounds.size.height);
                    };
                    
                    // Initial positioning
                    updateWindowPosition();
                    
                    // Add observer for window activation to keep Unity on top
                    if (gParentWindow != nil && gUnityWindow != nil) {
                        [[NSNotificationCenter defaultCenter] addObserverForName:NSWindowDidBecomeKeyNotification
                                                                          object:gParentWindow
                                                                           queue:nil
                                                                      usingBlock:^(NSNotification* note) {
                            // When Electron window becomes key, force Unity to front
                            if (gUnityWindow != nil) {
                                dispatch_async(dispatch_get_main_queue(), ^{
                                    [gUnityWindow orderFront:nil];
                                    [gUnityWindow setLevel:NSModalPanelWindowLevel];
                                });
                            }
                        }];
                        
                        [[NSNotificationCenter defaultCenter] addObserverForName:NSWindowDidBecomeMainNotification
                                                                          object:gParentWindow
                                                                           queue:nil
                                                                      usingBlock:^(NSNotification* note) {
                            // When Electron window becomes main, force Unity to front
                            if (gUnityWindow != nil) {
                                dispatch_async(dispatch_get_main_queue(), ^{
                                    [gUnityWindow orderFront:nil];
                                    [gUnityWindow setLevel:NSModalPanelWindowLevel];
                                });
                            }
                        }];
                    }
                    
                    // Create a timer to keep window positioned correctly when parent moves
                    // Also ensure it stays on top
                    gPositionTimer = [NSTimer scheduledTimerWithTimeInterval:0.016 // ~60fps for better responsiveness
                                                                       repeats:YES
                                                                         block:^(NSTimer *timer) {
                        @autoreleasepool {
                            if (gUnityPID == 0 || gParentView == nil || gParentWindow == nil || gUnityAXWindow == nil) {
                                [timer invalidate];
                                gPositionTimer = nil;
                                if (gUnityAXWindow != nil) {
                                    CFRelease(gUnityAXWindow);
                                    gUnityAXWindow = nil;
                                }
                                return;
                            }
                            
                            updateWindowPosition();
                            
                            // Force Unity window to stay on top - VERY AGGRESSIVE
                            if (gUnityWindow != nil) {
                                // Continuously force it to front
                                [gUnityWindow orderFront:nil];
                                
                                // Keep it at modal panel level (very high)
                                if ([gUnityWindow level] != NSModalPanelWindowLevel) {
                                    [gUnityWindow setLevel:NSModalPanelWindowLevel];
                                }
                                
                                // Also ensure parent window doesn't cover it
                                if (gParentWindow != nil) {
                                    // Make sure parent is below Unity
                                    if ([gParentWindow level] >= [gUnityWindow level]) {
                                        [gParentWindow setLevel:[gUnityWindow level] - 1];
                                    }
                                }
                            }
                        }
                    }];
                    
                    CFRelease(windows);
                }
                CFRelease(appRef);
            }
        }
        
        NSLog(@"Unity window embedded successfully");
    }
}

extern "C" {
    // Send message to Unity (via AppleScript or other IPC)
    void sendMessageToUnity(const char* gameObject, const char* method, const char* message) {
        if (gUnityPID == 0) {
            NSLog(@"Warning: Unity not initialized, cannot send message");
            return;
        }
        
        // TODO: Implement IPC mechanism (e.g., named pipe, socket, etc.)
        NSLog(@"Send message to Unity: %s.%s(%s)", gameObject, method, message);
    }
    
    // Quit Unity
    void quitUnity() {
        @autoreleasepool {
            // Remove observers
            if (gParentWindow != nil) {
                [[NSNotificationCenter defaultCenter] removeObserver:gWindowObserver];
                gWindowObserver = nil;
            }
            
            // Stop position timer
            if (gPositionTimer != nil) {
                [gPositionTimer invalidate];
                gPositionTimer = nil;
            }
            
            // Release AX window reference
            if (gUnityAXWindow != nil) {
                CFRelease(gUnityAXWindow);
                gUnityAXWindow = nil;
            }
            
            if (gUnityApp != nil) {
                // Remove child window relationship
                if (gUnityWindow != nil) {
                    NSWindow* parentWindow = [gParentView window];
                    if (parentWindow != nil) {
                        [parentWindow removeChildWindow:gUnityWindow];
                    }
                }
                
                [gUnityApp terminate];
                gUnityApp = nil;
                gUnityWindow = nil;
                gUnityView = nil;
                gParentView = nil;
                gParentWindow = nil;
                gUnityPID = 0;
                gUnityWindowID = 0;
                NSLog(@"Unity quit");
            }
        }
    }
    
    // Check if Unity is ready
    int isUnityReady() {
        return (gUnityApp != nil && gUnityWindow != nil) ? 1 : 0;
    }
}
