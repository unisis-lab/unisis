#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <CoreVideo/CoreVideo.h>
#import <QuartzCore/QuartzCore.h>
#import <mach/mach.h>
#import <servers/bootstrap.h>
#import <dispatch/dispatch.h>

// Message structure for mach_msg
typedef struct {
    mach_msg_header_t header;
    mach_msg_body_t body;
    mach_msg_port_descriptor_t port_descriptor;
} MachPortMessage;

// IOSurface display helper
static IOSurfaceRef gDisplaySurface = nil;
static id<MTLDevice> gMetalDevice = nil;
static id<MTLCommandQueue> gCommandQueue = nil;
static id<MTLTexture> gDisplayTexture = nil;
static CALayer* gDisplayLayer = nil;
static NSView* gDisplayContainerView = nil;
static dispatch_source_t gDisplayTimer = nil;
static id<MTLComputePipelineState> gSwapRBComputePipeline = nil;

// Metal shader source for swapping R and B channels
static const char* gSwapRBShaderSource = R"(
#include <metal_stdlib>
using namespace metal;

kernel void swapRBChannels(
    texture2d<float, access::read> sourceTexture [[texture(0)]],
    texture2d<float, access::write> destTexture [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= destTexture.get_width() || gid.y >= destTexture.get_height()) {
        return;
    }

    // 1:1 sampling (no manual scale) + vertical flip.
    // Display scaling is handled by layer frame/contentsGravity for smoother output.
    uint srcH = sourceTexture.get_height();
    uint srcY = (srcH - 1u) - gid.y;
    float4 color = sourceTexture.read(uint2(gid.x, srcY));
    // Swap R and B: (B, G, R, A)
    float4 swapped = float4(color.b, color.g, color.r, color.a);
    destTexture.write(swapped, gid);
}
)";

extern "C" {
    // Set Unity render dimensions for proportional scaling
    void setUnityRenderDimensions(uint32_t width, uint32_t height);

    // Initialize IOSurface display from Unity's IOSurface Mach Port
    int initIOSurfaceDisplay(uint32_t surfaceID, uint32_t width, uint32_t height) {
        @autoreleasepool {
            if (gDisplaySurface != nil) {
                NSLog(@"IOSurface display already initialized");
                return 1;
            }
            
            // Try to lookup by ID first (for same-process)
            gDisplaySurface = IOSurfaceLookup(surfaceID);
            if (gDisplaySurface == nil) {
                NSLog(@"Warning: Failed to lookup IOSurface with ID: %u (may need mach port)", surfaceID);
                // Cannot proceed without valid IOSurface
                return 0;
            }
            
            // Create Metal device
            gMetalDevice = MTLCreateSystemDefaultDevice();
            if (gMetalDevice == nil) {
                NSLog(@"Error: Failed to create Metal device");
                CFRelease(gDisplaySurface);
                gDisplaySurface = nil;
                return 0;
            }
            
            // Create command queue
            gCommandQueue = [gMetalDevice newCommandQueue];
            if (gCommandQueue == nil) {
                NSLog(@"Error: Failed to create command queue");
                CFRelease(gDisplaySurface);
                gDisplaySurface = nil;
                return 0;
            }
            
            // Create Metal texture from IOSurface.
            // CRITICAL: Always use IOSurface's REAL size, not the display-view size passed from Electron.
            // Using view size here causes top-left cropping when source is larger (e.g. 1920x1080 -> 1240x770).
            size_t surfaceWidth = IOSurfaceGetWidth(gDisplaySurface);
            size_t surfaceHeight = IOSurfaceGetHeight(gDisplaySurface);
            if (surfaceWidth == 0 || surfaceHeight == 0) {
                surfaceWidth = width;
                surfaceHeight = height;
            }
            MTLTextureDescriptor* textureDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                     width:(NSUInteger)surfaceWidth
                                                                                                    height:(NSUInteger)surfaceHeight
                                                                                                 mipmapped:NO];
            textureDesc.usage = MTLTextureUsageShaderRead;
            textureDesc.storageMode = MTLStorageModeShared;
            
            gDisplayTexture = [gMetalDevice newTextureWithDescriptor:textureDesc iosurface:gDisplaySurface plane:0];
            if (gDisplayTexture == nil) {
                NSLog(@"Error: Failed to create Metal texture from IOSurface");
                CFRelease(gDisplaySurface);
                gDisplaySurface = nil;
                return 0;
            }
            NSLog(@"IOSurface source size: %zux%zu (requested init size: %ux%u)", surfaceWidth, surfaceHeight, width, height);
            
            // Create compute shader pipeline for swapping R and B channels
            NSError* shaderError = nil;
            id<MTLLibrary> shaderLibrary = [gMetalDevice newLibraryWithSource:[NSString stringWithUTF8String:gSwapRBShaderSource] options:nil error:&shaderError];
            if (shaderLibrary == nil) {
                NSLog(@"Error: Failed to create shader library: %@", shaderError);
            } else {
                id<MTLFunction> swapRBFunction = [shaderLibrary newFunctionWithName:@"swapRBChannels"];
                if (swapRBFunction == nil) {
                    NSLog(@"Error: Failed to find swapRBChannels function");
                } else {
                    gSwapRBComputePipeline = [gMetalDevice newComputePipelineStateWithFunction:swapRBFunction error:&shaderError];
                    if (gSwapRBComputePipeline == nil) {
                        NSLog(@"Error: Failed to create compute pipeline: %@", shaderError);
                    } else {
                        NSLog(@"Successfully created compute pipeline for R/B channel swap");
                    }
                }
            }
            
            // Set Unity render dimensions for proportional 3D layer scaling
            setUnityRenderDimensions(width, height);

            NSLog(@"IOSurface display initialized: ID=%u, %dx%d", surfaceID, width, height);
            return 1;
        }
    }
    
    // Initialize IOSurface display from Unity's IOSurface ID (using global IOSurface)
    // With kIOSurfaceIsGlobal=YES, we can directly use IOSurfaceLookup(surfaceID) across processes
    int initIOSurfaceDisplayFromMachPort(mach_port_t machPort, uint32_t width, uint32_t height) {
        @autoreleasepool {
            if (gDisplaySurface != nil) {
                NSLog(@"IOSurface display already initialized");
                return 1;
            }
            
            // Read Unity IOSurface ID from file (format: "SurfaceID:MachPort:ProcessID")
            NSString* tempDir = NSTemporaryDirectory();
            NSString* filePath = [tempDir stringByAppendingPathComponent:@"unity_iosurface_id.txt"];
            NSString* content = [NSString stringWithContentsOfFile:filePath encoding:NSUTF8StringEncoding error:nil];
            
            if (!content) {
                NSLog(@"Error: Cannot read Unity IOSurface info file: %@", filePath);
                return 0;
            }
            
            NSArray* parts = [content componentsSeparatedByString:@":"];
            if (parts.count < 1) {
                NSLog(@"Error: Invalid file format, expected 'SurfaceID:MachPort:ProcessID', got: %@", content);
                return 0;
            }
            
            // Extract SurfaceID and MachPort from file
            NSString* surfaceIDStr = parts[0];
            uint32_t surfaceID = [surfaceIDStr intValue];
            if (surfaceID == 0) {
                NSLog(@"Error: Invalid IOSurface ID: %@", surfaceIDStr);
                return 0;
            }
            
            // Try mach port if available (second part)
            mach_port_t unityMachPort = MACH_PORT_NULL;
            if (parts.count >= 2) {
                NSString* machPortStr = parts[1];
                unityMachPort = [machPortStr intValue];
            }
            
            NSLog(@"Reading Unity IOSurface ID: %u, Mach Port: %u", surfaceID, unityMachPort);
            
            // Extract ProcessID if available (for bootstrap lookup)
            pid_t unityPID = 0;
            if (parts.count >= 3) {
                NSString* pidStr = parts[2];
                unityPID = [pidStr intValue];
            }
            
            mach_port_t actualMachPort = MACH_PORT_NULL;
            
            // Try to get mach port via mach_msg from Unity's receive port
            if (unityPID > 0) {
                char serviceName[256];
                snprintf(serviceName, sizeof(serviceName), "com.genesis.unity.iosurface.%d", unityPID);
                
                mach_port_t bootstrapPort;
                kern_return_t kr = task_get_bootstrap_port(mach_task_self(), &bootstrapPort);
                if (kr == KERN_SUCCESS) {
                    mach_port_t unityReceivePort = MACH_PORT_NULL;
                    kr = bootstrap_look_up(bootstrapPort, serviceName, &unityReceivePort);
                    if (kr == KERN_SUCCESS && unityReceivePort != MACH_PORT_NULL) {
                        NSLog(@"Found Unity receive port via bootstrap: %u", unityReceivePort);
                        
                        // Send request message to Unity
                        MachPortMessage requestMsg = {0};
                        requestMsg.header.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, MACH_MSG_TYPE_MAKE_SEND_ONCE);
                        requestMsg.header.msgh_size = sizeof(mach_msg_header_t);
                        requestMsg.header.msgh_remote_port = unityReceivePort;
                        requestMsg.header.msgh_local_port = MACH_PORT_NULL;
                        requestMsg.header.msgh_id = 100; // Request ID
                        
                        // Create receive port for response BEFORE sending request
                        mach_port_t responsePort = MACH_PORT_NULL;
                        kr = mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &responsePort);
                        if (kr == KERN_SUCCESS) {
                            // Send request message to Unity with response port
                            requestMsg.header.msgh_local_port = responsePort;
                            kr = mach_msg(&requestMsg.header, MACH_SEND_MSG | MACH_SEND_TIMEOUT, 
                                         sizeof(mach_msg_header_t), 0, MACH_PORT_NULL, 1, MACH_PORT_NULL);
                            if (kr == KERN_SUCCESS) {
                                // Receive mach port from Unity
                                MachPortMessage responseMsg = {0};
                                kr = mach_msg(&responseMsg.header, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, 
                                             sizeof(MachPortMessage), responsePort, 1, MACH_PORT_NULL);
                                if (kr == KERN_SUCCESS && responseMsg.port_descriptor.name != MACH_PORT_NULL) {
                                    actualMachPort = responseMsg.port_descriptor.name;
                                    NSLog(@"Received mach port via mach_msg: %u", actualMachPort);
                                } else {
                                    NSLog(@"Failed to receive mach port via mach_msg: %d", kr);
                                }
                            } else {
                                NSLog(@"Failed to send request to Unity: %d", kr);
                            }
                            mach_port_deallocate(mach_task_self(), responsePort);
                        } else {
                            NSLog(@"Failed to allocate response port: %d", kr);
                        }
                    } else {
                        NSLog(@"Failed to lookup Unity receive port: %d", kr);
                    }
                }
            }
            
            // Try IOSurfaceLookup first (for global IOSurface, though deprecated)
            // Unity先启动时可能需要重试几次，因为IOSurface可能还没完全准备好
            gDisplaySurface = nil;
            for (int retry = 0; retry < 5 && gDisplaySurface == nil; retry++) {
                if (retry > 0) {
                    NSLog(@"Retrying IOSurfaceLookup (attempt %d/5) for ID: %u", retry + 1, surfaceID);
                    usleep(200000); // 等待200ms后重试
                }
                gDisplaySurface = IOSurfaceLookup(surfaceID);
                if (gDisplaySurface != nil) {
                    NSLog(@"Successfully got IOSurface via IOSurfaceLookup (ID: %u) on attempt %d", surfaceID, retry + 1);
                    break;
                }
            }
            
            if (gDisplaySurface == nil && actualMachPort != MACH_PORT_NULL) {
                // Use mach port received via mach_msg
                NSLog(@"IOSurfaceLookup failed, trying mach port received via mach_msg: %u", actualMachPort);
                gDisplaySurface = IOSurfaceLookupFromMachPort(actualMachPort);
                if (gDisplaySurface != nil) {
                    NSLog(@"Successfully got IOSurface via mach_msg mach port: %u", actualMachPort);
                }
            }
            
            if (gDisplaySurface == nil && unityMachPort != MACH_PORT_NULL && unityMachPort != 0) {
                // Fallback: try direct mach port (usually won't work)
                NSLog(@"Trying direct mach port from file: %u", unityMachPort);
                gDisplaySurface = IOSurfaceLookupFromMachPort(unityMachPort);
                if (gDisplaySurface != nil) {
                    NSLog(@"Successfully got IOSurface via direct mach port: %u", unityMachPort);
                }
            }
            
            if (gDisplaySurface == nil) {
                NSLog(@"Error: Failed to get IOSurface (ID: %u) after all attempts. Unity may not have created a global IOSurface.", surfaceID);
                NSLog(@"  - IOSurfaceLookup failed (surface may not be global)");
                NSLog(@"  - Mach port from bootstrap: %s", actualMachPort != MACH_PORT_NULL ? "available" : "unavailable");
                NSLog(@"  - Mach port from file: %s", (unityMachPort != MACH_PORT_NULL && unityMachPort != 0) ? "available" : "unavailable");
                return 0;
            }
            
            NSLog(@"Successfully got IOSurface (ID: %u)", surfaceID);
            
            // Create Metal device
            gMetalDevice = MTLCreateSystemDefaultDevice();
            if (gMetalDevice == nil) {
                NSLog(@"Error: Failed to create Metal device");
                CFRelease(gDisplaySurface);
                gDisplaySurface = nil;
                return 0;
            }
            
            // Create command queue
            gCommandQueue = [gMetalDevice newCommandQueue];
            if (gCommandQueue == nil) {
                NSLog(@"Error: Failed to create command queue");
                CFRelease(gDisplaySurface);
                gDisplaySurface = nil;
                return 0;
            }
            
            // Create Metal texture from IOSurface.
            // CRITICAL: Always use IOSurface's REAL size, not the display-view size passed from Electron.
            size_t surfaceWidth = IOSurfaceGetWidth(gDisplaySurface);
            size_t surfaceHeight = IOSurfaceGetHeight(gDisplaySurface);
            if (surfaceWidth == 0 || surfaceHeight == 0) {
                surfaceWidth = width;
                surfaceHeight = height;
            }
            MTLTextureDescriptor* textureDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                     width:(NSUInteger)surfaceWidth
                                                                                                    height:(NSUInteger)surfaceHeight
                                                                                                 mipmapped:NO];
            textureDesc.usage = MTLTextureUsageShaderRead;
            textureDesc.storageMode = MTLStorageModeShared;
            
            gDisplayTexture = [gMetalDevice newTextureWithDescriptor:textureDesc iosurface:gDisplaySurface plane:0];
            if (gDisplayTexture == nil) {
                NSLog(@"Error: Failed to create Metal texture from IOSurface");
                CFRelease(gDisplaySurface);
                gDisplaySurface = nil;
                return 0;
            }
            NSLog(@"IOSurface source size: %zux%zu (requested init size: %ux%u)", surfaceWidth, surfaceHeight, width, height);
            
            // Create compute shader pipeline for swapping R and B channels (if not already created)
            if (gSwapRBComputePipeline == nil) {
                NSError* shaderError = nil;
                id<MTLLibrary> shaderLibrary = [gMetalDevice newLibraryWithSource:[NSString stringWithUTF8String:gSwapRBShaderSource] options:nil error:&shaderError];
                if (shaderLibrary == nil) {
                    NSLog(@"Error: Failed to create shader library: %@", shaderError);
                } else {
                    id<MTLFunction> swapRBFunction = [shaderLibrary newFunctionWithName:@"swapRBChannels"];
                    if (swapRBFunction == nil) {
                        NSLog(@"Error: Failed to find swapRBChannels function");
                    } else {
                        gSwapRBComputePipeline = [gMetalDevice newComputePipelineStateWithFunction:swapRBFunction error:&shaderError];
                        if (gSwapRBComputePipeline == nil) {
                            NSLog(@"Error: Failed to create compute pipeline: %@", shaderError);
                        } else {
                            NSLog(@"Successfully created compute pipeline for R/B channel swap");
                        }
                    }
                }
            }
            
            // Set Unity render dimensions for proportional 3D layer scaling
            setUnityRenderDimensions(width, height);

            NSLog(@"IOSurface display initialized from global IOSurface ID: %u, %dx%d", surfaceID, width, height);
            return 1;
        }
    }
    
    // Get IOSurface pixel data as buffer (for Electron NativeImage)
    // Returns pointer to pixel data buffer
    void* getIOSurfacePixelData(uint32_t* outWidth, uint32_t* outHeight, uint32_t* outBytesPerRow) {
        @autoreleasepool {
            if (gDisplaySurface == nil) {
                NSLog(@"getIOSurfacePixelData: gDisplaySurface is nil");
                return nil;
            }
            
            // Lock IOSurface for reading
            kern_return_t lockResult = IOSurfaceLock(gDisplaySurface, kIOSurfaceLockReadOnly, nil);
            if (lockResult != KERN_SUCCESS) {
                NSLog(@"getIOSurfacePixelData: Failed to lock IOSurface: %d", lockResult);
                return nil;
            }
            
            size_t width_actual = IOSurfaceGetWidth(gDisplaySurface);
            size_t height_actual = IOSurfaceGetHeight(gDisplaySurface);
            size_t bytesPerRow = IOSurfaceGetBytesPerRow(gDisplaySurface);
            
            void* baseAddress = IOSurfaceGetBaseAddress(gDisplaySurface);
            
            if (outWidth) *outWidth = (uint32_t)width_actual;
            if (outHeight) *outHeight = (uint32_t)height_actual;
            if (outBytesPerRow) *outBytesPerRow = (uint32_t)bytesPerRow;
            
            // Check if base address is valid
            if (baseAddress == NULL) {
                NSLog(@"getIOSurfacePixelData: baseAddress is NULL!");
                IOSurfaceUnlock(gDisplaySurface, kIOSurfaceLockReadOnly, nil);
                return nil;
            }
            
            // Sample first few pixels to verify data (debug only)
            static int sampleCount = 0;
            if (sampleCount < 3) {
                uint8_t* pixels = (uint8_t*)baseAddress;
                NSLog(@"getIOSurfacePixelData: Sample pixel[0-3]: R=%u G=%u B=%u A=%u", 
                      pixels[2], pixels[1], pixels[0], pixels[3]);
                sampleCount++;
            }
            
            // Note: Caller must unlock after reading
            return baseAddress;
        }
    }
    
    // Unlock IOSurface after reading
    void unlockIOSurface() {
        if (gDisplaySurface != nil) {
            IOSurfaceUnlock(gDisplaySurface, kIOSurfaceLockReadOnly, nil);
        }
    }
    
    // Create native CAMetalLayer for direct IOSurface rendering (bypasses JS completely)
    void* createNativeIOSurfaceLayer(uint32_t windowId, float x, float y, float width, float height) {
        @autoreleasepool {
            if (gDisplaySurface == nil || gDisplayTexture == nil) {
                NSLog(@"createNativeIOSurfaceLayer: gDisplaySurface or gDisplayTexture is nil");
                return nil;
            }
            
            // Get Electron window's content view
            NSArray* windows = [NSApplication sharedApplication].windows;
            NSView* parentView = nil;
            NSWindow* targetWindow = nil;
            for (NSWindow* window in windows) {
                NSInteger winNum = [window windowNumber];
                if (winNum == windowId) {
                    targetWindow = window;
                    parentView = [window contentView];
                    break;
                }
            }
            
            if (parentView == nil) {
                // Fallback: get first Electron window
                for (NSWindow* window in windows) {
                    NSString* className = NSStringFromClass([window class]);
                    if ([className containsString:@"Electron"] || [className containsString:@"Browser"]) {
                        targetWindow = window;
                        parentView = [window contentView];
                        break;
                    }
                }
            }
            
            if (parentView == nil) {
                NSLog(@"createNativeIOSurfaceLayer: Cannot find parent view for window ID: %u", windowId);
                return nil;
            }
            
            // CRITICAL: Find WebView inside contentView to check for coordinate offset
            // Electron's contentView contains a WebView, and the WebView might have an offset
            NSView* webView = nil;
            for (NSView* subview in [parentView subviews]) {
                NSString* className = NSStringFromClass([subview class]);
                if ([className containsString:@"Web"] || [className containsString:@"WK"]) {
                    webView = subview;
                    NSLog(@"createNativeIOSurfaceLayer: Found WebView: %@, frame: (%.0f, %.0f) size %.0fx%.0f", 
                          className, subview.frame.origin.x, subview.frame.origin.y, 
                          subview.frame.size.width, subview.frame.size.height);
                    break;
                }
            }
            
            if (webView == nil) {
                NSLog(@"createNativeIOSurfaceLayer: WARNING - Could not find WebView in contentView subviews");
                // List all subviews for debugging
                NSLog(@"createNativeIOSurfaceLayer: ContentView has %lu subviews:", (unsigned long)[parentView.subviews count]);
                for (NSView* subview in [parentView subviews]) {
                    NSLog(@"  - %@: frame (%.0f, %.0f) size %.0fx%.0f", 
                          NSStringFromClass([subview class]), 
                          subview.frame.origin.x, subview.frame.origin.y,
                          subview.frame.size.width, subview.frame.size.height);
                }
            }
            
            // Enable layer-backed view (required for adding sublayers)
            if (!parentView.wantsLayer) {
                parentView.wantsLayer = YES;
                NSLog(@"createNativeIOSurfaceLayer: Enabled layer-backed view");
            }
            
            // Get window frame to check for title bar offset
            NSWindow* parentWindow = [parentView window];
            NSRect windowFrame = [parentWindow frame];
            NSRect contentRect = [parentWindow contentRectForFrameRect:windowFrame];
            CGFloat titleBarHeight = windowFrame.size.height - contentRect.size.height;
            
            // Get contentView frame in window coordinates
            NSRect contentViewFrame = [parentView frame];
            NSRect contentViewBounds = parentView.bounds;
            
            // Get window's content area frame
            NSRect contentAreaFrame = [parentWindow contentRectForFrameRect:windowFrame];
            
            NSLog(@"========== COORDINATE DEBUG INFO ==========");
            NSLog(@"Window frame: (%.0f, %.0f) size %.0fx%.0f", windowFrame.origin.x, windowFrame.origin.y, windowFrame.size.width, windowFrame.size.height);
            NSLog(@"Content rect: (%.0f, %.0f) size %.0fx%.0f", contentRect.origin.x, contentRect.origin.y, contentRect.size.width, contentRect.size.height);
            NSLog(@"Title bar height: %.0f", titleBarHeight);
            NSLog(@"ContentView frame: (%.0f, %.0f) size %.0fx%.0f", contentViewFrame.origin.x, contentViewFrame.origin.y, contentViewFrame.size.width, contentViewFrame.size.height);
            NSLog(@"ContentView bounds: (%.0f, %.0f) size %.0fx%.0f", contentViewBounds.origin.x, contentViewBounds.origin.y, contentViewBounds.size.width, contentViewBounds.size.height);
            NSLog(@"Content area frame: (%.0f, %.0f) size %.0fx%.0f", contentAreaFrame.origin.x, contentAreaFrame.origin.y, contentAreaFrame.size.width, contentAreaFrame.size.height);
            NSLog(@"Requested layer position (from JS viewport): (%.0f, %.0f) size %.0fx%.0f", x, y, width, height);
            NSLog(@"===========================================");
            
            // Create CAMetalLayer for direct Metal rendering
            CAMetalLayer* metalLayer = [CAMetalLayer layer];
            metalLayer.device = gMetalDevice;
            metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            metalLayer.framebufferOnly = NO;
            
            // 传入的 (x,y) 与 getCenterViewBounds() 一致：contentView 左下角原点，y=底边（= 底部 Tab 栏高度 200）。
            // contentView.layer 也是左下原点，直接设 frame，不换算。
            NSLog(@"createNativeIOSurfaceLayer: frame (x=%.0f, y=%.0f) size %.0fx%.0f (y=距底 200 即 Tab 栏高)", x, y, width, height);
            metalLayer.frame = CGRectMake(0, 0, width, height);
            
            NSLog(@"createNativeIOSurfaceLayer: Metal layer frame (using coordinates directly): (%.0f, %.0f) size %.0fx%.0f", 
                  metalLayer.frame.origin.x, metalLayer.frame.origin.y, metalLayer.frame.size.width, metalLayer.frame.size.height);
            metalLayer.opaque = YES;
            metalLayer.zPosition = 10000.0; // CRITICAL: Very high zPosition to ensure layer is ABOVE all HTML content
            metalLayer.masksToBounds = NO; // Don't clip content
            metalLayer.hidden = NO; // Ensure layer is visible
            metalLayer.allowsEdgeAntialiasing = YES; // Better rendering quality
            
            // Use source texture resolution for drawable (1:1 render),
            // let CoreAnimation scale to view frame for display.
            CGFloat sourceWidth = (CGFloat)[gDisplayTexture width];
            CGFloat sourceHeight = (CGFloat)[gDisplayTexture height];
            if (sourceWidth <= 0 || sourceHeight <= 0) {
                sourceWidth = width;
                sourceHeight = height;
            }
            metalLayer.drawableSize = CGSizeMake(sourceWidth, sourceHeight);
            metalLayer.contentsGravity = kCAGravityResizeAspect;
            
            // No transform - Y flip will be handled in blit operation
            metalLayer.transform = CATransform3DIdentity;
            
            NSLog(@"createNativeIOSurfaceLayer: Metal layer configured - drawableSize(source): %.0fx%.0f, frame(display): %.0fx%.0f",
                  metalLayer.drawableSize.width, metalLayer.drawableSize.height, width, height);
            
            NSLog(@"createNativeIOSurfaceLayer: Metal layer frame: (%.0f, %.0f) size %.0fx%.0f", 
                  metalLayer.frame.origin.x, metalLayer.frame.origin.y, metalLayer.frame.size.width, metalLayer.frame.size.height);
            
            // Create a display link to update the layer from IOSurface (60fps)
            if (gDisplayTimer != nil) {
                dispatch_source_cancel(gDisplayTimer);
            }
            gDisplayTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
            dispatch_source_set_timer(gDisplayTimer, DISPATCH_TIME_NOW, 1.0/60.0 * NSEC_PER_SEC, 0);
            
            static int frameCount = 0;
            dispatch_source_set_event_handler(gDisplayTimer, ^{
                @autoreleasepool {
                    frameCount++;
                    id<CAMetalDrawable> drawable = [metalLayer nextDrawable];
                    if (drawable == nil) {
                        if (frameCount % 60 == 0) {
                            NSLog(@"createNativeIOSurfaceLayer: WARNING - nextDrawable returned nil (frame %d)", frameCount);
                        }
                        return;
                    }
                    
                    if (gDisplayTexture == nil) {
                        if (frameCount % 60 == 0) {
                            NSLog(@"createNativeIOSurfaceLayer: WARNING - gDisplayTexture is nil (frame %d)", frameCount);
                        }
                        return;
                    }
                    
                    // Copy IOSurface texture to layer's drawable (zero-copy GPU operation)
                    id<MTLCommandBuffer> cmdBuffer = [gCommandQueue commandBuffer];
                    if (cmdBuffer == nil) {
                        if (frameCount % 60 == 0) {
                            NSLog(@"createNativeIOSurfaceLayer: ERROR - Failed to create command buffer (frame %d)", frameCount);
                        }
                        return;
                    }
                    
                    NSUInteger sourceWidth = [gDisplayTexture width];
                    NSUInteger sourceHeight = [gDisplayTexture height];
                    NSUInteger destWidth = [drawable.texture width];
                    NSUInteger destHeight = [drawable.texture height];

                    if (gSwapRBComputePipeline != nil) {
                        // Single-pass: scale + Y-flip + channel swap into drawable.
                        id<MTLComputeCommandEncoder> computeEncoder = [cmdBuffer computeCommandEncoder];
                        if (computeEncoder != nil) {
                            [computeEncoder setComputePipelineState:gSwapRBComputePipeline];
                            [computeEncoder setTexture:gDisplayTexture atIndex:0];   // Source
                            [computeEncoder setTexture:drawable.texture atIndex:1];  // Destination

                            MTLSize threadGroupSize = MTLSizeMake(16, 16, 1);
                            MTLSize threadGroups = MTLSizeMake(
                                (destWidth + threadGroupSize.width - 1) / threadGroupSize.width,
                                (destHeight + threadGroupSize.height - 1) / threadGroupSize.height,
                                1
                            );

                            [computeEncoder dispatchThreadgroups:threadGroups threadsPerThreadgroup:threadGroupSize];
                            [computeEncoder endEncoding];
                        }
                    } else {
                        // Fallback: keep old behavior (may crop when sizes mismatch).
                        id<MTLBlitCommandEncoder> blitEncoder = [cmdBuffer blitCommandEncoder];
                        if (blitEncoder == nil) {
                            if (frameCount % 60 == 0) {
                                NSLog(@"createNativeIOSurfaceLayer: ERROR - Failed to create blit encoder (frame %d)", frameCount);
                            }
                            return;
                        }
                        for (NSUInteger row = 0; row < sourceHeight && row < destHeight; row++) {
                            NSUInteger sourceY = sourceHeight - row - 1;
                            NSUInteger destY = row;
                            [blitEncoder copyFromTexture:gDisplayTexture
                                             sourceSlice:0
                                             sourceLevel:0
                                            sourceOrigin:MTLOriginMake(0, sourceY, 0)
                                              sourceSize:MTLSizeMake(MIN(sourceWidth, destWidth), 1, 1)
                                               toTexture:drawable.texture
                                        destinationSlice:0
                                        destinationLevel:0
                                       destinationOrigin:MTLOriginMake(0, destY, 0)];
                        }
                        [blitEncoder endEncoding];
                    }
                    
                    // CRITICAL: Present drawable to screen (must be called before commit)
                    [cmdBuffer presentDrawable:drawable];
                    
                    // Check for errors (must be added BEFORE commit)
                    // Temporarily disabled verbose logging to reduce console spam
                    // if (frameCount == 1 || frameCount % 60 == 0) {
                    //     [cmdBuffer addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
                    //         if (buffer.error != nil) {
                    //             NSLog(@"createNativeIOSurfaceLayer: ERROR - Command buffer failed: %@ (frame %d)", buffer.error, frameCount);
                    //         } else {
                    //             NSLog(@"createNativeIOSurfaceLayer: Successfully copied and presented texture (frame %d)", frameCount);
                    //         }
                    //     }];
                    // }
                    
                    [cmdBuffer commit];
                }
            });
            dispatch_resume(gDisplayTimer);
            NSLog(@"createNativeIOSurfaceLayer: Display timer started (60fps)");
            
            // Create a strict clipping container inside parent view.
            // This guarantees the IOSurface content can NEVER overflow outside the 3D display rect.
            if (gDisplayContainerView != nil) {
                [gDisplayContainerView removeFromSuperview];
                gDisplayContainerView = nil;
            }
            gDisplayContainerView = [[NSView alloc] initWithFrame:NSMakeRect(x, y, width, height)];
            gDisplayContainerView.wantsLayer = YES;
            if (gDisplayContainerView.layer != nil) {
                gDisplayContainerView.layer.masksToBounds = YES;
                gDisplayContainerView.layer.zPosition = metalLayer.zPosition;
                gDisplayContainerView.layer.backgroundColor = [[NSColor clearColor] CGColor];
            }
            [parentView addSubview:gDisplayContainerView positioned:NSWindowAbove relativeTo:nil];

            if (gDisplayContainerView.layer != nil) {
                [gDisplayContainerView.layer addSublayer:metalLayer];
                NSLog(@"createNativeIOSurfaceLayer: Added layer to CLIPPED container view, container frame: (%.0f, %.0f) %.0fx%.0f",
                      gDisplayContainerView.frame.origin.x, gDisplayContainerView.frame.origin.y,
                      gDisplayContainerView.frame.size.width, gDisplayContainerView.frame.size.height);
            } else {
                NSLog(@"createNativeIOSurfaceLayer: ERROR - container layer is nil");
                return nil;
            }
            
            // Store reference
            gDisplayLayer = metalLayer;
            
            NSLog(@"createNativeIOSurfaceLayer: Created native Metal layer successfully");
            
            return (__bridge_retained void*)metalLayer;
        }
    }
    
    // 传入的 (x,y) 为左下原点，y=底边（底部 Tab 栏高度），直接设 frame。
    void updateNativeIOSurfaceLayerFrame(void* layerPtr, float x, float y, float width, float height) {
        if (layerPtr == nil) return;
        @autoreleasepool {
            CALayer* layer = (__bridge CALayer*)layerPtr;
            if (gDisplayContainerView != nil) {
                gDisplayContainerView.frame = NSMakeRect(x, y, width, height);
                layer.frame = gDisplayContainerView.bounds;
            } else {
                layer.frame = CGRectMake(x, y, width, height);
            }
        }
    }
    
    // Update native layer zPosition (for menu overlay handling)
    void updateNativeIOSurfaceLayerZPosition(float zPosition) {
        @autoreleasepool {
            if (gDisplayLayer != nil) {
                gDisplayLayer.zPosition = zPosition;
                NSLog(@"updateNativeIOSurfaceLayerZPosition: Updated zPosition to %.0f", zPosition);
            } else {
                NSLog(@"updateNativeIOSurfaceLayerZPosition: WARNING - gDisplayLayer is nil");
            }
        }
    }
    
    // Cleanup
    void cleanupIOSurfaceDisplay() {
        @autoreleasepool {
            if (gDisplaySurface != nil) {
                CFRelease(gDisplaySurface);
                gDisplaySurface = nil;
            }
            
            gDisplayTexture = nil;
            gCommandQueue = nil;
            gMetalDevice = nil;
            
            // Cancel and release display timer
            if (gDisplayTimer != nil) {
                dispatch_source_cancel(gDisplayTimer);
                gDisplayTimer = nil;
            }

            if (gDisplayContainerView != nil) {
                [gDisplayContainerView removeFromSuperview];
                gDisplayContainerView = nil;
            }
            
            gDisplayLayer = nil;
            
            NSLog(@"IOSurface display cleaned up");
        }
    }
}
