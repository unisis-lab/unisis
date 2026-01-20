#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <CoreVideo/CoreVideo.h>

// Test texture renderer - generates animated content
static IOSurfaceRef gIOSurface = nil;
static id<MTLDevice> gMetalDevice = nil;
static id<MTLCommandQueue> gCommandQueue = nil;
static id<MTLTexture> gRenderTexture = nil;
static NSTimer* gRenderTimer = nil;
static uint32_t gFrameCount = 0;

// Forward declarations
void updateRenderTexture();

extern "C" {
    // Initialize texture renderer
    int initTextureRenderer(uint32_t width, uint32_t height) {
        @autoreleasepool {
            if (gIOSurface != nil) {
                NSLog(@"Texture renderer already initialized");
                return 1;
            }
            
            // Create Metal device
            gMetalDevice = MTLCreateSystemDefaultDevice();
            if (gMetalDevice == nil) {
                NSLog(@"Error: Failed to create Metal device");
                return 0;
            }
            
            // Create command queue
            gCommandQueue = [gMetalDevice newCommandQueue];
            if (gCommandQueue == nil) {
                NSLog(@"Error: Failed to create command queue");
                return 0;
            }
            
            // Calculate bytes per row (must be 16-byte aligned for Metal)
            size_t bytesPerPixel = 4; // BGRA = 4 bytes
            size_t bytesPerRow = width * bytesPerPixel;
            // Align to 16 bytes
            bytesPerRow = (bytesPerRow + 15) & ~15;
            
            // Create IOSurface
            NSDictionary* surfaceProperties = @{
                (id)kIOSurfaceWidth: @(width),
                (id)kIOSurfaceHeight: @(height),
                (id)kIOSurfacePixelFormat: @(kCVPixelFormatType_32BGRA),
                (id)kIOSurfaceBytesPerRow: @(bytesPerRow),
                (id)kIOSurfaceAllocSize: @(bytesPerRow * height)
            };
            
            gIOSurface = IOSurfaceCreate((__bridge CFDictionaryRef)surfaceProperties);
            if (gIOSurface == nil) {
                NSLog(@"Error: Failed to create IOSurface");
                return 0;
            }
            
            // Create Metal texture from IOSurface
            // Use newTextureWithDescriptor:iosurface:plane: method
            MTLTextureDescriptor* textureDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                     width:width
                                                                                                    height:height
                                                                                                 mipmapped:NO];
            textureDesc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            textureDesc.storageMode = MTLStorageModeShared;
            
            // Create texture from IOSurface
            gRenderTexture = [gMetalDevice newTextureWithDescriptor:textureDesc iosurface:gIOSurface plane:0];
            if (gRenderTexture == nil) {
                NSLog(@"Error: Failed to create Metal texture from IOSurface");
                CFRelease(gIOSurface);
                gIOSurface = nil;
                return 0;
            }
            
            // Start render timer (60fps)
            gRenderTimer = [NSTimer scheduledTimerWithTimeInterval:1.0/60.0
                                                             repeats:YES
                                                               block:^(NSTimer *timer) {
                updateRenderTexture();
            }];
            
            NSLog(@"Texture renderer initialized: %dx%d", width, height);
            return 1;
        }
    }
    
    // Get IOSurface ID for Electron
    uint32_t getIOSurfaceID() {
        if (gIOSurface == nil) {
            return 0;
        }
        return IOSurfaceGetID(gIOSurface);
    }
    
    // Cleanup
    void cleanupTextureRenderer() {
        @autoreleasepool {
            if (gRenderTimer != nil) {
                [gRenderTimer invalidate];
                gRenderTimer = nil;
            }
            
            if (gIOSurface != nil) {
                CFRelease(gIOSurface);
                gIOSurface = nil;
            }
            
            gRenderTexture = nil;
            gCommandQueue = nil;
            gMetalDevice = nil;
            gFrameCount = 0;
            
            NSLog(@"Texture renderer cleaned up");
        }
    }
}

// Update render texture with animated content
void updateRenderTexture() {
    @autoreleasepool {
        if (gRenderTexture == nil || gCommandQueue == nil) {
            return;
        }
        
        gFrameCount++;
        
        // Create render pass
        MTLRenderPassDescriptor* renderPass = [MTLRenderPassDescriptor renderPassDescriptor];
        renderPass.colorAttachments[0].texture = gRenderTexture;
        renderPass.colorAttachments[0].loadAction = MTLLoadActionClear;
        
        // Animated color (cycling through colors)
        float hue = (gFrameCount % 360) / 360.0f;
        float r = sinf(hue * M_PI * 2.0f) * 0.5f + 0.5f;
        float g = sinf((hue + 0.33f) * M_PI * 2.0f) * 0.5f + 0.5f;
        float b = sinf((hue + 0.66f) * M_PI * 2.0f) * 0.5f + 0.5f;
        
        renderPass.colorAttachments[0].clearColor = MTLClearColorMake(r, g, b, 1.0);
        
        // Create command buffer
        id<MTLCommandBuffer> commandBuffer = [gCommandQueue commandBuffer];
        id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:renderPass];
        
                        // Draw animated pattern
                        // For now, just clear with animated color
                        // In real implementation, this would render Unity content
                        
                        [encoder endEncoding];
                        [commandBuffer commit];
                        [commandBuffer waitUntilCompleted];
                        
                        // Signal IOSurface update
                        IOSurfaceIncrementUseCount(gIOSurface);
                        IOSurfaceDecrementUseCount(gIOSurface);
    }
}
