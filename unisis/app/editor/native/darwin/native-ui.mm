#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <QuartzCore/QuartzCore.h>
#include <mutex>

// Forward declaration for Unity message sending
extern "C" void sendMessageToUnity(const char* gameObject, const char* method, const char* message);
// Forward declaration for input event callback to Electron main process
extern "C" void NativeUINotifyInputEvent(const char* jsonMessage);

// Forward declaration for WebView IPC message callback to Electron main process
extern "C" void NativeUINotifyWebViewMessage(const char* jsonMessage);

// Forward declaration for ESC key handling
extern "C" BOOL IsIn3DFullscreenMode(void);
extern "C" void Exit3DFullscreenMode(void);

// Draggable title bar view for window movement
@interface DraggableTitleBarView : NSView
@end

@implementation DraggableTitleBarView
- (BOOL)mouseDownCanMoveWindow {
    return YES;
}
- (void)mouseDragged:(NSEvent *)event {
    [[self window] performWindowDragWithEvent:event];
}
@end

// Simple data source for hierarchy outline view
@interface SimpleHierarchyDataSource : NSObject <NSOutlineViewDataSource>
@end

// Unity input handler - captures keyboard/mouse events for Unity view
@interface UnityInputHandler : NSResponder {
    NSPoint _lastUnityPoint;
    BOOL _hasLastPoint;
    NSPoint _lastWindowPoint;
    BOOL _hasLastWindowPoint;
}
- (void)sendToUnity:(NSString*)message;
- (NSPoint)convertWindowPointToUnityCoordinates:(NSPoint)windowPoint;
- (void)mouseMoved:(NSEvent *)event;
@end

// Custom NSView subclass that forwards all input events to UnityInputHandler
@interface UnityRenderingView : NSView
@property (nonatomic, strong) UnityInputHandler* inputHandler;
@end

@implementation UnityRenderingView

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (BOOL)canBecomeKeyView {
    return YES;
}

- (void)keyDown:(NSEvent *)event {
    // CRITICAL: Check if event is valid and is actually a keyDown event
    if (event == nil) {
        NSLog(@"UnityRenderingView: WARNING - keyDown received nil event");
        return;
    }

    // CRITICAL: Verify event type
    if ([event type] != NSEventTypeKeyDown) {
        NSLog(@"UnityRenderingView: WARNING - keyDown received non-keyDown event type: %lu", (unsigned long)[event type]);
        return;
    }

    // CRITICAL: Handle ESC key for fullscreen exit directly here
    @try {
        unsigned short keyCode = [event keyCode];
        if (keyCode == 53 && IsIn3DFullscreenMode()) { // ESC key in fullscreen mode
            NSLog(@"UnityRenderingView: ESC key detected in fullscreen mode, exiting");
            dispatch_async(dispatch_get_main_queue(), ^{
                Exit3DFullscreenMode();
            });
            return; // Don't process further
        }
    } @catch (NSException* exception) {
        NSLog(@"UnityRenderingView: Exception accessing keyCode: %@", exception);
    }

    if (self.inputHandler) {
        [self.inputHandler keyDown:event];
    } else {
        [super keyDown:event];
    }
}

- (void)keyUp:(NSEvent *)event {
    // CRITICAL: Check if event is valid and is actually a keyUp event
    if (event == nil) {
        NSLog(@"UnityRenderingView: WARNING - keyUp received nil event");
        return;
    }
    
    // CRITICAL: Verify event type
    if ([event type] != NSEventTypeKeyUp) {
        NSLog(@"UnityRenderingView: WARNING - keyUp received non-keyUp event type: %lu", (unsigned long)[event type]);
        return;
    }
    
    if (self.inputHandler) {
        [self.inputHandler keyUp:event];
    } else {
        [super keyUp:event];
    }
}

- (void)mouseDown:(NSEvent *)event {
    NSInteger button = [event buttonNumber];
    NSLog(@"UnityRenderingView: mouseDown received - button:%ld, inputHandler:%@", (long)button, self.inputHandler ? @"exists" : @"NULL");
    
    // Make this view first responder to receive keyboard events
    [[self window] makeFirstResponder:self];
    
    if (self.inputHandler) {
        NSLog(@"UnityRenderingView: Forwarding mouseDown to inputHandler");
        [self.inputHandler mouseDown:event];
    } else {
        NSLog(@"UnityRenderingView: WARNING - inputHandler is NULL, calling super");
        [super mouseDown:event];
    }
}

- (void)mouseUp:(NSEvent *)event {
    NSInteger button = [event buttonNumber];
    NSLog(@"UnityRenderingView: mouseUp received - button:%ld, inputHandler:%@", (long)button, self.inputHandler ? @"exists" : @"NULL");
    
    if (self.inputHandler) {
        NSLog(@"UnityRenderingView: Forwarding mouseUp to inputHandler");
        [self.inputHandler mouseUp:event];
    } else {
        NSLog(@"UnityRenderingView: WARNING - inputHandler is NULL, calling super");
        [super mouseUp:event];
    }
}

- (void)mouseDragged:(NSEvent *)event {
    NSLog(@"UnityRenderingView: mouseDragged received");
    if (self.inputHandler) {
        [self.inputHandler mouseDragged:event];
    } else {
        [super mouseDragged:event];
    }
}

- (void)rightMouseDragged:(NSEvent *)event {
    NSLog(@"UnityRenderingView: rightMouseDragged received");
    if (self.inputHandler) {
        [self.inputHandler mouseDragged:event];
    } else {
        [super rightMouseDragged:event];
    }
}

- (void)otherMouseDragged:(NSEvent *)event {
    NSLog(@"UnityRenderingView: otherMouseDragged received");
    if (self.inputHandler) {
        [self.inputHandler mouseDragged:event];
    } else {
        [super otherMouseDragged:event];
    }
}

- (void)rightMouseDown:(NSEvent *)event {
    if (self.inputHandler) {
        [self.inputHandler rightMouseDown:event];
    } else {
        [super rightMouseDown:event];
    }
}

- (void)rightMouseUp:(NSEvent *)event {
    if (self.inputHandler) {
        [self.inputHandler rightMouseUp:event];
    } else {
        [super rightMouseUp:event];
    }
}

- (void)otherMouseDown:(NSEvent *)event {
    if (self.inputHandler) {
        [self.inputHandler otherMouseDown:event];
    } else {
        [super otherMouseDown:event];
    }
}

- (void)otherMouseUp:(NSEvent *)event {
    if (self.inputHandler) {
        [self.inputHandler otherMouseUp:event];
    } else {
        [super otherMouseUp:event];
    }
}

- (void)mouseMoved:(NSEvent *)event {
    // Also handle mouse moved events (when no button is pressed)
    if (self.inputHandler) {
        [self.inputHandler mouseMoved:event];
    } else {
        [super mouseMoved:event];
    }
}

- (void)updateTrackingAreas {
    [super updateTrackingAreas];
    
    // Remove old tracking areas
    for (NSTrackingArea* area in self.trackingAreas) {
        [self removeTrackingArea:area];
    }
    
    // Add new tracking area
    NSTrackingArea* trackingArea = [[NSTrackingArea alloc] initWithRect:self.bounds
                                                                 options:(NSTrackingMouseMoved | NSTrackingActiveInKeyWindow | NSTrackingInVisibleRect)
                                                                   owner:self
                                                                userInfo:nil];
    [self addTrackingArea:trackingArea];
}

@end

@implementation SimpleHierarchyDataSource
- (NSInteger)outlineView:(NSOutlineView*)outlineView numberOfChildrenOfItem:(id)item {
    if (item == nil) {
        return 5; // Root items
    }
    return 0; // No children for now
}
- (id)outlineView:(NSOutlineView*)outlineView child:(NSInteger)index ofItem:(id)item {
    if (item == nil) {
        NSArray* items = @[@"Scene Root", @"Camera", @"Light", @"GameObject 1", @"GameObject 2"];
        return items[index];
    }
    return nil;
}
- (BOOL)outlineView:(NSOutlineView*)outlineView isItemExpandable:(id)item {
    return NO; // No expandable items for now
}
- (id)outlineView:(NSOutlineView*)outlineView objectValueForTableColumn:(NSTableColumn*)tableColumn byItem:(id)item {
    return item;
}
@end

// Native UI components
static NSWindow* gNativeWindow = nil;
static NSView* gLeftPanel = nil;

// TCP connection removed - using callback to Electron main process instead
static NSView* gRightPanel = nil;
static NSView* gCenterView = nil;
static NSView* gTitleBar = nil;
static NSView* gBottomPanel = nil; // Bottom panel for custom content
static CALayer* gUnityLayer = nil;

// Left panel - Scene Hierarchy
static NSOutlineView* gSceneHierarchyView = nil;
static NSScrollView* gLeftScrollView = nil;

// Right panel - Inspector (WKWebView 作为子视图，随 panel 布局)
static WKWebView* gRightWebView = nil;
// Left panel - 可选 WKWebView 替换原生 outline（先保留 outline，仅右/底用 WKWebView）
static WKWebView* gLeftWebView = nil;
// Bottom panel - Resources / Console 两个 WKWebView，按 tab 显隐
static WKWebView* gBottomResourcesWebView = nil;
static WKWebView* gBottomConsoleWebView = nil;
static NSScrollView* gBottomConsoleScrollView = nil; // ScrollView wrapper for console WebView

// Unity rendering area (for easy identification)
static NSView* gUnityRenderingArea = nil;
static NSView* gCenterHeader = nil;  // "Unity View" 顶栏，Y 固定为 center 顶部
// 拖拽时用截图 overlay 盖住 3D，overlay 随父 view 自动 resize，丝滑无延迟
static NSImageView* gDragOverlayView = nil;
static BOOL gDragInProgress = NO;
static uint32_t gCapturedImageWidth = 0;
static uint32_t gCapturedImageHeight = 0;

// Unity 渲染分辨率，用于保持3D layer比例
static uint32_t gUnityRenderWidth = 0;
static uint32_t gUnityRenderHeight = 0;
static BOOL gUnityDimensionsKnown = NO;

// Bottom panel tab control
static NSSegmentedControl* gBottomTabControl = nil;
static int gBottomTabSelectedIndex = 0; // 0 = Resources, 1 = Console

// Tab control handler
@interface BottomTabHandler : NSObject
@end

@implementation BottomTabHandler
- (void)tabControlChanged:(NSSegmentedControl*)sender {
    NSInteger selectedSegment = [sender selectedSegment];
    gBottomTabSelectedIndex = (int)selectedSegment;
    if (gBottomResourcesWebView != nil) gBottomResourcesWebView.hidden = (selectedSegment != 0);
    if (gBottomConsoleWebView != nil) gBottomConsoleWebView.hidden = (selectedSegment != 1);
    NSLog(@"Bottom tab changed to: %ld", (long)selectedSegment);
    [[NSNotificationCenter defaultCenter] postNotificationName:@"BottomTabChanged" object:nil userInfo:@{@"index": @(selectedSegment)}];
}
@end

static BottomTabHandler* gBottomTabHandler = nil;

// WebView message handler for IPC communication
@interface WebViewMessageHandler : NSObject <WKScriptMessageHandler>
@end
@implementation WebViewMessageHandler
- (void)userContentController:(WKUserContentController *)userContentController didReceiveScriptMessage:(WKScriptMessage *)message {
    if ([message.name isEqualToString:@"electronIPC"]) {
        NSDictionary* body = message.body;
        if (body && [body isKindOfClass:[NSDictionary class]]) {
            NSError* error = nil;
            NSData* jsonData = [NSJSONSerialization dataWithJSONObject:body options:0 error:&error];
            if (jsonData && !error) {
                NSString* jsonString = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
                if (jsonString) {
                    NativeUINotifyWebViewMessage([jsonString UTF8String]);
                }
            }
        }
    }
}
@end
static WebViewMessageHandler* gWebViewMessageHandler = nil;

// Splitters: 可拖拽调整左右/上下占比
const float kSplitterWidth = 5.0f;
const float kMinLeftPanelWidth = 100.0f;
const float kMinRightPanelWidth = 100.0f;
const float kMinBottomPanelHeight = 80.0f;
const float kMinCenterWidth = 150.0f;
const float kMinCenterHeight = 80.0f;

static float gLeftPanelWidth = 250.0f;
static float gRightPanelWidth = 300.0f;
static float gBottomPanelHeight = 200.0f;
static std::mutex gLayoutMutex;  // 跨线程读/写布局时加锁（Cocoa 主线程写，Node 轮询读）
static NSView* gLeftSplitter = nil;   // 左|中 竖直
static NSView* gRightSplitter = nil; // 中|右 竖直
static NSView* gBottomSplitter = nil;// 中|底 水平

extern void NativeUINotifyLayoutChanged(void);
extern void NativeUIDragStarted(void);
extern void NativeUIDragEnded(void);
extern "C" void updateNativeUILayout(float width, float height);
extern "C" void getCenterViewBounds(float* x, float* y, float* width, float* height);
extern "C" void setPanelContentURLs(const char* leftPath, const char* rightPath, const char* resourcesPath, const char* consolePath);
extern "C" void setUnityRenderDimensions(uint32_t width, uint32_t height);
extern "C" void* getIOSurfacePixelData(uint32_t* outWidth, uint32_t* outHeight, uint32_t* outBytesPerRow);
extern "C" void unlockIOSurface(void);


static BOOL g3DFullscreen = NO;
static id gEscMonitor = nil;  // Global monitor
static id gEscLocalMonitor = nil;  // Local monitor

static void exit3DFullscreen(void) {
    NSLog(@"exit3DFullscreen: Called, g3DFullscreen=%d", g3DFullscreen);
    if (gNativeWindow == nil) {
        NSLog(@"exit3DFullscreen: ERROR - gNativeWindow is nil");
        return;
    }
    g3DFullscreen = NO;
    NSLog(@"exit3DFullscreen: Set g3DFullscreen to NO");
    
    if (gEscMonitor != nil) {
        NSLog(@"exit3DFullscreen: Removing ESC global monitor");
        [NSEvent removeMonitor:gEscMonitor];
        gEscMonitor = nil;
    }
    
    if (gEscLocalMonitor != nil) {
        NSLog(@"exit3DFullscreen: Removing ESC local monitor");
        [NSEvent removeMonitor:gEscLocalMonitor];
        gEscLocalMonitor = nil;
    }
    
    if (gTitleBar != nil) gTitleBar.hidden = NO;
    if (gLeftPanel != nil) gLeftPanel.hidden = NO;
    if (gRightPanel != nil) gRightPanel.hidden = NO;
    if (gBottomPanel != nil) gBottomPanel.hidden = NO;
    if (gLeftSplitter != nil) gLeftSplitter.hidden = NO;
    if (gRightSplitter != nil) gRightSplitter.hidden = NO;
    if (gBottomSplitter != nil) gBottomSplitter.hidden = NO;
    if (gCenterHeader != nil) gCenterHeader.hidden = NO;
    
    NSView* contentView = gNativeWindow.contentView;
    NSRect bounds = contentView.bounds;
    NSLog(@"exit3DFullscreen: Updating layout to %.0fx%.0f", bounds.size.width, bounds.size.height);
    updateNativeUILayout((float)bounds.size.width, (float)bounds.size.height);
    NativeUINotifyLayoutChanged();
    NSLog(@"3D fullscreen OFF (ESC or button)");
}

@interface PlayButtonHandler : NSObject
@end
@implementation PlayButtonHandler
- (void)playButtonClicked:(id)sender {
    if (gNativeWindow == nil || gCenterView == nil || gUnityRenderingArea == nil) return;
    g3DFullscreen = !g3DFullscreen;
    if (g3DFullscreen) {
        NSView* contentView = gNativeWindow.contentView;
        NSRect bounds = contentView.bounds;
        CGFloat w = bounds.size.width;
        CGFloat h = bounds.size.height;
        if (gTitleBar != nil) gTitleBar.hidden = YES;
        if (gLeftPanel != nil) gLeftPanel.hidden = YES;
        if (gRightPanel != nil) gRightPanel.hidden = YES;
        if (gBottomPanel != nil) gBottomPanel.hidden = YES;
        if (gLeftSplitter != nil) gLeftSplitter.hidden = YES;
        if (gRightSplitter != nil) gRightSplitter.hidden = YES;
        if (gBottomSplitter != nil) gBottomSplitter.hidden = YES;
        if (gCenterHeader != nil) gCenterHeader.hidden = YES;
        gCenterView.frame = NSMakeRect(0, 0, w, h);
        gUnityRenderingArea.frame = NSMakeRect(0, 0, w, h);
        NSLog(@"3D fullscreen ON: %.0fx%.0f (press ESC to exit)", w, h);
        NativeUINotifyLayoutChanged();

        // ESC key handling is now done directly in UnityRenderingView.keyDown
        // This ensures it works reliably even in fullscreen mode
        // The UnityRenderingView will intercept ESC key and exit fullscreen if g3DFullscreen is YES

        // Ensure window can receive keyboard events
        [gNativeWindow makeKeyWindow];
        [gNativeWindow makeFirstResponder:gUnityRenderingArea];

        NSLog(@"ESC Monitor: ESC key handling delegated to UnityRenderingView.keyDown");
    } else {
        exit3DFullscreen();
    }
}
@end
static PlayButtonHandler* gPlayButtonHandler = nil;

typedef NS_ENUM(NSInteger, SplitterType) {
    SplitterTypeLeftRight,   // 左|中，拖拽改 gLeftPanelWidth
    SplitterTypeRightLeft,   // 中|右，拖拽改 gRightPanelWidth
    SplitterTypeVertical     // 中|底，拖拽改 gBottomPanelHeight
};

@interface SplitterView : NSView
@property (assign) SplitterType splitterType;
@property (assign) CGFloat dragStartValue;  // 拖拽开始时的宽度或高度
@property (assign) NSPoint dragStartPoint;
@end

@implementation SplitterView
- (NSView*)hitTest:(NSPoint)point {
    // CRITICAL: If click is over Unity rendering area, return nil so event passes through to Unity view
    if (gUnityRenderingArea != nil && gCenterView != nil) {
        NSView* contentView = self.window.contentView;
        NSPoint pointInContentView = [self convertPoint:point toView:contentView];
        NSRect unityFrame = [contentView convertRect:gUnityRenderingArea.bounds fromView:gUnityRenderingArea];
        NSRect centerViewFrame = [contentView convertRect:gCenterView.bounds fromView:gCenterView];
        unityFrame.origin.x += centerViewFrame.origin.x;
        unityFrame.origin.y += centerViewFrame.origin.y;
        
        if (NSPointInRect(pointInContentView, unityFrame)) {
            // Click is over Unity area - return nil to let event pass through
            return nil;
        }
    }
    // Otherwise, handle normally (for splitter drag)
    return [super hitTest:point];
}

- (void)updateTrackingArea {
    [self removeTrackingArea:self.trackingAreas.firstObject];
    NSTrackingArea* ta = [[NSTrackingArea alloc] initWithRect:self.bounds
        options:NSTrackingMouseEnteredAndExited | NSTrackingActiveAlways
        owner:self userInfo:nil];
    [self addTrackingArea:ta];
}
- (void)mouseEntered:(NSEvent *)event {
    if (self.splitterType == SplitterTypeVertical) {
        [[NSCursor resizeUpDownCursor] set];
    } else {
        [[NSCursor resizeLeftRightCursor] set];
    }
}
- (void)mouseExited:(NSEvent *)event {
    [[NSCursor arrowCursor] set];
}
- (void)mouseDown:(NSEvent *)event {
    NSWindow* win = self.window;
    if (!win) return;
    NSPoint loc = [win mouseLocationOutsideOfEventStream];
    NSView* contentView = win.contentView;
    NSPoint inContent = [contentView convertPoint:loc fromView:nil];
    
    // CRITICAL: Check if click is over Unity rendering area - if so, let Unity handle it
    if (gUnityRenderingArea != nil && gCenterView != nil) {
        NSRect unityFrame = [contentView convertRect:gUnityRenderingArea.bounds fromView:gUnityRenderingArea];
        NSRect centerViewFrame = [contentView convertRect:gCenterView.bounds fromView:gCenterView];
        unityFrame.origin.x += centerViewFrame.origin.x;
        unityFrame.origin.y += centerViewFrame.origin.y;
        
        if (NSPointInRect(inContent, unityFrame)) {
            // Click is over Unity area - forward to Unity view instead of handling splitter drag
            NSPoint unityLocalPoint = [gUnityRenderingArea convertPoint:inContent fromView:contentView];
            NSEvent* unityEvent = [NSEvent mouseEventWithType:event.type
                                                     location:unityLocalPoint
                                                modifierFlags:event.modifierFlags
                                                    timestamp:event.timestamp
                                                 windowNumber:event.windowNumber
                                                      context:nil
                                                  eventNumber:event.eventNumber
                                                   clickCount:event.clickCount
                                                     pressure:event.pressure];
            [gUnityRenderingArea mouseDown:unityEvent];
            return;
        }
    }
    
    _dragStartPoint = inContent;
    if (self.splitterType == SplitterTypeLeftRight) _dragStartValue = gLeftPanelWidth;
    else if (self.splitterType == SplitterTypeRightLeft) _dragStartValue = gRightPanelWidth;
    else _dragStartValue = gBottomPanelHeight;
    if (gCenterView != nil && gUnityRenderingArea != nil) {
        gDragInProgress = YES;
        // 从 IOSurface 直接获取像素数据创建截图，避免截错区域
        uint32_t width, height, bytesPerRow;
        void* pixelData = getIOSurfacePixelData(&width, &height, &bytesPerRow);
        if (pixelData) {
            gCapturedImageWidth = width;
            gCapturedImageHeight = height;
            NSLog(@"IOSurface capture: width=%u, height=%u, bytesPerRow=%u", width, height, bytesPerRow);
            NSRect unityFrame = gUnityRenderingArea.frame;
            NSLog(@"Unity area: width=%.0f, height=%.0f", unityFrame.size.width, unityFrame.size.height);
        }
        if (pixelData) {
            // IOSurface 是 BGRA 格式 (从调试输出 R=2, G=1, B=0, A=3 可以看出)
            NSBitmapImageRep* bitmapRep = [[NSBitmapImageRep alloc]
                initWithBitmapDataPlanes:NULL
                pixelsWide:width
                pixelsHigh:height
                bitsPerSample:8
                samplesPerPixel:4
                hasAlpha:YES
                isPlanar:NO
                colorSpaceName:NSCalibratedRGBColorSpace
                bitmapFormat:NSBitmapFormatThirtyTwoBitBigEndian | NSBitmapFormatAlphaNonpremultiplied
                bytesPerRow:bytesPerRow
                bitsPerPixel:32];
            if (bitmapRep) {
                memcpy([bitmapRep bitmapData], pixelData, height * bytesPerRow);
                unlockIOSurface();
                NSImage* img = [[NSImage alloc] initWithSize:NSMakeSize(width, height)];
                [img addRepresentation:bitmapRep];
                if (img) {
                    // 垂直翻转图像 (IOSurface 默认是倒过来的)
                    [img lockFocus];
                    NSAffineTransform* transform = [NSAffineTransform transform];
                    [transform translateXBy:0 yBy:height];
                    [transform scaleXBy:1 yBy:-1];
                    [transform concat];
                    NSRect imageRect = NSMakeRect(0, 0, width, height);
                    [img drawInRect:imageRect fromRect:imageRect operation:NSCompositingOperationCopy fraction:1.0];
                    [img unlockFocus];

                    // 保持比例显示：计算缩放比例，确保图像完全显示在容器内
                    NSSize imageSize = img.size;  // 翻转后的图像大小
                    NSSize viewSize = gUnityRenderingArea.frame.size;

                    CGFloat scaleX = viewSize.width / imageSize.width;
                    CGFloat scaleY = viewSize.height / imageSize.height;
                    CGFloat scale = MIN(scaleX, scaleY); // 取最小值，确保完全适应

                    NSSize scaledSize = NSMakeSize(imageSize.width * scale, imageSize.height * scale);
                    NSPoint origin = NSMakePoint(
                        (viewSize.width - scaledSize.width) / 2.0,
                        (viewSize.height - scaledSize.height) / 2.0
                    );

                    // 创建居中的overlay视图
                    gDragOverlayView = [[NSImageView alloc] initWithFrame:NSMakeRect(
                        gUnityRenderingArea.frame.origin.x + origin.x,
                        gUnityRenderingArea.frame.origin.y + origin.y,
                        scaledSize.width,
                        scaledSize.height
                    )];

                    // 创建按比例缩放的图像
                    NSImage* scaledImg = [[NSImage alloc] initWithSize:scaledSize];
                    [scaledImg lockFocus];
                    [img drawInRect:NSMakeRect(0, 0, scaledSize.width, scaledSize.height)
                           fromRect:NSMakeRect(0, 0, imageSize.width, imageSize.height)
                          operation:NSCompositingOperationCopy
                           fraction:1.0];
                    [scaledImg unlockFocus];

                    gDragOverlayView.image = scaledImg;
                    gDragOverlayView.imageScaling = NSImageScaleNone; // 不缩放，使用我们计算的大小

                    [gCenterView addSubview:gDragOverlayView positioned:NSWindowAbove relativeTo:gUnityRenderingArea];
                    NativeUIDragStarted();
                }
            } else {
                unlockIOSurface();
            }
        }
    }
}
- (void)mouseDragged:(NSEvent *)event {
    NSWindow* win = self.window;
    if (!win || !gNativeWindow) return;
    NSPoint loc = [win mouseLocationOutsideOfEventStream];
    NSView* contentView = win.contentView;
    NSPoint inContent = [contentView convertPoint:loc fromView:nil];
    CGFloat contentWidth = contentView.bounds.size.width;
    CGFloat contentHeight = contentView.bounds.size.height;

    {
        std::lock_guard<std::mutex> lock(gLayoutMutex);
        if (self.splitterType == SplitterTypeLeftRight) {
            CGFloat delta = inContent.x - _dragStartPoint.x;
            CGFloat newLeft = _dragStartValue + delta;
            CGFloat maxLeft = contentWidth - kSplitterWidth*2 - kMinRightPanelWidth - kMinCenterWidth;
            newLeft = fmax(kMinLeftPanelWidth, fmin(newLeft, maxLeft));
            gLeftPanelWidth = newLeft;
        } else if (self.splitterType == SplitterTypeRightLeft) {
            CGFloat delta = _dragStartPoint.x - inContent.x;
            CGFloat newRight = _dragStartValue + delta;
            CGFloat maxRight = contentWidth - kSplitterWidth*2 - kMinLeftPanelWidth - kMinCenterWidth;
            newRight = fmax(kMinRightPanelWidth, fmin(newRight, maxRight));
            gRightPanelWidth = newRight;
        } else {
            CGFloat delta = inContent.y - _dragStartPoint.y;
            CGFloat newBottom = _dragStartValue + delta;
            CGFloat maxBottom = contentHeight - 30 - kSplitterWidth - kMinCenterHeight;
            newBottom = fmax(kMinBottomPanelHeight, fmin(newBottom, maxBottom));
            gBottomPanelHeight = newBottom;
        }
    }
    updateNativeUILayout(contentWidth, contentHeight);
    NativeUINotifyLayoutChanged();
}
- (void)mouseUp:(NSEvent *)event {
    if (gDragInProgress) {
        gDragInProgress = NO;
        gCapturedImageWidth = 0;
        gCapturedImageHeight = 0;
        if (gDragOverlayView != nil) {
            [gDragOverlayView removeFromSuperview];
            gDragOverlayView = nil;
        }
        NativeUIDragEnded();
    }
    [[NSCursor arrowCursor] set];
}
@end

extern "C" {
    // Create native UI window and layout
    void* createNativeUIWindow(uint32_t windowId, float width, float height) {
        @autoreleasepool {
            // Get Electron window's content view
            // windowId is actually a pointer value (from getNativeWindowHandle Buffer)
            // We need to cast it carefully - the Buffer contains the NSWindow* pointer value
            NSWindow* electronWindow = nil;
            
            // Try to use it as a pointer first (if it's a valid pointer value)
            if (windowId != 0) {
                // On 64-bit macOS, we need to handle this differently
                // The windowId might be the lower 32 bits, but we should get the full pointer
                // Actually, let's just find the window by iterating through all windows
                // This is safer than trying to cast an arbitrary number to a pointer
            }
            
            // Find window by iterating through all windows
            // This is the safest approach
            NSArray* windows = [NSApplication sharedApplication].windows;
            for (NSWindow* window in windows) {
                // Check if this window matches (we'll use the first Electron window we find)
                // Or we could check window number if windowId is actually a window number
                NSInteger winNum = [window windowNumber];
                if (winNum == (NSInteger)windowId || windowId == 0) {
                    electronWindow = window;
                    NSLog(@"createNativeUIWindow: Found window by number: %ld, title: %@", (long)winNum, [window title]);
                    break;
                }
            }
            
            // If still not found, use the first window (should be the main Electron window)
            if (electronWindow == nil && windows.count > 0) {
                electronWindow = windows[0];
                NSLog(@"createNativeUIWindow: Using first available window: %@, number: %ld", 
                      [electronWindow title], (long)[electronWindow windowNumber]);
            }
            
            if (electronWindow == nil) {
                NSLog(@"createNativeUIWindow: Cannot find any Electron window");
                NSLog(@"createNativeUIWindow: Available windows:");
                for (NSWindow* window in windows) {
                    NSLog(@"  - Window number: %ld, title: %@", (long)[window windowNumber], [window title]);
                }
                return nil;
            }
            
            gNativeWindow = electronWindow;
            NSView* contentView = [electronWindow contentView];
            
            // Clear existing subviews (remove WebView)
            for (NSView* subview in [contentView.subviews copy]) {
                [subview removeFromSuperview];
            }
            
            // Enable layer-backed view
            if (!contentView.wantsLayer) {
                contentView.wantsLayer = YES;
            }
            contentView.layer.backgroundColor = [[NSColor colorWithRed:0.12 green:0.12 blue:0.12 alpha:1.0] CGColor];
            
            // Create title bar (30px height) - Make it draggable for window movement
            gTitleBar = [[NSView alloc] initWithFrame:NSMakeRect(0, height - 30, width, 30)];
            gTitleBar.wantsLayer = YES;
            gTitleBar.layer.backgroundColor = [[NSColor colorWithRed:0.18 green:0.18 blue:0.18 alpha:1.0] CGColor];
            
            // Make title bar draggable (for window movement)
            // On macOS, we need to set the window's movableByWindowBackground property
            [electronWindow setMovableByWindowBackground:YES];
            
            // Title label (add before draggable view so it's below)
            NSTextField* titleLabel = [[NSTextField alloc] initWithFrame:NSMakeRect(80, 5, width - 160, 20)];
            titleLabel.stringValue = @"Unisis Editor";
            titleLabel.alignment = NSTextAlignmentCenter;
            titleLabel.font = [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
            titleLabel.textColor = [NSColor colorWithRed:0.88 green:0.88 blue:0.88 alpha:1.0];
            titleLabel.backgroundColor = [NSColor clearColor];
            titleLabel.bordered = NO;
            titleLabel.editable = NO;
            titleLabel.selectable = NO;
            [gTitleBar addSubview:titleLabel];
            
            // Add transparent draggable view on top of title bar (after label, so it's on top)
            // CRITICAL: This view must be on top of all other views to enable window dragging
            DraggableTitleBarView* draggableTitleBar = [[DraggableTitleBarView alloc] initWithFrame:NSMakeRect(0, 0, width, 30)];
            draggableTitleBar.wantsLayer = YES;
            draggableTitleBar.layer.backgroundColor = [[NSColor clearColor] CGColor]; // Transparent, just for dragging
            // Set zPosition to ensure it's above all other views (including BrowserViews)
            draggableTitleBar.layer.zPosition = 100000.0;
            [gTitleBar addSubview:draggableTitleBar];
            
            [contentView addSubview:gTitleBar];
            
            float contentHeight = height - 30;
            float centerWidth = width - gLeftPanelWidth - gRightPanelWidth - kSplitterWidth * 2;
            float panelHeight = contentHeight - gBottomPanelHeight - kSplitterWidth;
            
            // Bottom panel: 仅中间列 (左 splitter 右侧起)
            gBottomPanel = [[NSView alloc] initWithFrame:NSMakeRect(gLeftPanelWidth + kSplitterWidth, 0, centerWidth, gBottomPanelHeight)];
            gBottomPanel.wantsLayer = YES;
            gBottomPanel.layer.backgroundColor = [[NSColor colorWithRed:0.15 green:0.15 blue:0.15 alpha:1.0] CGColor];
            
            NSView* bottomHeader = [[NSView alloc] initWithFrame:NSMakeRect(0, gBottomPanelHeight - 30, centerWidth, 30)];
            bottomHeader.wantsLayer = YES;
            bottomHeader.layer.backgroundColor = [[NSColor colorWithRed:0.18 green:0.18 blue:0.18 alpha:1.0] CGColor];
            
            // Create tab control handler
            if (gBottomTabHandler == nil) {
                gBottomTabHandler = [[BottomTabHandler alloc] init];
            }
            
            // Create segmented control for Resources and Console tabs
            gBottomTabControl = [[NSSegmentedControl alloc] initWithFrame:NSMakeRect(12, 4, 200, 22)];
            [gBottomTabControl setSegmentCount:2];
            [gBottomTabControl setLabel:@"Resources" forSegment:0];
            [gBottomTabControl setLabel:@"Console" forSegment:1];
            [gBottomTabControl setSelectedSegment:0]; // Default to Resources
            [gBottomTabControl setSegmentStyle:NSSegmentStyleRounded];
            [gBottomTabControl setTarget:gBottomTabHandler];
            [gBottomTabControl setAction:@selector(tabControlChanged:)];
            gBottomTabSelectedIndex = 0;
            
            [bottomHeader addSubview:gBottomTabControl];
            [gBottomPanel addSubview:bottomHeader];
            
            [contentView addSubview:gBottomPanel];
            
            gLeftPanel = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, gLeftPanelWidth, contentHeight)];
            gLeftPanel.wantsLayer = YES;
            // gLeftPanel.layer.backgroundColor = [[NSColor yellowColor] CGColor]; // Yellow background
            
            NSView* leftHeader = [[NSView alloc] initWithFrame:NSMakeRect(0, contentHeight - 30, gLeftPanelWidth, 30)];
            leftHeader.wantsLayer = YES;
            // leftHeader.layer.backgroundColor = [[NSColor yellowColor] CGColor]; // Yellow background
            
            NSTextField* leftHeaderLabel = [[NSTextField alloc] initWithFrame:NSMakeRect(12, 5, gLeftPanelWidth - 24, 20)];
            leftHeaderLabel.stringValue = @"Scene Hierarchy";
            leftHeaderLabel.font = [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
            leftHeaderLabel.textColor = [NSColor colorWithRed:0.8 green:0.8 blue:0.8 alpha:1.0];
            leftHeaderLabel.backgroundColor = [NSColor clearColor];
            leftHeaderLabel.bordered = NO;
            leftHeaderLabel.editable = NO;
            leftHeaderLabel.selectable = NO;
            [leftHeader addSubview:leftHeaderLabel];
            [gLeftPanel addSubview:leftHeader];
            
            const float leftContentHeight = contentHeight - 30;
            gLeftScrollView = [[NSScrollView alloc] initWithFrame:NSMakeRect(0, 0, gLeftPanelWidth, leftContentHeight)];
            gLeftScrollView.hasVerticalScroller = YES;
            gLeftScrollView.hasHorizontalScroller = NO;
            gLeftScrollView.autohidesScrollers = YES;
            gLeftScrollView.borderType = NSNoBorder;
            gLeftScrollView.backgroundColor = [NSColor colorWithRed:0.12 green:0.12 blue:0.12 alpha:1.0]; // Dark background
            
            gSceneHierarchyView = [[NSOutlineView alloc] initWithFrame:NSMakeRect(0, 0, gLeftPanelWidth - 20, leftContentHeight)];
            gSceneHierarchyView.headerView = nil;
            gSceneHierarchyView.backgroundColor = [NSColor colorWithRed:0.12 green:0.12 blue:0.12 alpha:1.0]; // Dark background
            gSceneHierarchyView.selectionHighlightStyle = NSTableViewSelectionHighlightStyleSourceList;
            
            // Add sample data
            NSTableColumn* column = [[NSTableColumn alloc] initWithIdentifier:@"name"];
            column.width = gLeftPanelWidth - 20;
            [gSceneHierarchyView addTableColumn:column];
            gSceneHierarchyView.outlineTableColumn = column;
            
            // Set data source
            SimpleHierarchyDataSource* dataSource = [[SimpleHierarchyDataSource alloc] init];
            gSceneHierarchyView.dataSource = dataSource;
            
            gLeftScrollView.documentView = gSceneHierarchyView;
            [gLeftPanel addSubview:gLeftScrollView];
            
            [contentView addSubview:gLeftPanel];
            
            gCenterView = [[NSView alloc] initWithFrame:NSMakeRect(gLeftPanelWidth + kSplitterWidth, gBottomPanelHeight + kSplitterWidth, centerWidth, panelHeight)];
            gCenterView.wantsLayer = YES;
            gCenterView.layer.backgroundColor = [[NSColor colorWithRed:0.12 green:0.12 blue:0.12 alpha:1.0] CGColor];
            
            // Center header (30px height) - "Unity View" title (at top of center view, Y = panelHeight - 30 relative to center view)
            NSView* centerHeader = [[NSView alloc] initWithFrame:NSMakeRect(0, panelHeight - 30, centerWidth, 30)];
            centerHeader.wantsLayer = YES;
            centerHeader.layer.backgroundColor = [[NSColor colorWithRed:0.18 green:0.18 blue:0.18 alpha:1.0] CGColor];
            
            NSTextField* centerHeaderLabel = [[NSTextField alloc] initWithFrame:NSMakeRect(12, 5, 200, 20)];
            centerHeaderLabel.stringValue = @"Unity View";
            centerHeaderLabel.font = [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
            centerHeaderLabel.textColor = [NSColor colorWithRed:0.8 green:0.8 blue:0.8 alpha:1.0];
            centerHeaderLabel.backgroundColor = [NSColor clearColor];
            centerHeaderLabel.bordered = NO;
            centerHeaderLabel.editable = NO;
            centerHeaderLabel.selectable = NO;
            [centerHeader addSubview:centerHeaderLabel];
            
            // Create Unity rendering area (below header, with gold background for debugging, height = panelHeight - 30)
            // Use custom UnityRenderingView that can receive keyboard events
            static UnityInputHandler* unityInputHandler = nil;
            if (unityInputHandler == nil) {
                unityInputHandler = [[UnityInputHandler alloc] init];
                NSLog(@"Native: Created UnityInputHandler");
            }
            
            UnityRenderingView* unityView = [[UnityRenderingView alloc] initWithFrame:NSMakeRect(0, 0, centerWidth, panelHeight - 30)];
            unityView.wantsLayer = YES;
            unityView.layer.backgroundColor = [[NSColor colorWithRed:0.12 green:0.12 blue:0.12 alpha:1.0] CGColor]; // Dark background
            unityView.inputHandler = unityInputHandler;
            
            // Enable mouse tracking to receive mouse moved events
            NSTrackingArea* trackingArea = [[NSTrackingArea alloc] initWithRect:unityView.bounds
                                                                         options:(NSTrackingMouseMoved | NSTrackingActiveInKeyWindow | NSTrackingInVisibleRect)
                                                                           owner:unityView
                                                                        userInfo:nil];
            [unityView addTrackingArea:trackingArea];
            
            gUnityRenderingArea = unityView;
            [gCenterView addSubview:gUnityRenderingArea];
            
            NSLog(@"Native: Created UnityRenderingView with input handler and mouse tracking");
            
            // Control buttons
            if (gPlayButtonHandler == nil) gPlayButtonHandler = [[PlayButtonHandler alloc] init];
            NSButton* playBtn = [[NSButton alloc] initWithFrame:NSMakeRect((CGFloat)centerWidth - 90, 3, 24, 24)];
            [playBtn setTitle:@"▶"];
            [playBtn setBezelStyle:NSBezelStyleRegularSquare];
            [playBtn setButtonType:NSButtonTypeMomentaryPushIn];
            [playBtn setTarget:gPlayButtonHandler];
            [playBtn setAction:@selector(playButtonClicked:)];
            [centerHeader addSubview:playBtn];
            
            NSButton* pauseBtn = [[NSButton alloc] initWithFrame:NSMakeRect((CGFloat)centerWidth - 60, 3, 24, 24)];
            [pauseBtn setTitle:@"⏸"];
            [pauseBtn setBezelStyle:NSBezelStyleRegularSquare];
            [pauseBtn setButtonType:NSButtonTypeMomentaryPushIn];
            [centerHeader addSubview:pauseBtn];
            
            NSButton* stopBtn = [[NSButton alloc] initWithFrame:NSMakeRect((CGFloat)centerWidth - 30, 3, 24, 24)];
            [stopBtn setTitle:@"⏹"];
            [stopBtn setBezelStyle:NSBezelStyleRegularSquare];
            [stopBtn setButtonType:NSButtonTypeMomentaryPushIn];
            [centerHeader addSubview:stopBtn];
            
            gCenterHeader = centerHeader;
            [gCenterView addSubview:centerHeader];
            [contentView addSubview:gCenterView];
            
            gRightPanel = [[NSView alloc] initWithFrame:NSMakeRect(width - gRightPanelWidth, 0, gRightPanelWidth, contentHeight)];
            gRightPanel.wantsLayer = YES;
            // gRightPanel.layer.backgroundColor = [[NSColor greenColor] CGColor]; // Green background
            
            // Right panel header (at top of right panel)
            NSView* rightHeader = [[NSView alloc] initWithFrame:NSMakeRect(0, contentHeight - 30, gRightPanelWidth, 30)];
            rightHeader.wantsLayer = YES;
            // rightHeader.layer.backgroundColor = [[NSColor greenColor] CGColor]; // Green background
            
            NSTextField* rightHeaderLabel = [[NSTextField alloc] initWithFrame:NSMakeRect(12, 5, gRightPanelWidth - 24, 20)];
            rightHeaderLabel.stringValue = @"Inspector";
            rightHeaderLabel.font = [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
            rightHeaderLabel.textColor = [NSColor colorWithRed:0.8 green:0.8 blue:0.8 alpha:1.0];
            rightHeaderLabel.backgroundColor = [NSColor clearColor];
            rightHeaderLabel.bordered = NO;
            rightHeaderLabel.editable = NO;
            rightHeaderLabel.selectable = NO;
            [rightHeader addSubview:rightHeaderLabel];
            [gRightPanel addSubview:rightHeader];
            
            // Right panel content - BrowserView will be added by Electron main process
            // No need for native scroll view, as BrowserView handles the content
            
            [contentView addSubview:gRightPanel];
            
            // Splitters（放在最上层以便接收鼠标）
            gLeftSplitter = [[SplitterView alloc] initWithFrame:NSMakeRect(gLeftPanelWidth, 0, kSplitterWidth, contentHeight)];
            [(SplitterView*)gLeftSplitter setSplitterType:SplitterTypeLeftRight];
            gLeftSplitter.wantsLayer = YES;
            gLeftSplitter.layer.backgroundColor = [[NSColor colorWithWhite:0.2 alpha:0.5] CGColor];
            [(SplitterView*)gLeftSplitter updateTrackingArea];
            [contentView addSubview:gLeftSplitter];
            
            gRightSplitter = [[SplitterView alloc] initWithFrame:NSMakeRect(width - gRightPanelWidth - kSplitterWidth, 0, kSplitterWidth, contentHeight)];
            [(SplitterView*)gRightSplitter setSplitterType:SplitterTypeRightLeft];
            gRightSplitter.wantsLayer = YES;
            gRightSplitter.layer.backgroundColor = [[NSColor colorWithWhite:0.2 alpha:0.5] CGColor];
            [(SplitterView*)gRightSplitter updateTrackingArea];
            [contentView addSubview:gRightSplitter];
            
            gBottomSplitter = [[SplitterView alloc] initWithFrame:NSMakeRect(gLeftPanelWidth + kSplitterWidth, gBottomPanelHeight, centerWidth, kSplitterWidth)];
            [(SplitterView*)gBottomSplitter setSplitterType:SplitterTypeVertical];
            gBottomSplitter.wantsLayer = YES;
            gBottomSplitter.layer.backgroundColor = [[NSColor colorWithWhite:0.2 alpha:0.5] CGColor];
            [(SplitterView*)gBottomSplitter updateTrackingArea];
            [contentView addSubview:gBottomSplitter];
            
            NSLog(@"createNativeUIWindow: Created layout with splitters - Left: %.0f, Center: %.0f, Right: %.0f, Bottom: %.0f", gLeftPanelWidth, centerWidth, gRightPanelWidth, gBottomPanelHeight);
            return (__bridge_retained void*)gCenterView;
        }
    }
    
    // Get center view bounds for Unity layer placement
    // Get center view bounds for Unity layer placement
    // Returns the bounds of gUnityRenderingArea (the actual Unity rendering area, excluding header)
    // CRITICAL: Coordinates are relative to contentView, using NSView coordinate system (bottom=0, top=max)
    // Get center view bounds for Unity layer placement
    // Returns the bounds of gUnityRenderingArea (the actual Unity rendering area, excluding header)
    // CRITICAL: Coordinates are relative to contentView, using NSView coordinate system (bottom=0, top=max)
    // Set Unity rendering dimensions (called when IOSurface is initialized)
    void setUnityRenderDimensions(uint32_t width, uint32_t height) {
        gUnityRenderWidth = width;
        gUnityRenderHeight = height;
        gUnityDimensionsKnown = YES;
        NSLog(@"setUnityRenderDimensions: Unity render size set to %ux%u", width, height);
    }

    void getCenterViewBounds(float* x, float* y, float* width, float* height) {
        // 3D 全屏时：返回整个 contentView 区域，surface 撑满窗口
        if (g3DFullscreen && gNativeWindow != nil) {
            NSView* contentView = gNativeWindow.contentView;
            if (contentView != nil) {
                NSRect bounds = contentView.bounds;
                if (x) *x = 0;
                if (y) *y = 0;
                if (width) *width = (float)bounds.size.width;
                if (height) *height = (float)bounds.size.height;
                return;
            }
        }
        if (gUnityRenderingArea != nil && gCenterView != nil) {
            // Get gUnityRenderingArea's frame relative to gCenterView
            NSRect unityAreaFrame = gUnityRenderingArea.frame;
            // Get gCenterView's frame relative to contentView
            NSRect centerViewFrame = gCenterView.frame;

            // Check if we know Unity's render dimensions and should keep aspect ratio
            if (gUnityDimensionsKnown && gUnityRenderWidth > 0 && gUnityRenderHeight > 0) {
                // Calculate scale to fit Unity aspect ratio within gUnityRenderingArea
                NSSize containerSize = unityAreaFrame.size;
                CGFloat scaleX = containerSize.width / (CGFloat)gUnityRenderWidth;
                CGFloat scaleY = containerSize.height / (CGFloat)gUnityRenderHeight;
                CGFloat scale = MIN(scaleX, scaleY); // Keep aspect ratio

                NSSize scaledSize = NSMakeSize((CGFloat)gUnityRenderWidth * scale, (CGFloat)gUnityRenderHeight * scale);
                NSPoint offset = NSMakePoint(
                    (containerSize.width - scaledSize.width) / 2.0,
                    (containerSize.height - scaledSize.height) / 2.0
                );

                // Position within gUnityRenderingArea (relative to gCenterView)
                NSRect scaledFrame = NSMakeRect(
                    unityAreaFrame.origin.x + offset.x,
                    unityAreaFrame.origin.y + offset.y,
                    scaledSize.width,
                    scaledSize.height
                );

                // Convert to absolute contentView coordinates
                if (x) *x = centerViewFrame.origin.x + scaledFrame.origin.x;
                if (y) *y = centerViewFrame.origin.y + scaledFrame.origin.y;
                if (width) *width = scaledSize.width;
                if (height) *height = scaledSize.height;

                NSLog(@"getCenterViewBounds: Unity resolution: %ux%u, Container: %.0fx%.0f, Scale: %.3f",
                      gUnityRenderWidth, gUnityRenderHeight, containerSize.width, containerSize.height, scale);
                NSLog(@"getCenterViewBounds: Returning proportional bounds: (%.0f, %.0f) size %.0fx%.0f",
                      centerViewFrame.origin.x + scaledFrame.origin.x,
                      centerViewFrame.origin.y + scaledFrame.origin.y,
                      scaledSize.width, scaledSize.height);
            } else {
                // Fallback to filling entire area if Unity dimensions not known yet
                if (x) *x = centerViewFrame.origin.x + unityAreaFrame.origin.x;
                if (y) *y = centerViewFrame.origin.y + unityAreaFrame.origin.y;
                if (width) *width = unityAreaFrame.size.width;
                if (height) *height = unityAreaFrame.size.height;

                NSLog(@"getCenterViewBounds: Unity dimensions not known yet, filling entire area: (%.0f, %.0f) size %.0fx%.0f",
                      centerViewFrame.origin.x + unityAreaFrame.origin.x,
                      centerViewFrame.origin.y + unityAreaFrame.origin.y,
                      unityAreaFrame.size.width, unityAreaFrame.size.height);
            }
        } else if (gCenterView != nil) {
            // Fallback to center view bounds if gUnityRenderingArea is not available
            NSRect frame = gCenterView.frame;
            if (x) *x = frame.origin.x;
            if (y) *y = frame.origin.y;
            if (width) *width = frame.size.width;
            if (height) *height = frame.size.height - 30; // Exclude header
            NSLog(@"getCenterViewBounds: Fallback - Using gCenterView bounds: (%.0f, %.0f) size %.0fx%.0f",
                  frame.origin.x, frame.origin.y, frame.size.width, frame.size.height - 30);
        }
    }
    
    void updateNativeUILayout(float width, float height) {
        @autoreleasepool {
            if (gNativeWindow == nil) return;
            // 3D 全屏时：只更新 center/Unity 为整窗大小，窗口缩放时保持撑满
            if (g3DFullscreen) {
                if (gCenterView != nil) gCenterView.frame = NSMakeRect(0, 0, width, height);
                if (gUnityRenderingArea != nil) gUnityRenderingArea.frame = NSMakeRect(0, 0, width, height);
                NativeUINotifyLayoutChanged();
                return;
            }
            float contentHeight = height - 30;
            float centerWidth = width - gLeftPanelWidth - gRightPanelWidth - kSplitterWidth * 2;
            float panelHeight = contentHeight - gBottomPanelHeight - kSplitterWidth;
            float leftContentHeight = contentHeight - 30;
            
            if (gTitleBar != nil) {
                gTitleBar.frame = NSMakeRect(0, height - 30, width, 30);
            }
            if (gBottomPanel != nil) {
                gBottomPanel.frame = NSMakeRect(gLeftPanelWidth + kSplitterWidth, 0, centerWidth, gBottomPanelHeight);
                if (gBottomPanel.subviews.count > 0) {
                    NSView* bottomHeader = gBottomPanel.subviews[0];
                    bottomHeader.frame = NSMakeRect(0, gBottomPanelHeight - 30, centerWidth, 30);
                }
            }
            if (gLeftPanel != nil) {
                gLeftPanel.frame = NSMakeRect(0, 0, gLeftPanelWidth, contentHeight);
                if (gLeftPanel.subviews.count > 0) {
                    NSView* header = gLeftPanel.subviews[0];
                    header.frame = NSMakeRect(0, contentHeight - 30, gLeftPanelWidth, 30);
                }
                if (gLeftScrollView != nil) {
                    gLeftScrollView.frame = NSMakeRect(0, 0, gLeftPanelWidth, leftContentHeight);
                }
                if (gSceneHierarchyView != nil) {
                    gSceneHierarchyView.frame = NSMakeRect(0, 0, gLeftPanelWidth - 20, leftContentHeight);
                }
            }
            if (gCenterView != nil) {
                gCenterView.frame = NSMakeRect(gLeftPanelWidth + kSplitterWidth, gBottomPanelHeight + kSplitterWidth, centerWidth, panelHeight);
                if (gCenterHeader != nil) {
                    gCenterHeader.frame = NSMakeRect(0, panelHeight - 30, centerWidth, 30);
                }
                if (gUnityRenderingArea != nil) {
                    gUnityRenderingArea.frame = NSMakeRect(0, 0, centerWidth, panelHeight - 30);
                }
                if (gDragInProgress && gDragOverlayView != nil && gCapturedImageWidth > 0 && gCapturedImageHeight > 0) {
                    // 拖拽时重新计算overlay的frame和图像，保持比例
                    NSSize originalImageSize = NSMakeSize(gCapturedImageWidth, gCapturedImageHeight); // 原始IOSurface大小
                    NSSize viewSize = gUnityRenderingArea.frame.size;

                    CGFloat scaleX = viewSize.width / originalImageSize.width;
                    CGFloat scaleY = viewSize.height / originalImageSize.height;
                    CGFloat scale = MIN(scaleX, scaleY);

                    NSSize scaledSize = NSMakeSize(originalImageSize.width * scale, originalImageSize.height * scale);
                    NSPoint origin = NSMakePoint(
                        (viewSize.width - scaledSize.width) / 2.0,
                        (viewSize.height - scaledSize.height) / 2.0
                    );

                    // 重新创建按比例缩放的图像
                    NSImage* scaledImg = [[NSImage alloc] initWithSize:scaledSize];
                    [scaledImg lockFocus];
                    [gDragOverlayView.image drawInRect:NSMakeRect(0, 0, scaledSize.width, scaledSize.height)
                                               fromRect:NSMakeRect(0, 0, gDragOverlayView.image.size.width, gDragOverlayView.image.size.height)
                                              operation:NSCompositingOperationCopy
                                               fraction:1.0];
                    [scaledImg unlockFocus];

                    gDragOverlayView.image = scaledImg;
                    gDragOverlayView.frame = NSMakeRect(
                        gUnityRenderingArea.frame.origin.x + origin.x,
                        gUnityRenderingArea.frame.origin.y + origin.y,
                        scaledSize.width,
                        scaledSize.height
                    );
                }
            }
            if (gRightPanel != nil) {
                gRightPanel.frame = NSMakeRect(width - gRightPanelWidth, 0, gRightPanelWidth, contentHeight);
                if (gRightPanel.subviews.count > 0) {
                    NSView* header = gRightPanel.subviews[0];
                    header.frame = NSMakeRect(0, contentHeight - 30, gRightPanelWidth, 30);
                }
                if (gRightWebView != nil) {
                    gRightWebView.frame = NSMakeRect(0, 0, gRightPanelWidth, contentHeight - 30);
                }
            }
            if (gBottomPanel != nil && (gBottomResourcesWebView != nil || gBottomConsoleWebView != nil)) {
                float bottomContentH = gBottomPanelHeight - 30;
                if (gBottomResourcesWebView != nil) {
                    gBottomResourcesWebView.frame = NSMakeRect(0, 0, centerWidth, bottomContentH);
                    gBottomResourcesWebView.hidden = (gBottomTabSelectedIndex != 0);
                }
                if (gBottomConsoleWebView != nil) {
                    gBottomConsoleWebView.frame = NSMakeRect(0, 0, centerWidth, bottomContentH);
                    gBottomConsoleWebView.hidden = (gBottomTabSelectedIndex != 1);
                }
            }
            if (gLeftPanel != nil && gLeftWebView != nil) {
                gLeftWebView.frame = NSMakeRect(0, 0, gLeftPanelWidth, leftContentHeight);
            }
            if (gLeftSplitter != nil) {
                gLeftSplitter.frame = NSMakeRect(gLeftPanelWidth, 0, kSplitterWidth, contentHeight);
            }
            if (gRightSplitter != nil) {
                gRightSplitter.frame = NSMakeRect(width - gRightPanelWidth - kSplitterWidth, 0, kSplitterWidth, contentHeight);
            }
            if (gBottomSplitter != nil) {
                gBottomSplitter.frame = NSMakeRect(gLeftPanelWidth + kSplitterWidth, gBottomPanelHeight, centerWidth, kSplitterWidth);
            }
        }
    }
    
    void setPanelContentURLs(const char* leftPath, const char* rightPath, const char* resourcesPath, const char* consolePath) {
        @autoreleasepool {
            if (gNativeWindow == nil) return;
            NSView* contentView = gNativeWindow.contentView;
            if (contentView == nil) return;
            NSRect bounds = contentView.bounds;
            float w = (float)bounds.size.width;
            float h = (float)bounds.size.height;
            float contentHeight = h - 30;
            float leftContentHeight = contentHeight - 30;
            float centerWidth = w - gLeftPanelWidth - gRightPanelWidth - kSplitterWidth * 2;
            float bottomContentH = gBottomPanelHeight - 30;

            WKWebViewConfiguration* config = [[WKWebViewConfiguration alloc] init];
            config.processPool = [WKProcessPool new];

            if (leftPath && strlen(leftPath) > 0 && gLeftPanel != nil) {
                NSString* path = [NSString stringWithUTF8String:leftPath];
                NSURL* url = [NSURL fileURLWithPath:path];
                if (url != nil) {
                    WKWebViewConfiguration* leftConfig = [[WKWebViewConfiguration alloc] init];
                    leftConfig.processPool = config.processPool;
                    WKUserContentController* leftUserContent = [[WKUserContentController alloc] init];
                    if (gWebViewMessageHandler == nil) {
                        gWebViewMessageHandler = [[WebViewMessageHandler alloc] init];
                    }
                    [leftUserContent addScriptMessageHandler:gWebViewMessageHandler name:@"electronIPC"];
                    NSString* leftAPIScript = @"(function(){"
                        @"var messageId=0;var pendingCallbacks={};"
                        @"window.electronAPI={"
                        @"getExamplesTree:function(){return new Promise(function(resolve,reject){"
                        @"var id=++messageId;pendingCallbacks[id]={resolve:resolve,reject:reject};"
                        @"window.webkit.messageHandlers.electronIPC.postMessage({source:'left',id:id,channel:'get-examples-tree',args:[]});"
                        @"});},"
                        @"requestReloadWithExample:function(pyFileName){"
                        @"window.webkit.messageHandlers.electronIPC.postMessage({source:'left',channel:'run-example-reload',args:[pyFileName]});"
                        @"},"
                        @"_handleResponse:function(id,success,result){"
                        @"if(pendingCallbacks[id]){"
                        @"if(success)pendingCallbacks[id].resolve(result);else pendingCallbacks[id].reject(new Error(result));"
                        @"delete pendingCallbacks[id];}}};"
                        @"})();";
                    WKUserScript* leftAPIScriptObj = [[WKUserScript alloc] initWithSource:leftAPIScript injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:YES];
                    [leftUserContent addUserScript:leftAPIScriptObj];
                    leftConfig.userContentController = leftUserContent;
                    gLeftWebView = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, gLeftPanelWidth, leftContentHeight) configuration:leftConfig];
                    gLeftWebView.wantsLayer = YES;
                    [gLeftWebView loadFileURL:url allowingReadAccessToURL:url.URLByDeletingLastPathComponent];
                    [gLeftPanel addSubview:gLeftWebView positioned:NSWindowAbove relativeTo:gLeftScrollView];
                    if (gLeftScrollView != nil) gLeftScrollView.hidden = YES;
                }
            }
            if (rightPath && strlen(rightPath) > 0 && gRightPanel != nil) {
                NSString* path = [NSString stringWithUTF8String:rightPath];
                NSURL* url = [NSURL fileURLWithPath:path];
                if (url != nil) {
                    gRightWebView = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, gRightPanelWidth, contentHeight - 30) configuration:config];
                    gRightWebView.wantsLayer = YES;
                    [gRightWebView loadFileURL:url allowingReadAccessToURL:url.URLByDeletingLastPathComponent];
                    [gRightPanel addSubview:gRightWebView];
                }
            }
            if (resourcesPath && strlen(resourcesPath) > 0 && gBottomPanel != nil) {
                NSString* path = [NSString stringWithUTF8String:resourcesPath];
                NSURL* url = [NSURL fileURLWithPath:path];
                if (url != nil) {
                    // Create separate config for Resources WebView with message handler
                    WKWebViewConfiguration* resourcesConfig = [[WKWebViewConfiguration alloc] init];
                    resourcesConfig.processPool = config.processPool;
                    
                    // Create user content controller for message handling
                    WKUserContentController* userContentController = [[WKUserContentController alloc] init];
                    
                    // Create message handler (use static instance)
                    if (gWebViewMessageHandler == nil) {
                        gWebViewMessageHandler = [[WebViewMessageHandler alloc] init];
                    }
                    [userContentController addScriptMessageHandler:gWebViewMessageHandler name:@"electronIPC"];
                    
                    // Inject electronAPI script
                    NSString* electronAPIScript = @"(function() {"
                        @"  var messageId = 0;"
                        @"  var pendingCallbacks = {};"
                        @"  window.electronAPI = {"
                        @"    getAssetsTree: function() {"
                        @"      return new Promise(function(resolve, reject) {"
                        @"        var id = ++messageId;"
                        @"        pendingCallbacks[id] = {resolve: resolve, reject: reject};"
                        @"        window.webkit.messageHandlers.electronIPC.postMessage({"
                        @"          id: id,"
                        @"          channel: 'get-assets-tree',"
                        @"          args: []"
                        @"        });"
                        @"      });"
                        @"    },"
                        @"    getUnityConfig: function() {"
                        @"      return new Promise(function(resolve, reject) {"
                        @"        var id = ++messageId;"
                        @"        pendingCallbacks[id] = {resolve: resolve, reject: reject};"
                        @"        window.webkit.messageHandlers.electronIPC.postMessage({"
                        @"          id: id,"
                        @"          channel: 'unity:get-config',"
                        @"          args: []"
                        @"        });"
                        @"      });"
                        @"    },"
                        @"    openAssetPath: function(path) {"
                        @"      window.webkit.messageHandlers.electronIPC.postMessage({"
                        @"        channel: 'open-asset-path',"
                        @"        args: [path]"
                        @"      });"
                        @"    },"
                        @"    _handleResponse: function(id, success, result) {"
                        @"      if (pendingCallbacks[id]) {"
                        @"        if (success) {"
                        @"          pendingCallbacks[id].resolve(result);"
                        @"        } else {"
                        @"          pendingCallbacks[id].reject(new Error(result));"
                        @"        }"
                        @"        delete pendingCallbacks[id];"
                        @"      }"
                        @"    }"
                        @"  };"
                        @"})();";
                    WKUserScript* electronAPIScriptObj = [[WKUserScript alloc] initWithSource:electronAPIScript injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:YES];
                    [userContentController addUserScript:electronAPIScriptObj];
                    
                    resourcesConfig.userContentController = userContentController;
                    
                    gBottomResourcesWebView = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, centerWidth, bottomContentH) configuration:resourcesConfig];
                    gBottomResourcesWebView.wantsLayer = YES;
                    [gBottomResourcesWebView loadFileURL:url allowingReadAccessToURL:url.URLByDeletingLastPathComponent];
                    [gBottomPanel addSubview:gBottomResourcesWebView];
                    gBottomResourcesWebView.hidden = (gBottomTabSelectedIndex != 0);
                }
            }
            if (consolePath && strlen(consolePath) > 0 && gBottomPanel != nil) {
                NSString* path = [NSString stringWithUTF8String:consolePath];
                NSURL* url = [NSURL fileURLWithPath:path];
                if (url != nil) {
                    // Create separate config for console WebView to ensure scrollbars are visible
                    WKWebViewConfiguration* consoleConfig = [[WKWebViewConfiguration alloc] init];
                    consoleConfig.processPool = config.processPool;
                    // Ensure userContentController exists
                    if (!consoleConfig.userContentController) {
                        consoleConfig.userContentController = [[WKUserContentController alloc] init];
                    }
                    // Inject CSS to force scrollbar visibility
                    NSString* scrollbarCSS = @"var style = document.createElement('style'); style.textContent = '.console-output { overflow-y: scroll !important; }'; document.head.appendChild(style);";
                    WKUserScript* scrollbarScript = [[WKUserScript alloc] initWithSource:scrollbarCSS injectionTime:WKUserScriptInjectionTimeAtDocumentEnd forMainFrameOnly:YES];
                    [consoleConfig.userContentController addUserScript:scrollbarScript];
                    
                    gBottomConsoleWebView = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, centerWidth, bottomContentH) configuration:consoleConfig];
                    gBottomConsoleWebView.wantsLayer = YES;
                    gBottomConsoleWebView.allowsBackForwardNavigationGestures = NO;
                    [gBottomConsoleWebView loadFileURL:url allowingReadAccessToURL:url.URLByDeletingLastPathComponent];
                    [gBottomPanel addSubview:gBottomConsoleWebView];
                    gBottomConsoleWebView.hidden = (gBottomTabSelectedIndex != 1);
                }
            }
            updateNativeUILayout(w, h);
        }
    }

    void setLayerFrameFromNative(void* layerPtr, float x, float y, float w, float h) {
        if (!layerPtr) return;
        [(__bridge CALayer*)layerPtr setFrame:CGRectMake(x, y, w, h)];
    }

    void setLayerHiddenFromNative(void* layerPtr, bool hidden) {
        if (!layerPtr) return;
        [(__bridge CALayer*)layerPtr setHidden:hidden ? YES : NO];
    }

    // ESC key handling functions accessible from Objective-C
    BOOL IsIn3DFullscreenMode(void) {
        return g3DFullscreen;
    }

    void Exit3DFullscreenMode(void) {
        exit3DFullscreen();
    }

    void getLayout(float* leftW, float* rightW, float* bottomH) {
        std::lock_guard<std::mutex> lock(gLayoutMutex);
        if (leftW) *leftW = gLeftPanelWidth;
        if (rightW) *rightW = gRightPanelWidth;
        if (bottomH) *bottomH = gBottomPanelHeight;
    }

    int getBottomTabIndex() {
        return gBottomTabSelectedIndex;
    }

    void executeJavaScriptInConsole(const char* script) {
        @autoreleasepool {
            if (gBottomConsoleWebView != nil && script != nil) {
                NSString* scriptStr = [NSString stringWithUTF8String:script];
                if (scriptStr != nil) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        [gBottomConsoleWebView evaluateJavaScript:scriptStr completionHandler:^(id result, NSError* error) {
                            if (error != nil) {
                                NSLog(@"Error executing JavaScript in console: %@", error);
                            }
                        }];
                    });
                }
            }
        }
    }

    void executeJavaScriptInResources(const char* script) {
        @autoreleasepool {
            if (gBottomResourcesWebView != nil && script != nil) {
                NSString* scriptStr = [NSString stringWithUTF8String:script];
                if (scriptStr != nil) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        [gBottomResourcesWebView evaluateJavaScript:scriptStr completionHandler:^(id result, NSError* error) {
                            if (error != nil) {
                                NSLog(@"Error executing JavaScript in resources: %@", error);
                            }
                        }];
                    });
                }
            }
        }
    }

    void executeJavaScriptInLeft(const char* script) {
        @autoreleasepool {
            if (gLeftWebView != nil && script != nil) {
                NSString* scriptStr = [NSString stringWithUTF8String:script];
                if (scriptStr != nil) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        [gLeftWebView evaluateJavaScript:scriptStr completionHandler:^(id result, NSError* error) {
                            if (error != nil) {
                                NSLog(@"Error executing JavaScript in left panel: %@", error);
                            }
                        }];
                    });
                }
            }
        }
    }

    void openFileWithSystemDefaultApp(const char* filePath) {
        @autoreleasepool {
            if (filePath == nil) {
                NSLog(@"ERROR: openFileWithSystemDefaultApp called with nil filePath");
                return;
            }
            NSString* pathStr = [NSString stringWithUTF8String:filePath];
            if (pathStr == nil || [pathStr length] == 0) {
                NSLog(@"ERROR: openFileWithSystemDefaultApp: invalid file path");
                return;
            }
            
            // Check if file exists
            NSFileManager* fileManager = [NSFileManager defaultManager];
            BOOL isDirectory = NO;
            BOOL exists = [fileManager fileExistsAtPath:pathStr isDirectory:&isDirectory];
            
            if (!exists) {
                NSLog(@"ERROR: openFileWithSystemDefaultApp: file does not exist: %@", pathStr);
                return;
            }
            
            if (isDirectory) {
                NSLog(@"INFO: openFileWithSystemDefaultApp: path is a directory, opening in Finder: %@", pathStr);
                // Open directory in Finder
                [[NSWorkspace sharedWorkspace] openFile:pathStr];
            } else {
                NSLog(@"INFO: openFileWithSystemDefaultApp: opening file with system default app: %@", pathStr);
                // Open file with system default application
                NSURL* fileURL = [NSURL fileURLWithPath:pathStr];
                if (fileURL != nil) {
                    [[NSWorkspace sharedWorkspace] openURL:fileURL];
                } else {
                    NSLog(@"ERROR: openFileWithSystemDefaultApp: failed to create file URL from path: %@", pathStr);
                }
            }
        }
    }

    void openFileWithSystem(const char* filePath) {
        @autoreleasepool {
            if (filePath == nil) {
                NSLog(@"ERROR: openFileWithSystem called with NULL filePath");
                return;
            }
            NSString* pathStr = [NSString stringWithUTF8String:filePath];
            if (pathStr == nil) {
                NSLog(@"ERROR: Failed to convert filePath to NSString");
                return;
            }
            
            // Check if file exists
            NSFileManager* fileManager = [NSFileManager defaultManager];
            BOOL isDirectory = NO;
            BOOL exists = [fileManager fileExistsAtPath:pathStr isDirectory:&isDirectory];
            
            if (!exists) {
                NSLog(@"ERROR: File does not exist: %@", pathStr);
                return;
            }
            
            if (isDirectory) {
                NSLog(@"INFO: Path is a directory, opening in Finder: %@", pathStr);
                // Open directory in Finder
                [[NSWorkspace sharedWorkspace] openFile:pathStr];
            } else {
                NSLog(@"INFO: Opening file with system default application: %@", pathStr);
                // Open file with system default application
                NSURL* fileURL = [NSURL fileURLWithPath:pathStr];
                if (fileURL != nil) {
                    [[NSWorkspace sharedWorkspace] openURL:fileURL];
                } else {
                    NSLog(@"ERROR: Failed to create NSURL from path: %@", pathStr);
                }
            }
        }
    }
}

// Unity input handler implementation
@implementation UnityInputHandler

- (id)init {
    self = [super init];
    if (self) {
        _hasLastPoint = NO;
        _lastUnityPoint = NSMakePoint(-1, -1);
        _hasLastWindowPoint = NO;
        _lastWindowPoint = NSMakePoint(-1, -1);
    }
    return self;
}

- (void)sendToUnity:(NSString*)message {
    // Send input event to Electron main process via callback
    // Electron main process will forward it to Unity via TCP socket
    NSLog(@"Native: sendToUnity called with message: %@", message);
    const char* jsonMessage = [message UTF8String];
    if (jsonMessage) {
        NativeUINotifyInputEvent(jsonMessage);
        NSLog(@"Native: Called NativeUINotifyInputEvent");
    } else {
        NSLog(@"Native: ERROR - Failed to convert message to UTF8");
    }
}

- (void)keyDown:(NSEvent *)event {
    // CRITICAL: Check if event is valid before accessing properties
    if (event == nil) {
        NSLog(@"Native: WARNING - keyDown received nil event");
        return;
    }
    
    // CRITICAL: Verify event type
    if ([event type] != NSEventTypeKeyDown) {
        NSLog(@"Native: WARNING - keyDown received non-keyDown event type: %lu", (unsigned long)[event type]);
        return;
    }
    
    // CRITICAL: Safely access keyCode with exception handling
    unsigned short keyCode = 0;
    @try {
        keyCode = [event keyCode];
    } @catch (NSException* exception) {
        NSLog(@"Native: ERROR - Exception accessing keyCode: %@", exception);
        return;
    }
    
    // Skip ESC key (keyCode 53) - it's handled by fullscreen monitor
    if (keyCode == 53) {
        // ESC key is handled by fullscreen monitor, don't process here
        return;
    }
    
    // Send key down event to Unity via TCP
    NSString* keyString = [event characters];
    NSLog(@"Native: keyDown event - keyCode:%d, characters:%@", keyCode, keyString);
    if (keyString != nil && [keyString length] > 0) {
        unichar keyChar = [keyString characterAtIndex:0];
        // Convert to Unity key code format
        NSString* unityKeyCode = [self convertMacKeyCodeToUnity:keyCode];
        if (unityKeyCode) {
            NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"keydown\",\"key\":\"%C\",\"code\":\"%@\",\"timestamp\":%llu}", keyChar, unityKeyCode, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
            NSLog(@"Native: Sending keyDown to Unity: %@", jsonMessage);
            [self sendToUnity:jsonMessage];
        } else {
            NSLog(@"Native: No Unity key code mapping for keyCode:%d", keyCode);
        }
    } else {
        // Some keys (like function keys) may have empty keyString but valid keyCode
        // Try to convert keyCode anyway
        NSString* unityKeyCode = [self convertMacKeyCodeToUnity:keyCode];
        if (unityKeyCode) {
            NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"keydown\",\"code\":\"%@\",\"timestamp\":%llu}", unityKeyCode, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
            NSLog(@"Native: Sending keyDown to Unity (no character): %@", jsonMessage);
            [self sendToUnity:jsonMessage];
        } else {
            NSLog(@"Native: Empty keyString and no Unity key code mapping for keyCode:%d", keyCode);
        }
    }
}

- (void)keyUp:(NSEvent *)event {
    // CRITICAL: Check if event is valid before accessing properties
    if (event == nil) {
        NSLog(@"Native: WARNING - keyUp received nil event");
        return;
    }
    
    // CRITICAL: Verify event type
    if ([event type] != NSEventTypeKeyUp) {
        NSLog(@"Native: WARNING - keyUp received non-keyUp event type: %lu", (unsigned long)[event type]);
        return;
    }
    
    // CRITICAL: Safely access keyCode with exception handling
    unsigned short keyCode = 0;
    @try {
        keyCode = [event keyCode];
    } @catch (NSException* exception) {
        NSLog(@"Native: ERROR - Exception accessing keyCode: %@", exception);
        return;
    }
    
    // Skip ESC key (keyCode 53) - it's handled by fullscreen monitor
    if (keyCode == 53) {
        // ESC key is handled by fullscreen monitor, don't process here
        return;
    }
    
    // Send key up event to Unity via TCP
    NSString* keyString = [event characters];
    if (keyString != nil && [keyString length] > 0) {
        unichar keyChar = [keyString characterAtIndex:0];
        NSString* unityKeyCode = [self convertMacKeyCodeToUnity:keyCode];
        if (unityKeyCode) {
            NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"keyup\",\"key\":\"%C\",\"code\":\"%@\",\"timestamp\":%llu}", keyChar, unityKeyCode, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
            [self sendToUnity:jsonMessage];
        }
    } else {
        // Some keys may have empty keyString but valid keyCode
        NSString* unityKeyCode = [self convertMacKeyCodeToUnity:keyCode];
        if (unityKeyCode) {
            NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"keyup\",\"code\":\"%@\",\"timestamp\":%llu}", unityKeyCode, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
            [self sendToUnity:jsonMessage];
        }
    }
}

// Convert window coordinates to Unity coordinates
- (NSPoint)convertWindowPointToUnityCoordinates:(NSPoint)windowPoint {
    NSLog(@"convertWindowPointToUnityCoordinates: windowPoint=(%.2f, %.2f)", windowPoint.x, windowPoint.y);
    
    if (!gUnityRenderingArea || !gNativeWindow) {
        NSLog(@"ERROR: gUnityRenderingArea=%@, gNativeWindow=%@", gUnityRenderingArea, gNativeWindow);
        return NSMakePoint(0, 0);
    }
    
    if (!gCenterView) {
        NSLog(@"ERROR: gCenterView is nil");
        return NSMakePoint(0, 0);
    }
    
    // Get Unity rendering area bounds in window coordinates
    NSView* contentView = gNativeWindow.contentView;
    if (!contentView) {
        NSLog(@"ERROR: contentView is nil");
        return NSMakePoint(0, 0);
    }
    
    NSRect unityAreaFrame = [contentView convertRect:gUnityRenderingArea.bounds fromView:gUnityRenderingArea];
    NSRect centerViewFrame = [contentView convertRect:gCenterView.bounds fromView:gCenterView];
    unityAreaFrame.origin.x += centerViewFrame.origin.x;
    unityAreaFrame.origin.y += centerViewFrame.origin.y;
    
    NSLog(@"convertWindowPointToUnityCoordinates: unityAreaFrame=(%.2f, %.2f, %.2f, %.2f), centerViewFrame=(%.2f, %.2f, %.2f, %.2f)",
          unityAreaFrame.origin.x, unityAreaFrame.origin.y, unityAreaFrame.size.width, unityAreaFrame.size.height,
          centerViewFrame.origin.x, centerViewFrame.origin.y, centerViewFrame.size.width, centerViewFrame.size.height);
    
    // Check if Unity dimensions are known
    if (gUnityDimensionsKnown && gUnityRenderWidth > 0 && gUnityRenderHeight > 0) {
        // Calculate scale to fit Unity aspect ratio
        NSSize containerSize = unityAreaFrame.size;
        CGFloat scaleX = containerSize.width / (CGFloat)gUnityRenderWidth;
        CGFloat scaleY = containerSize.height / (CGFloat)gUnityRenderHeight;
        CGFloat scale = MIN(scaleX, scaleY); // Keep aspect ratio
        
        NSSize scaledSize = NSMakeSize((CGFloat)gUnityRenderWidth * scale, (CGFloat)gUnityRenderHeight * scale);
        NSPoint offset = NSMakePoint(
            (containerSize.width - scaledSize.width) / 2.0,
            (containerSize.height - scaledSize.height) / 2.0
        );
        
        // Calculate position relative to Unity rendering area
        NSPoint relativePoint = NSMakePoint(
            windowPoint.x - unityAreaFrame.origin.x - offset.x,
            windowPoint.y - unityAreaFrame.origin.y - offset.y
        );
        
        // Convert to Unity coordinates (scale and flip Y)
        CGFloat unityX = relativePoint.x / scale;
        CGFloat unityY = ((CGFloat)gUnityRenderHeight - (relativePoint.y / scale));
        
        // Clamp to Unity bounds
        unityX = MAX(0, MIN(unityX, (CGFloat)gUnityRenderWidth));
        unityY = MAX(0, MIN(unityY, (CGFloat)gUnityRenderHeight));
        
        NSLog(@"convertWindowPointToUnityCoordinates: Unity dimensions=%ux%u, scale=%.3f, offset=(%.2f, %.2f), relativePoint=(%.2f, %.2f), unityPoint=(%.2f, %.2f)",
              gUnityRenderWidth, gUnityRenderHeight, scale, offset.x, offset.y, relativePoint.x, relativePoint.y, unityX, unityY);
        
        return NSMakePoint(unityX, unityY);
    } else {
        // Fallback: use relative coordinates within Unity rendering area
        // This happens when Unity dimensions are not yet known
        NSLog(@"WARNING: Unity dimensions not known yet - using fallback mode");
        NSLog(@"   - gUnityDimensionsKnown=%d, gUnityRenderWidth=%u, gUnityRenderHeight=%u", 
              gUnityDimensionsKnown, gUnityRenderWidth, gUnityRenderHeight);
        
        NSPoint relativePoint = NSMakePoint(
            windowPoint.x - unityAreaFrame.origin.x,
            windowPoint.y - unityAreaFrame.origin.y
        );
        
        // Flip Y coordinate (macOS uses bottom-left origin, Unity uses top-left)
        CGFloat unityY = unityAreaFrame.size.height - relativePoint.y;
        
        // Clamp to Unity rendering area bounds
        CGFloat unityX = MAX(0, MIN(relativePoint.x, unityAreaFrame.size.width));
        unityY = MAX(0, MIN(unityY, unityAreaFrame.size.height));
        
        NSLog(@"convertWindowPointToUnityCoordinates: Fallback mode - relativePoint=(%.2f, %.2f), unityPoint=(%.2f, %.2f)",
              relativePoint.x, relativePoint.y, unityX, unityY);
        
        return NSMakePoint(unityX, unityY);
    }
}

- (void)mouseDown:(NSEvent *)event {
    // Send mouse down event to Unity via TCP
    NSInteger button = [event buttonNumber]; // 0=left, 1=right, 2=middle, etc.
    NSPoint windowPoint = [event locationInWindow];
    NSPoint unityPoint = [self convertWindowPointToUnityCoordinates:windowPoint];
    
    // Reset last window point for delta calculation in mouseDragged
    _lastWindowPoint = windowPoint;
    _hasLastWindowPoint = YES;

    NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"mousedown\",\"button\":%ld,\"x\":%.2f,\"y\":%.2f,\"timestamp\":%llu}", (long)button, unityPoint.x, unityPoint.y, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
    NSLog(@"Native: mouseDown event - button:%ld, window:(%.0f,%.0f) -> Unity:(%.2f,%.2f)", (long)button, windowPoint.x, windowPoint.y, unityPoint.x, unityPoint.y);
    [self sendToUnity:jsonMessage];
}

- (void)mouseUp:(NSEvent *)event {
    // Send mouse up event to Unity via TCP
    NSInteger button = [event buttonNumber];
    NSPoint windowPoint = [event locationInWindow];
    NSPoint unityPoint = [self convertWindowPointToUnityCoordinates:windowPoint];

    NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"mouseup\",\"button\":%ld,\"x\":%.2f,\"y\":%.2f,\"timestamp\":%llu}", (long)button, unityPoint.x, unityPoint.y, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
    NSLog(@"Native: mouseUp event - button:%ld, window:(%.0f,%.0f) -> Unity:(%.2f,%.2f)", (long)button, windowPoint.x, windowPoint.y, unityPoint.x, unityPoint.y);
    [self sendToUnity:jsonMessage];
}

- (void)rightMouseDown:(NSEvent *)event {
    // Send right mouse down event to Unity via TCP
    NSPoint windowPoint = [event locationInWindow];
    NSPoint unityPoint = [self convertWindowPointToUnityCoordinates:windowPoint];
    
    // Reset last window point for delta calculation in mouseDragged
    _lastWindowPoint = windowPoint;
    _hasLastWindowPoint = YES;

    NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"mousedown\",\"button\":1,\"x\":%.2f,\"y\":%.2f,\"timestamp\":%llu}", unityPoint.x, unityPoint.y, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
    NSLog(@"Native: rightMouseDown event - window:(%.0f,%.0f) -> Unity:(%.2f,%.2f)", windowPoint.x, windowPoint.y, unityPoint.x, unityPoint.y);
    [self sendToUnity:jsonMessage];
}

- (void)rightMouseUp:(NSEvent *)event {
    // Send right mouse up event to Unity via TCP
    NSPoint windowPoint = [event locationInWindow];
    NSPoint unityPoint = [self convertWindowPointToUnityCoordinates:windowPoint];

    NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"mouseup\",\"button\":1,\"x\":%.2f,\"y\":%.2f,\"timestamp\":%llu}", unityPoint.x, unityPoint.y, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
    NSLog(@"Native: rightMouseUp event - window:(%.0f,%.0f) -> Unity:(%.2f,%.2f)", windowPoint.x, windowPoint.y, unityPoint.x, unityPoint.y);
    [self sendToUnity:jsonMessage];
}

- (void)otherMouseDown:(NSEvent *)event {
    // Send middle mouse down event to Unity via TCP
    NSPoint windowPoint = [event locationInWindow];
    NSPoint unityPoint = [self convertWindowPointToUnityCoordinates:windowPoint];

    NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"mousedown\",\"button\":2,\"x\":%.2f,\"y\":%.2f,\"timestamp\":%llu}", unityPoint.x, unityPoint.y, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
    NSLog(@"Native: otherMouseDown event - window:(%.0f,%.0f) -> Unity:(%.2f,%.2f)", windowPoint.x, windowPoint.y, unityPoint.x, unityPoint.y);
    [self sendToUnity:jsonMessage];
}

- (void)otherMouseUp:(NSEvent *)event {
    // Send middle mouse up event to Unity via TCP
    NSPoint windowPoint = [event locationInWindow];
    NSPoint unityPoint = [self convertWindowPointToUnityCoordinates:windowPoint];

    NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"mouseup\",\"button\":2,\"x\":%.2f,\"y\":%.2f,\"timestamp\":%llu}", unityPoint.x, unityPoint.y, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
    NSLog(@"Native: otherMouseUp event - window:(%.0f,%.0f) -> Unity:(%.2f,%.2f)", windowPoint.x, windowPoint.y, unityPoint.x, unityPoint.y);
    [self sendToUnity:jsonMessage];
}

- (void)mouseDragged:(NSEvent *)event {
    // Send mouse drag event to Unity via TCP
    NSLog(@"UnityInputHandler: mouseDragged called - button:%ld", (long)[event buttonNumber]);
    NSPoint windowPoint = [event locationInWindow];
    
    // Calculate delta in window coordinates first (before coordinate conversion)
    // This ensures we get accurate movement delta even if coordinates are clamped
    CGFloat deltaX = 0;
    CGFloat deltaY = 0;
    if (_hasLastWindowPoint) {
        deltaX = windowPoint.x - _lastWindowPoint.x;
        deltaY = windowPoint.y - _lastWindowPoint.y;
    }
    _lastWindowPoint = windowPoint;
    _hasLastWindowPoint = YES;
    
    // Convert to Unity coordinates for position
    NSPoint unityPoint = [self convertWindowPointToUnityCoordinates:windowPoint];
    
    // Convert delta to Unity coordinate space
    // We need to account for the scale factor used in coordinate conversion
    if (gUnityDimensionsKnown && gUnityRenderWidth > 0 && gUnityRenderHeight > 0) {
        NSView* contentView = gNativeWindow.contentView;
        NSRect unityAreaFrame = [contentView convertRect:gUnityRenderingArea.bounds fromView:gUnityRenderingArea];
        NSRect centerViewFrame = [contentView convertRect:gCenterView.bounds fromView:gCenterView];
        unityAreaFrame.origin.x += centerViewFrame.origin.x;
        unityAreaFrame.origin.y += centerViewFrame.origin.y;
        
        NSSize containerSize = unityAreaFrame.size;
        CGFloat scaleX = containerSize.width / (CGFloat)gUnityRenderWidth;
        CGFloat scaleY = containerSize.height / (CGFloat)gUnityRenderHeight;
        CGFloat scale = MIN(scaleX, scaleY);
        
        // Convert window delta to Unity delta
        CGFloat unityDeltaX = deltaX / scale;
        CGFloat unityDeltaY = -deltaY / scale; // Flip Y axis (macOS bottom-left to Unity top-left)
        
        NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"mousemove\",\"x\":%.2f,\"y\":%.2f,\"deltaX\":%.2f,\"deltaY\":%.2f,\"timestamp\":%llu}", unityPoint.x, unityPoint.y, unityDeltaX, unityDeltaY, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
        NSLog(@"Native: mouseDragged event - window:(%.0f,%.0f) delta:(%.2f,%.2f) -> Unity:(%.2f,%.2f) delta:(%.2f,%.2f)", windowPoint.x, windowPoint.y, deltaX, deltaY, unityPoint.x, unityPoint.y, unityDeltaX, unityDeltaY);
        [self sendToUnity:jsonMessage];
    } else {
        // Fallback: use window delta directly (will be less accurate)
        CGFloat unityDeltaY = -deltaY; // Flip Y axis
        NSString* jsonMessage = [NSString stringWithFormat:@"{\"type\":\"mousemove\",\"x\":%.2f,\"y\":%.2f,\"deltaX\":%.2f,\"deltaY\":%.2f,\"timestamp\":%llu}", unityPoint.x, unityPoint.y, deltaX, unityDeltaY, (unsigned long long)([[NSDate date] timeIntervalSince1970] * 1000)];
        NSLog(@"Native: mouseDragged event (fallback) - window:(%.0f,%.0f) delta:(%.2f,%.2f) -> Unity:(%.2f,%.2f) delta:(%.2f,%.2f)", windowPoint.x, windowPoint.y, deltaX, deltaY, unityPoint.x, unityPoint.y, deltaX, unityDeltaY);
        [self sendToUnity:jsonMessage];
    }
}

- (void)mouseMoved:(NSEvent *)event {
    // Don't send mouseMoved events - Unity only needs mouseDragged (when button is pressed)
    // This prevents spam and ensures we only send meaningful movement events
    return;
}

- (NSString*)convertMacKeyCodeToUnity:(unsigned short)keyCode {
    // Convert macOS key codes to Unity/Web key codes
    switch (keyCode) {
        case 0: return @"KeyA";
        case 1: return @"KeyS";
        case 2: return @"KeyD";
        case 6: return @"KeyZ";
        case 7: return @"KeyX";
        case 8: return @"KeyC";
        case 11: return @"KeyB";
        case 12: return @"KeyQ";
        case 13: return @"KeyW";
        case 14: return @"KeyE";
        case 15: return @"KeyR";
        case 16: return @"KeyY";
        case 17: return @"KeyT";
        case 31: return @"KeyO";
        case 32: return @"KeyU";
        case 34: return @"KeyI";
        case 35: return @"KeyP";
        case 36: return @"Return"; // Enter
        case 37: return @"KeyL";
        case 38: return @"KeyJ";
        case 40: return @"KeyK";
        case 41: return @"Semicolon";
        case 42: return @"Quote";
        case 43: return @"Comma";
        case 44: return @"Slash";
        case 45: return @"KeyN";
        case 46: return @"KeyM";
        case 47: return @"Period";
        case 48: return @"Space";
        case 49: return @"Backquote";
        case 50: return @"ShiftLeft";
        case 56: return @"ShiftRight";
        case 122: return @"F1";
        case 120: return @"F2";
        case 99: return @"F3";
        case 118: return @"F4";
        case 96: return @"F5";
        case 97: return @"F6";
        case 98: return @"F7";
        case 100: return @"F8";
        case 101: return @"F9";
        case 109: return @"F10";
        case 103: return @"F11";
        case 111: return @"F12";
        default: return nil;
    }
}


@end
