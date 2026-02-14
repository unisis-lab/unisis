#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <QuartzCore/QuartzCore.h>
#include <mutex>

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
static NSView* gRightPanel = nil;
static NSView* gCenterView = nil;
static NSView* gTitleBar = nil;
static NSView* gBottomPanel = nil; // Bottom panel for custom content
static CALayer* gUnityLayer = nil;

// Left panel - Scene Hierarchy
static NSOutlineView* gSceneHierarchyView = nil;
static NSScrollView* gLeftScrollView = nil;

// Right panel - Inspector (WKWebView as subview, follows panel layout)
static WKWebView* gRightWebView = nil;
// Left panel - Optional WKWebView to replace native outline (keep outline for now, only use WKWebView for right/bottom)
static WKWebView* gLeftWebView = nil;
// Bottom panel - Resources / Console two WKWebViews, shown/hidden by tabs
static WKWebView* gBottomResourcesWebView = nil;
static WKWebView* gBottomConsoleWebView = nil;

// Unity rendering area (for easy identification)
static NSView* gUnityRenderingArea = nil;
static NSView* gCenterHeader = nil;  // "Unity View" header bar, Y fixed to center top
// During drag, use screenshot overlay to cover 3D, overlay auto-resizes with parent view, smooth without delay
static NSImageView* gDragOverlayView = nil;
static BOOL gDragInProgress = NO;
static uint32_t gCapturedImageWidth = 0;
static uint32_t gCapturedImageHeight = 0;

// Unity render resolution, used to maintain 3D layer aspect ratio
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

// Splitters: Draggable to adjust left/right/top/bottom proportions
const float kSplitterWidth = 5.0f;
const float kMinLeftPanelWidth = 100.0f;
const float kMinRightPanelWidth = 100.0f;
const float kMinBottomPanelHeight = 80.0f;
const float kMinCenterWidth = 150.0f;
const float kMinCenterHeight = 80.0f;

static float gLeftPanelWidth = 250.0f;
static float gRightPanelWidth = 300.0f;
static float gBottomPanelHeight = 200.0f;
static std::mutex gLayoutMutex;  // Lock when reading/writing layout across threads (Cocoa main thread writes, Node polls reads)
static NSView* gLeftSplitter = nil;   // Left|Center vertical
static NSView* gRightSplitter = nil; // Center|Right vertical
static NSView* gBottomSplitter = nil;// Center|Bottom horizontal

extern void NativeUINotifyLayoutChanged(void);
extern void NativeUIDragStarted(void);
extern void NativeUIDragEnded(void);
extern "C" void updateNativeUILayout(float width, float height);
extern "C" void getCenterViewBounds(float* x, float* y, float* width, float* height);
extern "C" void setPanelContentURLs(const char* leftPath, const char* rightPath, const char* resourcesPath, const char* consolePath);
extern "C" void setUnityRenderDimensions(uint32_t width, uint32_t height);
extern "C" void* getIOSurfacePixelData(uint32_t* outWidth, uint32_t* outHeight, uint32_t* outBytesPerRow);
extern "C" void unlockIOSurface(void);

// 3D fullscreen: Click play button to make surface fill entire window; press ESC to exit fullscreen
static BOOL g3DFullscreen = NO;
static id gEscMonitor = nil; // NSEvent local monitor, listens for ESC in fullscreen

static void exit3DFullscreen(void) {
    if (gNativeWindow == nil) return;
    g3DFullscreen = NO;
    if (gEscMonitor != nil) {
        [NSEvent removeMonitor:gEscMonitor];
        gEscMonitor = nil;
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

        // Listen for ESC key to exit fullscreen
        gEscMonitor = [NSEvent addLocalMonitorForEventsMatchingMask:NSEventTypeKeyDown handler:^NSEvent*(NSEvent* event) {
            if ([event keyCode] == 53) { // ESC
                dispatch_async(dispatch_get_main_queue(), ^{
                    if (g3DFullscreen) exit3DFullscreen();
                });
                return nil; // Consume event
            }
            return event;
        }];
    } else {
        exit3DFullscreen();
    }
}
@end
static PlayButtonHandler* gPlayButtonHandler = nil;

typedef NS_ENUM(NSInteger, SplitterType) {
    SplitterTypeLeftRight,   // Left|Center, drag changes gLeftPanelWidth
    SplitterTypeRightLeft,   // Center|Right, drag changes gRightPanelWidth
    SplitterTypeVertical     // Center|Bottom, drag changes gBottomPanelHeight
};

@interface SplitterView : NSView
@property (assign) SplitterType splitterType;
@property (assign) CGFloat dragStartValue;  // Width or height when drag started
@property (assign) NSPoint dragStartPoint;
@end

@implementation SplitterView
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
    _dragStartPoint = inContent;
    if (self.splitterType == SplitterTypeLeftRight) _dragStartValue = gLeftPanelWidth;
    else if (self.splitterType == SplitterTypeRightLeft) _dragStartValue = gRightPanelWidth;
    else _dragStartValue = gBottomPanelHeight;
    if (gCenterView != nil && gUnityRenderingArea != nil) {
        gDragInProgress = YES;
        // Get pixel data directly from IOSurface to create screenshot, avoid wrong capture area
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
            // IOSurface is BGRA format (can be seen from debug output R=2, G=1, B=0, A=3)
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
                    // Vertically flip image (IOSurface is upside down by default)
                    [img lockFocus];
                    NSAffineTransform* transform = [NSAffineTransform transform];
                    [transform translateXBy:0 yBy:height];
                    [transform scaleXBy:1 yBy:-1];
                    [transform concat];
                    NSRect imageRect = NSMakeRect(0, 0, width, height);
                    [img drawInRect:imageRect fromRect:imageRect operation:NSCompositingOperationCopy fraction:1.0];
                    [img unlockFocus];

                    // Maintain aspect ratio display: calculate scale to ensure image fully shows in container
                    NSSize imageSize = img.size;  // Image size after flipping
                    NSSize viewSize = gUnityRenderingArea.frame.size;

                    CGFloat scaleX = viewSize.width / imageSize.width;
                    CGFloat scaleY = viewSize.height / imageSize.height;
                    CGFloat scale = MIN(scaleX, scaleY); // Take minimum value to ensure full fit

                    NSSize scaledSize = NSMakeSize(imageSize.width * scale, imageSize.height * scale);
                    NSPoint origin = NSMakePoint(
                        (viewSize.width - scaledSize.width) / 2.0,
                        (viewSize.height - scaledSize.height) / 2.0
                    );

                    // Create centered overlay view
                    gDragOverlayView = [[NSImageView alloc] initWithFrame:NSMakeRect(
                        gUnityRenderingArea.frame.origin.x + origin.x,
                        gUnityRenderingArea.frame.origin.y + origin.y,
                        scaledSize.width,
                        scaledSize.height
                    )];

                    // Create proportionally scaled image
                    NSImage* scaledImg = [[NSImage alloc] initWithSize:scaledSize];
                    [scaledImg lockFocus];
                    [img drawInRect:NSMakeRect(0, 0, scaledSize.width, scaledSize.height)
                           fromRect:NSMakeRect(0, 0, imageSize.width, imageSize.height)
                          operation:NSCompositingOperationCopy
                           fraction:1.0];
                    [scaledImg unlockFocus];

                    gDragOverlayView.image = scaledImg;
                    gDragOverlayView.imageScaling = NSImageScaleNone; // No scaling, use our calculated size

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
            
            // Bottom panel: Only center column (starts from right of left splitter)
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
            gUnityRenderingArea = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, centerWidth, panelHeight - 30)];
            gUnityRenderingArea.wantsLayer = YES;
            gUnityRenderingArea.layer.backgroundColor = [[NSColor colorWithRed:0.12 green:0.12 blue:0.12 alpha:1.0] CGColor]; // Dark background
            [gCenterView addSubview:gUnityRenderingArea];
            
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
            
            // Splitters (placed at top level to receive mouse events)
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
        // In 3D fullscreen: return entire contentView area, surface fills window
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
            // In 3D fullscreen: only update center/Unity to full window size, keep filled when window resizes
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
                    // Recalculate overlay frame and image during drag, maintain aspect ratio
                    NSSize originalImageSize = NSMakeSize(gCapturedImageWidth, gCapturedImageHeight); // Original IOSurface size
                    NSSize viewSize = gUnityRenderingArea.frame.size;

                    CGFloat scaleX = viewSize.width / originalImageSize.width;
                    CGFloat scaleY = viewSize.height / originalImageSize.height;
                    CGFloat scale = MIN(scaleX, scaleY);

                    NSSize scaledSize = NSMakeSize(originalImageSize.width * scale, originalImageSize.height * scale);
                    NSPoint origin = NSMakePoint(
                        (viewSize.width - scaledSize.width) / 2.0,
                        (viewSize.height - scaledSize.height) / 2.0
                    );

                    // Recreate proportionally scaled image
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
                    gLeftWebView = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, gLeftPanelWidth, leftContentHeight) configuration:config];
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
                    gBottomResourcesWebView = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, centerWidth, bottomContentH) configuration:config];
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
                    gBottomConsoleWebView = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, centerWidth, bottomContentH) configuration:config];
                    gBottomConsoleWebView.wantsLayer = YES;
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

    void getLayout(float* leftW, float* rightW, float* bottomH) {
        std::lock_guard<std::mutex> lock(gLayoutMutex);
        if (leftW) *leftW = gLeftPanelWidth;
        if (rightW) *rightW = gRightPanelWidth;
        if (bottomH) *bottomH = gBottomPanelHeight;
    }

    int getBottomTabIndex() {
        return gBottomTabSelectedIndex;
    }
}
