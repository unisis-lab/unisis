#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>
#import <QuartzCore/QuartzCore.h>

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

// Right panel - Inspector
// Right panel uses BrowserView for content, no native scroll views needed

// Unity rendering area (for easy identification)
static NSView* gUnityRenderingArea = nil;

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
    NSLog(@"Bottom tab changed to: %ld", (long)selectedSegment);
    
    // Post notification that Electron can listen to
    [[NSNotificationCenter defaultCenter] postNotificationName:@"BottomTabChanged" 
                                                        object:nil 
                                                      userInfo:@{@"index": @(selectedSegment)}];
}
@end

static BottomTabHandler* gBottomTabHandler = nil;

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
            
            // Panel widths
            const float leftPanelWidth = 250;
            const float rightPanelWidth = 300;
            const float centerWidth = width - leftPanelWidth - rightPanelWidth;
            const float bottomPanelHeight = 200; // Height for bottom panel
            const float contentHeight = height - 30; // Exclude title bar
            const float panelHeight = contentHeight - bottomPanelHeight; // Height for left/center/right panels (exclude bottom panel)
            
            // Create bottom panel first (at Y=0, height=200)
            gBottomPanel = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, width, bottomPanelHeight)];
            gBottomPanel.wantsLayer = YES;
            gBottomPanel.layer.backgroundColor = [[NSColor colorWithRed:0.15 green:0.15 blue:0.15 alpha:1.0] CGColor];
            
            // Bottom panel header with Tab control
            NSView* bottomHeader = [[NSView alloc] initWithFrame:NSMakeRect(0, bottomPanelHeight - 30, width, 30)];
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
            
            // Create left panel - Scene Hierarchy (Y starts at bottomPanelHeight, height is panelHeight)
            gLeftPanel = [[NSView alloc] initWithFrame:NSMakeRect(0, bottomPanelHeight, leftPanelWidth, panelHeight)];
            gLeftPanel.wantsLayer = YES;
            // gLeftPanel.layer.backgroundColor = [[NSColor yellowColor] CGColor]; // Yellow background
            
            // Left panel header (at top of left panel, Y = panelHeight - 30 relative to left panel)
            NSView* leftHeader = [[NSView alloc] initWithFrame:NSMakeRect(0, panelHeight - 30, leftPanelWidth, 30)];
            leftHeader.wantsLayer = YES;
            // leftHeader.layer.backgroundColor = [[NSColor yellowColor] CGColor]; // Yellow background
            
            NSTextField* leftHeaderLabel = [[NSTextField alloc] initWithFrame:NSMakeRect(12, 5, leftPanelWidth - 24, 20)];
            leftHeaderLabel.stringValue = @"Scene Hierarchy";
            leftHeaderLabel.font = [NSFont systemFontOfSize:13 weight:NSFontWeightMedium];
            leftHeaderLabel.textColor = [NSColor colorWithRed:0.8 green:0.8 blue:0.8 alpha:1.0];
            leftHeaderLabel.backgroundColor = [NSColor clearColor];
            leftHeaderLabel.bordered = NO;
            leftHeaderLabel.editable = NO;
            leftHeaderLabel.selectable = NO;
            [leftHeader addSubview:leftHeaderLabel];
            [gLeftPanel addSubview:leftHeader];
            
            // Left panel content - Outline view for hierarchy (below header, height = panelHeight - 30)
            gLeftScrollView = [[NSScrollView alloc] initWithFrame:NSMakeRect(0, 0, leftPanelWidth, panelHeight - 30)];
            gLeftScrollView.hasVerticalScroller = YES;
            gLeftScrollView.hasHorizontalScroller = NO;
            gLeftScrollView.autohidesScrollers = YES;
            gLeftScrollView.borderType = NSNoBorder;
            gLeftScrollView.backgroundColor = [NSColor yellowColor]; // Yellow background
            
            // Calculate proper frame for hierarchy view - should fill the scroll view content area
            // Width: leftPanelWidth - 20 (account for scrollbar), Height: panelHeight - 30 (match scroll view height)
            gSceneHierarchyView = [[NSOutlineView alloc] initWithFrame:NSMakeRect(0, 0, leftPanelWidth - 20, panelHeight - 30)];
            gSceneHierarchyView.headerView = nil;
            gSceneHierarchyView.backgroundColor = [NSColor yellowColor]; // Yellow background
            gSceneHierarchyView.selectionHighlightStyle = NSTableViewSelectionHighlightStyleSourceList;
            
            // Add sample data
            NSTableColumn* column = [[NSTableColumn alloc] initWithIdentifier:@"name"];
            column.width = leftPanelWidth - 20;
            [gSceneHierarchyView addTableColumn:column];
            gSceneHierarchyView.outlineTableColumn = column;
            
            // Set data source
            SimpleHierarchyDataSource* dataSource = [[SimpleHierarchyDataSource alloc] init];
            gSceneHierarchyView.dataSource = dataSource;
            
            gLeftScrollView.documentView = gSceneHierarchyView;
            [gLeftPanel addSubview:gLeftScrollView];
            
            [contentView addSubview:gLeftPanel];
            
            // Create center view (for Unity 3D rendering) - Y starts at bottomPanelHeight, height is panelHeight
            gCenterView = [[NSView alloc] initWithFrame:NSMakeRect(leftPanelWidth, bottomPanelHeight, centerWidth, panelHeight)];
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
            gUnityRenderingArea.layer.backgroundColor = [[NSColor colorWithRed:1.0 green:0.84 blue:0.0 alpha:1.0] CGColor]; // Gold background for debugging
            [gCenterView addSubview:gUnityRenderingArea];
            
            // Control buttons
            NSButton* playBtn = [[NSButton alloc] initWithFrame:NSMakeRect(centerWidth - 90, 3, 24, 24)];
            [playBtn setTitle:@"▶"];
            [playBtn setBezelStyle:NSBezelStyleRegularSquare];
            [playBtn setButtonType:NSButtonTypeMomentaryPushIn];
            [centerHeader addSubview:playBtn];
            
            NSButton* pauseBtn = [[NSButton alloc] initWithFrame:NSMakeRect(centerWidth - 60, 3, 24, 24)];
            [pauseBtn setTitle:@"⏸"];
            [pauseBtn setBezelStyle:NSBezelStyleRegularSquare];
            [pauseBtn setButtonType:NSButtonTypeMomentaryPushIn];
            [centerHeader addSubview:pauseBtn];
            
            NSButton* stopBtn = [[NSButton alloc] initWithFrame:NSMakeRect(centerWidth - 30, 3, 24, 24)];
            [stopBtn setTitle:@"⏹"];
            [stopBtn setBezelStyle:NSBezelStyleRegularSquare];
            [stopBtn setButtonType:NSButtonTypeMomentaryPushIn];
            [centerHeader addSubview:stopBtn];
            
            [gCenterView addSubview:centerHeader];
            [contentView addSubview:gCenterView];
            
            // Create right panel - Inspector (Y starts at bottomPanelHeight, height is panelHeight)
            gRightPanel = [[NSView alloc] initWithFrame:NSMakeRect(leftPanelWidth + centerWidth, bottomPanelHeight, rightPanelWidth, panelHeight)];
            gRightPanel.wantsLayer = YES;
            // gRightPanel.layer.backgroundColor = [[NSColor greenColor] CGColor]; // Green background
            
            // Right panel header (at top of right panel, Y = panelHeight - 30 relative to right panel)
            NSView* rightHeader = [[NSView alloc] initWithFrame:NSMakeRect(0, panelHeight - 30, rightPanelWidth, 30)];
            rightHeader.wantsLayer = YES;
            // rightHeader.layer.backgroundColor = [[NSColor greenColor] CGColor]; // Green background
            
            NSTextField* rightHeaderLabel = [[NSTextField alloc] initWithFrame:NSMakeRect(12, 5, rightPanelWidth - 24, 20)];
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
            
            NSLog(@"createNativeUIWindow: Created native UI layout - Left: 250px, Center: %.0fpx, Right: 300px", centerWidth);
            
            return (__bridge_retained void*)gCenterView; // Return center view for Unity layer
        }
    }
    
    // Get center view bounds for Unity layer placement
    // Get center view bounds for Unity layer placement
    // Returns the bounds of gUnityRenderingArea (the actual Unity rendering area, excluding header)
    // CRITICAL: Coordinates are relative to contentView, using NSView coordinate system (bottom=0, top=max)
    void getCenterViewBounds(float* x, float* y, float* width, float* height) {
        if (gUnityRenderingArea != nil && gCenterView != nil) {
            // Get gUnityRenderingArea's frame relative to gCenterView
            NSRect unityAreaFrame = gUnityRenderingArea.frame;
            // Get gCenterView's frame relative to contentView
            NSRect centerViewFrame = gCenterView.frame;
            // Calculate absolute position in contentView coordinates
            // In NSView coordinate system (bottom=0), gUnityRenderingArea.y = 0 (at bottom of gCenterView)
            // So absolute Y = centerViewFrame.origin.y + unityAreaFrame.origin.y = centerViewFrame.origin.y + 0
            if (x) *x = centerViewFrame.origin.x + unityAreaFrame.origin.x;
            if (y) *y = centerViewFrame.origin.y + unityAreaFrame.origin.y; // This is bottomPanelHeight (200px)
            if (width) *width = unityAreaFrame.size.width;
            if (height) *height = unityAreaFrame.size.height;
            
            NSLog(@"getCenterViewBounds: gCenterView frame: (%.0f, %.0f) size %.0fx%.0f", 
                  centerViewFrame.origin.x, centerViewFrame.origin.y, 
                  centerViewFrame.size.width, centerViewFrame.size.height);
            NSLog(@"getCenterViewBounds: gUnityRenderingArea frame (relative to gCenterView): (%.0f, %.0f) size %.0fx%.0f", 
                  unityAreaFrame.origin.x, unityAreaFrame.origin.y, 
                  unityAreaFrame.size.width, unityAreaFrame.size.height);
            NSLog(@"getCenterViewBounds: Returning absolute bounds: (%.0f, %.0f) size %.0fx%.0f", 
                  centerViewFrame.origin.x + unityAreaFrame.origin.x, 
                  centerViewFrame.origin.y + unityAreaFrame.origin.y,
                  unityAreaFrame.size.width, unityAreaFrame.size.height);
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
    
    // Update window layout on resize
    void updateNativeUILayout(float width, float height) {
        @autoreleasepool {
            if (gNativeWindow == nil) return;
            const float leftPanelWidth = 250;
            const float rightPanelWidth = 300;
            const float centerWidth = width - leftPanelWidth - rightPanelWidth;
            const float bottomPanelHeight = 200; // Height for bottom panel
            const float contentHeight = height - 30; // Exclude title bar
            const float panelHeight = contentHeight - bottomPanelHeight; // Height for left/center/right panels
            
            // Update title bar
            if (gTitleBar != nil) {
                gTitleBar.frame = NSMakeRect(0, height - 30, width, 30);
            }
            
            // Update bottom panel
            if (gBottomPanel != nil) {
                gBottomPanel.frame = NSMakeRect(0, 0, width, bottomPanelHeight);
                // Update bottom panel header
                if (gBottomPanel.subviews.count > 0) {
                    NSView* bottomHeader = gBottomPanel.subviews[0];
                    bottomHeader.frame = NSMakeRect(0, bottomPanelHeight - 30, width, 30);
                }
            }
            
            // Update left panel (Y starts at bottomPanelHeight, height is panelHeight)
            if (gLeftPanel != nil) {
                gLeftPanel.frame = NSMakeRect(0, bottomPanelHeight, leftPanelWidth, panelHeight);
                // Update header
                if (gLeftPanel.subviews.count > 0) {
                    NSView* header = gLeftPanel.subviews[0];
                    header.frame = NSMakeRect(0, panelHeight - 30, leftPanelWidth, 30);
                }
                // Update scroll view
                if (gLeftScrollView != nil) {
                    gLeftScrollView.frame = NSMakeRect(0, 0, leftPanelWidth, panelHeight - 30);
                }
                // Update scene hierarchy view frame to match scroll view content area
                if (gSceneHierarchyView != nil) {
                    gSceneHierarchyView.frame = NSMakeRect(0, 0, leftPanelWidth - 20, panelHeight - 30);
                }
            }
            
            // Update center view (Y starts at bottomPanelHeight, height is panelHeight)
            if (gCenterView != nil) {
                gCenterView.frame = NSMakeRect(leftPanelWidth, bottomPanelHeight, centerWidth, panelHeight);
                // Update header (should be first subview)
                if (gCenterView.subviews.count > 0) {
                    NSView* header = gCenterView.subviews[0];
                    header.frame = NSMakeRect(0, panelHeight - 30, centerWidth, 30);
                }
                // Update Unity rendering area
                if (gUnityRenderingArea != nil) {
                    gUnityRenderingArea.frame = NSMakeRect(0, 0, centerWidth, panelHeight - 30);
                }
            }
            
            // Update right panel (Y starts at bottomPanelHeight, height is panelHeight)
            if (gRightPanel != nil) {
                gRightPanel.frame = NSMakeRect(leftPanelWidth + centerWidth, bottomPanelHeight, rightPanelWidth, panelHeight);
                // Update header
                if (gRightPanel.subviews.count > 0) {
                    NSView* header = gRightPanel.subviews[0];
                    header.frame = NSMakeRect(0, panelHeight - 30, rightPanelWidth, 30);
                }
                // Right panel uses BrowserView, no need to update native scroll view
            }
            
            NSLog(@"updateNativeUILayout: Updated layout - Width: %.0f, Height: %.0f, Center: %.0fpx, Bottom: %.0fpx", width, height, centerWidth, bottomPanelHeight);
        }
    }
    
    // Get current bottom tab index (0 = Resources, 1 = Console)
    int getBottomTabIndex() {
        return gBottomTabSelectedIndex;
    }
}
