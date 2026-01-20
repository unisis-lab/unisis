#import <Foundation/Foundation.h>
#import <AppKit/AppKit.h>
#import <UnityFramework/UnityFramework.h>

// Unity Framework 实例
static UnityFramework* gUFW = nil;
static NSView* gUnityView = nil;
static NSView* gParentView = nil;

// 获取 Electron 窗口的 NSView（通过窗口 ID）
extern "C" {
    void* getNSViewFromWindowId(uint32_t windowId) {
        @autoreleasepool {
            // 通过窗口 ID 查找对应的 NSWindow
            // Electron 使用窗口 ID 来标识窗口
            NSArray* windows = [NSApplication sharedApplication].windows;
            for (NSWindow* window in windows) {
                // 尝试通过窗口的 contentView 获取
                // 注意：这需要 Electron 窗口已经创建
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
                NSLog(@"Unity 已经初始化");
                return 1;
            }
            
            // 通过窗口 ID 获取 NSView
            void* viewPtr = getNSViewFromWindowId(windowId);
            if (viewPtr == nil) {
                NSLog(@"错误: 无法通过窗口 ID 获取视图");
                return 0;
            }
            
            NSView* parentView = (__bridge NSView*)viewPtr;
            if (parentView == nil) {
                NSLog(@"错误: 父视图为空");
                return 0;
            }
            
            // 加载 Unity Framework
            NSString* frameworkPathStr = [NSString stringWithUTF8String:frameworkPath];
            NSBundle* bundle = [NSBundle bundleWithPath:frameworkPathStr];
            
            if (bundle == nil) {
                NSLog(@"错误: 无法找到 Unity Framework: %@", frameworkPathStr);
                return 0;
            }
            
            if (![bundle load]) {
                NSLog(@"错误: 无法加载 Unity Framework");
                return 0;
            }
            
            // 获取 Unity Framework 实例
            Class principalClass = [bundle principalClass];
            if (principalClass == nil) {
                NSLog(@"错误: 无法获取 Unity Framework 主类");
                return 0;
            }
            
            UnityFramework* ufw = [principalClass getInstance];
            if (ufw == nil) {
                NSLog(@"错误: 无法获取 Unity Framework 实例");
                return 0;
            }
            
            // 启动 Unity（无窗口模式）
            if (![ufw appLaunch]) {
                NSLog(@"错误: Unity 启动失败");
                return 0;
            }
            
            gUFW = ufw;
            gParentView = parentView;
            
            // 获取 Unity 视图
            gUnityView = [[ufw appController] unityView];
            if (gUnityView == nil) {
                NSLog(@"错误: 无法获取 Unity 视图");
                return 0;
            }
            
            // 设置 Unity 视图的 frame 和 autoresizing
            [gUnityView setFrame:[parentView bounds]];
            [gUnityView setAutoresizingMask:NSViewWidthSizable | NSViewHeightSizable];
            
            // 将 Unity 视图添加到父视图
            [parentView addSubview:gUnityView];
            
            NSLog(@"Unity 初始化成功");
            return 1;
        }
    }
    
    // 发送消息到 Unity
    void sendMessageToUnity(const char* gameObject, const char* method, const char* message) {
        @autoreleasepool {
            if (gUFW == nil) {
                NSLog(@"警告: Unity 未初始化，无法发送消息");
                return;
            }
            
            NSString* go = [NSString stringWithUTF8String:gameObject];
            NSString* func = [NSString stringWithUTF8String:method];
            NSString* msg = [NSString stringWithUTF8String:message];
            
            [gUFW sendMessageToGOWithName:go functionName:func message:msg];
        }
    }
    
    // 退出 Unity
    void quitUnity() {
        @autoreleasepool {
            if (gUFW != nil) {
                // 从父视图移除 Unity 视图
                if (gUnityView != nil && gParentView != nil) {
                    [gUnityView removeFromSuperview];
                }
                
                // 卸载 Unity
                [gUFW unloadApplication];
                gUFW = nil;
                gUnityView = nil;
                gParentView = nil;
                
                NSLog(@"Unity 已退出");
            }
        }
    }
    
    // 检查 Unity 是否已初始化
    int isUnityReady() {
        return (gUFW != nil) ? 1 : 0;
    }
}
