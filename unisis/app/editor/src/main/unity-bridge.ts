import { BrowserWindow } from 'electron';
import * as path from 'path';
import * as fs from 'fs';

// Native Module type definition
interface UnityLoaderNative {
  getNSViewFromWindowId(windowId: number): number | null;
  initUnity(appPath: string, windowId: number): number;
  sendMessageToUnity(gameObject: string, method: string, message: string): void;
  quitUnity(): void;
  isUnityReady(): boolean;
}

/**
 * Unity 桥接层
 * 
 * 负责：
 * 1. 加载 Unity Framework
 * 2. 将 Unity 视图嵌入到 Electron 窗口
 * 3. 处理双向通信
 */
export class UnityBridge {
  private unityInitialized = false;
  private nativeLoader: UnityLoaderNative | null = null;
  private frameworkPath: string = '';

  constructor() {
    this.loadNativeModule();
  }

  /**
   * 加载 Native Module
   */
  private loadNativeModule(): void {
    try {
      // 根据平台加载对应的 Native Module
      if (process.platform === 'darwin') {
        const nativePath = path.join(__dirname, '../../native/darwin/build/Release/unity_loader.node');
        if (fs.existsSync(nativePath)) {
          this.nativeLoader = require(nativePath) as UnityLoaderNative;
          console.log('Native Module 加载成功');
        } else {
          console.warn('Native Module 未找到，请先编译:', nativePath);
          console.warn('运行: cd native/darwin && npm install && node-gyp rebuild');
        }
      } else {
        console.warn('当前平台不支持 Unity 嵌入:', process.platform);
      }
    } catch (error) {
      console.error('加载 Native Module 失败:', error);
    }
  }

  /**
   * 初始化 Unity
   * @param parentWindow Electron 主窗口
   */
  async init(parentWindow: BrowserWindow): Promise<void> {
    if (this.unityInitialized) {
      console.log('Unity 已经初始化');
      return;
    }

    if (!this.nativeLoader) {
      throw new Error('Native Module 未加载，无法初始化 Unity');
    }

    // Find Unity app path (.app bundle)
    const possiblePaths = [
      path.join(__dirname, '../../../unity-libs/macos/exe.app'),
      path.join(__dirname, '../../unity-libs/macos/exe.app'),
      path.join(process.cwd(), 'unity-libs/macos/exe.app'),
    ];

    let appPath = '';
    for (const p of possiblePaths) {
      if (fs.existsSync(p)) {
        appPath = p;
        break;
      }
    }

    if (!appPath) {
      throw new Error('Unity app not found. Please copy exe.app to unity-libs/macos/');
    }

    this.frameworkPath = appPath;
    console.log('Unity app path:', appPath);

    // 获取窗口 ID (macOS)
    // Electron 的 getNativeWindowHandle() 返回 Buffer，包含窗口 ID
    const nativeHandle = parentWindow.getNativeWindowHandle();
    if (!nativeHandle) {
      throw new Error('无法获取窗口句柄');
    }

    // 在 macOS 上，nativeHandle 是一个 Buffer，前 4 字节是窗口 ID
    const windowId = nativeHandle.readUInt32LE(0);
    console.log('窗口 ID:', windowId);

    // Call Native Module to initialize Unity (pass app path and window ID)
    const result = this.nativeLoader.initUnity(appPath, windowId);
    if (result === 1) {
      this.unityInitialized = true;
      console.log('Unity 初始化成功');
    } else {
      throw new Error('Unity 初始化失败');
    }
  }


  /**
   * 向 Unity 发送消息
   */
  sendMessage(gameObject: string, method: string, args: any): void {
    if (!this.unityInitialized || !this.nativeLoader) {
      console.warn('Unity 未初始化，无法发送消息');
      return;
    }

    const message = typeof args === 'string' ? args : JSON.stringify(args);
    this.nativeLoader.sendMessageToUnity(gameObject, method, message);
  }

  /**
   * 退出 Unity
   */
  quit(): void {
    if (this.unityInitialized && this.nativeLoader) {
      this.nativeLoader.quitUnity();
      this.unityInitialized = false;
      console.log('Unity 已退出');
    }
  }

  /**
   * 检查 Unity 是否已初始化
   */
  isReady(): boolean {
    if (this.nativeLoader) {
      return this.nativeLoader.isUnityReady();
    }
    return this.unityInitialized;
  }
}
