# Unity Loader Native Module (macOS)

## 编译

```bash
cd native/darwin
npm install
node-gyp rebuild
```

## 依赖

- Xcode Command Line Tools
- Unity Framework (需要先构建 Unity 项目)

## Unity Framework 路径

将构建好的 Unity Framework 放在：
```
../../unity-libs/macos/UnityFramework.framework
```
