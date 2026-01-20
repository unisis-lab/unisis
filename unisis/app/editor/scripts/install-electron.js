#!/usr/bin/env node
/**
 * Electron 安装脚本
 * 解决权限问题：使用项目内缓存目录
 */

const { execSync } = require('child_process');
const path = require('path');
const fs = require('fs');

const projectRoot = path.resolve(__dirname, '..');
const electronCache = path.join(projectRoot, '.electron-cache');

// 创建本地缓存目录
if (!fs.existsSync(electronCache)) {
  fs.mkdirSync(electronCache, { recursive: true });
}

// 设置环境变量（electron 使用 electron_config_cache）
process.env.electron_config_cache = electronCache;

console.log('使用本地 Electron 缓存目录:', electronCache);

try {
  // 运行 electron 的安装脚本
  console.log('正在下载 Electron 二进制文件...');
  execSync('node install.js', {
    cwd: path.join(projectRoot, 'node_modules', 'electron'),
    stdio: 'inherit',
    env: {
      ...process.env,
      electron_config_cache: electronCache
    }
  });
  console.log('Electron 安装成功！');
} catch (error) {
  console.error('Electron 安装失败，请手动修复权限后重试:');
  console.error('sudo chown -R $(whoami) ~/Library/Caches/electron');
  console.error('然后运行: npm install electron --save-dev');
  process.exit(1);
}
