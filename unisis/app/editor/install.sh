#!/bin/bash
# 安装脚本：设置 Electron 缓存目录到项目内，避免权限问题

cd "$(dirname "$0")"

# 创建本地缓存目录
mkdir -p .electron-cache
mkdir -p .npm-cache

# 设置环境变量并安装
export ELECTRON_CACHE="$(pwd)/.electron-cache"
export ELECTRON_GET_USE_PROXY=1

echo "使用本地缓存目录: $ELECTRON_CACHE"
npm install
