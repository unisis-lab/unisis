# 共享实验室场景

这里是供操作任务和遥操作加载的 YAML 场景，不是独立 Python 入口。

- `franka_*`：Franka；`rizon4_*`：Rizon4；`dual_*`：双机械臂。
- 名称中的 `cube`、`cylinder`、`alphabet_soup_basket` 等说明任务对象。
- `none_*` 是不带机械臂的环境配置；编号表示场景布局，不是推荐顺序。

查看一个场景：

```bash
uv run python -m examples.synthesis.scene_yaml.load_scene_yaml \
  --scene-yaml examples/lab/franka_0_cube.yaml --steps 20
```

这个入口会打开 Genesis 窗口。完整操作入口见
[synthesis/demo](../synthesis/demo/README.md)，资源检查和实际运行范围见
[覆盖验证](../VALIDATION.md)。

Franka 使用 `file_preset: franka`，从安装的 Genesis 解析完整模型和网格，
不再维护缺少网格的局部 XML 副本。其他模型按 YAML 使用仓库 `assets/` 子模块：

```bash
git submodule update --init --depth 1 assets
```

已移除无调用者、缺少家具资源且含无效坐标的旧 `environment.yaml`，
以及它的孤立风扇 glTF；需要完整实验场景时使用当前任务对应的 YAML。
