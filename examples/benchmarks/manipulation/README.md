# 操作任务验证与性能

长时间验证脚本会运行仿真、保存结果或录像；自动化回归测试仍在仓库 `tests/`。
从仓库根目录运行，需要默认仿真依赖和场景资源：

| 模块 | 目的 | 原入口 |
| --- | --- | --- |
| `validate_alphabet_soup_basket` | 循环运行罐头入篮任务，统计成功率并保存录像 | `franka_alphabet_soup_basket_demo_test.py` |
| `validate_scene_stack` | 检查堆叠任务结果并记录失败录像 | `load_demo_scene_yaml_test.py` |
| `benchmark_libero_object_basket` | 并行运行 LIBERO 入篮任务，采样资源用量 | `benchmark_franka_libero_object_basket_demo.py` |

```bash
uv run python -m examples.benchmarks.manipulation.benchmark_libero_object_basket --help
uv run python -m examples.benchmarks.manipulation.validate_alphabet_soup_basket
uv run python -m examples.benchmarks.manipulation.validate_scene_stack
```

前两个验证脚本的场景、循环次数和输出配置在源码常量中；
展示任务及共享动作实现见 [synthesis/demo](../../synthesis/demo/README.md)。
