# Unisis 性能测试

从仓库根目录手动运行，使用当前项目的 Genesis 依赖：

```bash
uv run python examples/benchmarks/franka.py -B 1024
```

Franka 场景参考 Genesis 官方 `examples/speed_benchmark/franka.py`：地面、
MJCF Panda、固定关节位置目标、`dt=0.01`、32 位精度、`performance_mode=True`。
模型使用 Genesis 自带的 `xml/franka_emika_panda/panda.xml`，无需 TestGenesis 仓库。
场景创建、并行构建和每一步推进均通过 Unisis；关节目标通过 Unisis 实体的
Genesis backend entity 设置。关闭 viewer、FPS 显示、Unity 同步和数据录制。

默认 GPU、1024 个并行环境。先执行一步编译，再预热 45 秒，记录 15 秒。
计时边界同步 Genesis 计算运行时，包含 Unisis `sim.step()` 的开销，
不包含初始化、场景构建、首次 step 编译、预热和结果写入。
`build_seconds` 单独记录场景构建耗时，不代表全部编译耗时。

```bash
# 官方示例的并行数量，需要足够 GPU 显存
uv run python examples/benchmarks/franka.py -B 30000

# 调整计时窗口或使用 CPU
uv run python examples/benchmarks/franka.py -B 1 --cpu --warmup 5 --duration 5
```

结果打印到终端，并以独立 JSON 文件保存到 `output/benchmarks/`，
可用 `--output-dir` 修改目录。`per_env_fps` 为每个环境的推进频率，
`total_fps = per_env_fps × n_envs`，`per_env_realtime_factor = per_env_fps × dt`。
比较结果时应保持硬件、依赖版本、并行数量和计时窗口一致；CPU 与 GPU 结果分开比较。
