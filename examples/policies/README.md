# 策略服务与客户端

本目录集中学习策略的在线服务和调用示例。从仓库根目录运行：

| 角色 | 入口 | 前提 |
| --- | --- | --- |
| 服务端 | `smolvla_policy_server.py` | LeRobot SmolVLA 依赖及 checkpoint；提供 `unisis.learning` AsyncInference 服务 |
| 客户端 | `so101_purple_die_lerobot_async.py` | SO101 紫骰子场景、兼容服务端及 checkpoint；`--smoke` 使用 mock server |

```bash
# 不加载策略模型或仿真场景，检查异步通信
uv run python -m examples.policies.so101_purple_die_lerobot_async --smoke

# 查看服务端模型、端口等参数
uv run --with 'lerobot[smolvla]>=0.6.1' python -m examples.policies.smolvla_policy_server --help
```

这些入口使用 LeRobot AsyncInference 协议；
[原生 LIBERO workflows](../../docs/workflows/README.md) 使用独立的策略 RPC，不能互换。
合成场景的训练与评估入口仍在 [synthesis](../synthesis/README.md)，
机器人专属行走策略及其共享实现仍在 `robot/runners/`。
