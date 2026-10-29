# 紫骰子体感录制（LeRobot）

从自动规划 demo 拷出来的入口：场景/相机/字段相同，手臂用体感遥操，骰子进盘子并稳住约 0.5s 算成功，写入独立数据集。

## 启动

终端 1（感知）：

```bash
bash /path/to/ego-human-demonstration/run_native_demo.sh
```

终端 2（录 50 条成功，纯仿真）：

```bash
SO101_LOCAL_DISABLE=1 uv run python -m examples.teleop.realsense.realsense_so101_purple_die_body_record --record 50
```

数据目录：`datasets/local/so101_purple_die_body`  
（和自动规划的 `so101_purple_die` 分开。）

## 操作

- 体感/键盘把紫骰子放进盘子（**只有骰子进盘才算成功**，夹爪在盘上方不算）  
- 稳住约 1s → 自动保存一集 → 骰子重刷（**盘子固定不动**）→ 先暂停跟手  
- 把手抬回 **RealSense 画面上半部分**，才重新跟手并开始下一集  
- `Z`：本集丢弃并重刷骰子，同样要抬手回画面上半才继续跟  
- 凑满 `--record N` 后进程退出  

先录 10 条冒烟：`--record 10`  


