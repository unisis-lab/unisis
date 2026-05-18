这个目录是数据集录制的demo以及封装好的接口
# base_ENV的录制与回放
`record_cube_dataset.py`
`replay_cube_dataset.py`
# 封装接口
封装了一个DatasetRuntimeManager，自动实现数据的录制、回放、场景yaml加载等功能。
展示demo在`cube_dataset_runtime_demo.py`
## 录制：
先初始化一个`DatasetRuntimeManage`
```python
manager = DatasetRuntimeManager(
    output_dir="output",
    repo_namespace="record_data",
    scene_yaml_dirs=[
        "examples/synthesis/scene_yaml",
        "output/lab",
    ],
    show_viewer=True,
)
```
然后`start_recording`，会自动加载对应的yaml文件，创建对应的环境，并且开始录制数据。  
```python
scene_id = "cube_recording"
manager.start_recording(scene_id)
```
`next_episode`可以切eposide，如果之前有录制，会自动追加eposide
```python
manager.next_episode(scene_id)
```
`stop_recording`会停止录制，并且保存数据
```python
manager.stop_recording(scene_id)
```
`list_episode`可以列出这个scene_id下已经录制的episode
```python
manager.list_episode(scene_id)
```
`list_dataset`可以列出当前已经录制的数据集
```python
manager.list_dataset()
```
## 回放：
replay会根据指定的scene_id和eposide，自动创建env进行回放。
```python
episode_index = 0
manager.replay(scene_id, episode_index)
```
