# AutoArknights

AutoArknights 项目的离线性能实验子集，保留 BlackFlow 的帧校验、双遍回放、PNG 编解码、棋盘投影与标注测试。代码从项目对应模块裁剪，方向枚举来自原 executor，标注仅接收内存中的标定对象。这里没有游戏内容、实机驱动、完整策略或历史录像。

## 复现

在项目根目录用 Python 3.11 或更高版本运行。基础测试只需标准库。安装 Pillow 或 OpenCV 与 NumPy 后会自动启用对应渲染测试。请在同一环境比较基线与单个分支，核对输出和跳过数。

```sh
python -B -m unittest discover -v
python -B benchmark.py frame
python -B benchmark.py rgb
python -B benchmark.py fixture
```

每项先预热一次，再测七轮，输出毫秒中位数、单轮时间和结果。图像生成在回放和解码计时之外。标注测试的夹具生成计入测试耗时。

- frame 使用固定种子生成 32 张 800×450 PNG，执行全量双遍回放和完整性验证。
- rgb 将 1600×900 RGB 图像解码为 RGBA，逐通道核对。
- fixture 运行五项棋盘测试，使用合成的网格、方向和标定点。测试名称沿用原项目以便独立应用补丁。

这些数据用于衡量单个离线环节，无法推算整套自动化的耗时。
