# 修改记录
- lib/dmwla.py: eval 状态隔离、EMA 注册、warmup 边界修正。
- lib/networks.py: 共享 MaxViT 路径、加载诊断、测试跳过预训练并严格加载完整模型。
- utils/dataset_synapse.py: 文件资源关闭与标签检查。
- trainer.py: train 状态恢复、逐轮 Dice、Top-N、末轮、日志。
- utils/synapse_repro.py: 病例/类别完整统计、原作者空类约定、无损 NPZ。
- test_synapse.py: 指定 checkpoint、同目录输出。
- sh/: 动态 Conda、后台安装/训练/测试/队列，LF。
- 验证状态见 SMOKE_TEST_REPORT；未宣称正式训练通过。
