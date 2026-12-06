# 数据
默认以项目根目录上四级为共享根，data/Synapse/train_npz，data/Synapse/test_vol_h5，data/Synapse/lists/lists_Synapse。预训练 pretrained_pth/maxvit/maxxvit_rmlp_small_rw_256_sw-37e217ff.pth。
训练切片 NPZ，测试病例 H5，18/12 不拆分，检查清单互斥与文件存在。标签 0 背景，1 Aorta，2 GB，3 KL，4 KR，5 Liver，6 PC，7 SP，8 SM。图像三阶插值、标签最近邻、四头相加预测，保持原代码。真实清单及标签语义仍需服务器确认。
