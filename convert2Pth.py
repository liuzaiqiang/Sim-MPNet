# -*- coding: utf-8 -*-
"""
作者: liuzaiqiang
邮箱: zaiqiangliu@163.com
地址: 新疆大学(博达校区)
职业：学生(2025级研一)
创建时间: 2026/1/27 2:56
功能需求：

设计思路：

输出结果示例:

备注：

"""
import torch
from safetensors.torch import load_file



src1 = r"./pretrained_pth/maxvit/maxvit_rmlp_small_rw_224.safetensors"

dst1= r"./pretrained_pth/maxvit/maxvit_rmlp_small_rw_224_sw-6ef0ae4f.pth"


src2 = r"./pretrained_pth/maxvit/maxxvit_rmlp_small_rw_256.safetensors"

dst2= r"./pretrained_pth/maxvit/maxxvit_rmlp_small_rw_256_sw-37e217ff.pth"


state_dict = load_file(src1)
torch.save(state_dict, dst1)

state_dict = load_file(src2)
torch.save(state_dict, dst2)


print("Converted to .pth successfully.")
