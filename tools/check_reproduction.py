"""本地验收工具；不启动完整训练。检查语法及 DMW-LA 训练/评估状态隔离。
需要安装环境后运行 python tools/check_reproduction.py --cuda。
"""
import argparse
import ast
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cuda',action='store_true')
    args=p.parse_args()
    for file in ROOT.rglob('*.py'):
        if '.git' not in file.parts:
            ast.parse(file.read_text(encoding='utf-8-sig'),filename=str(file))
    for file in (ROOT/'sh').glob('*.sh'):
        subprocess.run(['bash','-n',str(file)],check=True)
    print('Python/Shell syntax PASS')
    if args.cuda:
        import torch
        from lib.dmwla import DynamicMemoryWeightsLossAttention
        from utils.synapse_repro import should_enter_topk, checkpoint_name
        assert should_enter_topk(.8,[],2,75)
        assert not should_enter_topk(.8,[{'rank_dice':.8}],1,75)
        k=torch.nn.Parameter(torch.tensor(2.),requires_grad=False)
        layer=DynamicMemoryWeightsLossAttention(k,4,torch.nn.Conv2d,4,2,4,warmup_total_iter=4).cuda()
        x=torch.rand(1,4,4,4,device='cuda')
        for after_warmup in (False,True):
            if after_warmup:
                layer.warmup_iter_counter.fill_(4)
            layer.eval()
            before={key:value.detach().clone() for key,value in layer.state_dict().items()}
            with torch.no_grad():
                y=layer(x)
                z=layer(x)
            assert torch.equal(y,z)
            assert all(torch.equal(value,layer.state_dict()[key]) for key,value in before.items())
        print('DMW-LA eval warmup and post-warmup state freeze PASS')
if __name__=='__main__':
    main()
