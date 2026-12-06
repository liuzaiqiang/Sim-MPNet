"""从实际参与评价的 prediction 导出图像，不再次推理、不改变预测。
颜色字典构造、掩膜顺序、alpha、DPI 与指定 EMCAD 分支一致；逐张关闭 figure。
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
from PIL import Image
from segmentation_mask_overlay import overlay_masks

CLASS_NAMES = ['aorta','gallbladder','left kidney','right kidney','liver','pancreas','spleen','stomach']
PALETTE = ['red','darkorange','yellow','forestgreen','blue','purple','magenta','cyan']
CMAP = {k:mcolors.CSS4_COLORS[k] for k in sorted(mcolors.CSS4_COLORS) if k in PALETTE}

def save_overlay(image, labels, path):
    # 与 EMCAD 完全相同的 API 调用；copy 防止绘图库在调用间修改颜色字典。
    fig=overlay_masks(image,[labels==i for i in range(1,9)],labels=CLASS_NAMES,colors=CMAP.copy(),mask_alpha=0.5)
    try:
        fig.savefig(path,bbox_inches='tight',dpi=300)
    finally:
        plt.close(fig)

def export_case(output,case,image,gt,prediction,save_png,save_nifti):
    folder=Path(output)/case
    folder.mkdir()
    if save_nifti:
        import SimpleITK as sitk
        # H5 没有可靠物理空间元数据时，仅输出体素网格；不能称为原始 mm 空间。
        for name,arr in [('image',image),('gt',gt),('pred',prediction)]:
            sitk.WriteImage(sitk.GetImageFromArray(arr.astype(np.float32 if name=='image' else np.uint8)),str(folder/(name+'.nii.gz')))
    if save_png:
        for i,(im,g,p) in enumerate(zip(image,gt,prediction)):
            prefix=folder/f'{case}_{i:03d}'
            # 灰度仅用于展示，原始浮点 CT 保留在 NPZ，标签 PNG 保存类别编号而非颜色。
            norm=(im-im.min())/max(float(im.max()-im.min()),1e-12)
            Image.fromarray((norm*255).astype(np.uint8)).save(str(prefix)+'_img.png')
            Image.fromarray(g.astype(np.uint8)).save(str(prefix)+'_gt_label.png')
            Image.fromarray(p.astype(np.uint8)).save(str(prefix)+'_pred_label.png')
            save_overlay(im,g,str(prefix)+'_gt.png')
            save_overlay(im,p,str(prefix)+'_pred.png')
            Image.fromarray(((p!=g)&(p!=0)).astype(np.uint8)*255).save(str(prefix)+'_fp.png')
            Image.fromarray(((p!=g)&(g!=0)).astype(np.uint8)*255).save(str(prefix)+'_fn.png')
