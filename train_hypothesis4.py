import torch
from mmseg.utils import register_all_modules
register_all_modules(init_default_scope=True)

# Явно импортируем всё необходимое
from mmseg.models import segmentors, backbones, decode_heads
from mmseg.models.backbones.unet import UNet
from mmseg.models.decode_heads.fcn_head import FCNHead
from mmseg.models.segmentors.encoder_decoder import EncoderDecoder
from mmseg.datasets import BaseSegDataset
from mmseg.registry import DATASETS, MODELS

from mmengine.config import Config
from mmengine.runner import Runner

# РЕГИСТРИРУЕМ СВОЙ ДАТАСЕТ (обязательно!)
@DATASETS.register_module()
class MyCustomDataset(BaseSegDataset):
    """Свой датасет для сегментации."""
    METAINFO = dict(classes=('background', 'class1', 'class2'), 
                   palette=[[0,0,0], [255,0,0], [0,255,0]])

def main():
    print("="*50)
    print("Запуск гипотезы 4: UNet с усиленными аугментациями")
    print("="*50)
    
    # Загружаем конфиг
    cfg = Config.fromfile('configs/my_project/hypothesis4_unet_strong_aug.py')
    
    print("✅ Конфиг загружен. Запускаем Runner...")
    runner = Runner.from_cfg(cfg)
    print("🎉 Runner создан. Начинаем обучение...")
    runner.train()

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()
    main()