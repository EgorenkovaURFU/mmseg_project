_base_ = [
    'C:/Users/tatya/Documents/mmsegmentation/configs/_base_/models/fcn_unet_s5-d16.py',
    'C:/Users/tatya/Documents/mmsegmentation/configs/_base_/default_runtime.py',
    'C:/Users/tatya/Documents/mmsegmentation/configs/_base_/schedules/schedule_20k.py'
]

# Data preprocessor (обязательно!)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size_divisor=32)

# Модель UNet с DiceLoss
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(
        num_classes=3,
        loss_decode=[
            dict(type='CrossEntropyLoss', loss_weight=1.0),
            dict(type='DiceLoss', loss_weight=0.5)
        ]),
    auxiliary_head=None,
    # ИСПРАВЛЕНО: test_cfg с кортежем для stride
    test_cfg=dict(mode='slide', crop_size=(256, 256), stride=(170, 170))
)

# Датасет
data_root = 'C:/Users/tatya/Documents/mmseg_project_work/practicum_work/src/data'
dataset_type = 'MyCustomDataset'

# Аугментации
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomRotate', prob=0.5, degree=10),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs')
]

train_dataloader = dict(
    batch_size=8,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='img/train', seg_map_path='labels/train'),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(img_path='img/val', seg_map_path='labels/val'),
        pipeline=test_pipeline))

test_dataloader = val_dataloader

# Метрики
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mDice'])
test_evaluator = val_evaluator

# Оптимизация
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer)

param_scheduler = [
    dict(
        type='PolyLR',
        eta_min=1e-4,
        power=0.9,
        begin=0,
        end=20000,
        by_epoch=False)
]

train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=500)

# ClearML
vis_backends = [
    dict(type='LocalVisBackend'),
    dict(type='TensorboardVisBackend'),
    dict(type='ClearMLVisBackend',
         init_kwargs=dict(
             project_name='mmseg_project',
             task_name='hypothesis3_unet_dice',
             tags=['unet', 'dice_loss']
         ))
]
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer'
)

custom_imports = dict(imports=['mmseg.datasets'], allow_failed_imports=False)
work_dir = './work_dirs/hypothesis3_unet_dice'