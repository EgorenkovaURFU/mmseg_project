_base_ = [
    'C:/Users/tatya/Documents/mmsegmentation/configs/_base_/models/fcn_unet_s5-d16.py',
    'C:/Users/tatya/Documents/mmsegmentation/configs/_base_/default_runtime.py',
    'C:/Users/tatya/Documents/mmsegmentation/configs/_base_/schedules/schedule_20k.py'
]

# Data preprocessor
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size_divisor=32)

# Модель UNet с CrossEntropy (как в гипотезе 1)
model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(
        num_classes=3,
        loss_decode=dict(type='CrossEntropyLoss', loss_weight=1.0)),
    auxiliary_head=None,
    test_cfg=dict(mode='slide', crop_size=(256, 256), stride=(170, 170))  # ДОБАВИТЬ!
)

# Датасет
data_root = 'C:/Users/tatya/Documents/mmseg_project_work/practicum_work/src/data'
dataset_type = 'MyCustomDataset'

# Усиленные аугментации (как в DeepLab)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='RandomFlip', prob=0.5),
    dict(type='RandomRotate', prob=0.5, degree=30),
    dict(type='PhotoMetricDistortion'),
    dict(type='RandomCrop', crop_size=(256, 256)),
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
             task_name='hypothesis4_unet_strong_aug',
             tags=['unet', 'strong_aug']
         ))
]
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer'
)

custom_imports = dict(imports=['mmseg.datasets'], allow_failed_imports=False)
work_dir = './work_dirs/hypothesis4_unet_strong_aug'