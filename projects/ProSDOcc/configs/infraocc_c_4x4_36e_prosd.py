# initialization
custom_imports = dict(imports=['projects.ProSDOcc.mmdet3d_plugin'], allow_failed_imports=False)

# dataset settings
dataset_name = 'infraocc'
eval_metric = 'miou'
dataset_type = 'NuScenesDatasetOccupancy'
data_root = 'data/infraocc/'
train_ann_file = data_root + 'infraocc_infos_train.pkl'
val_ann_file = data_root + 'infraocc_infos_val.pkl'
revise_keys = None
load_from = 'projects/ProSDOcc/checkpoints/forward_projection-r50-4d-stereo-pretrained.pth'
resume_from = None

file_client_args = dict(backend='disk')
input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

occ_class_names = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
    'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
    'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
    'vegetation', 'free'
]
miou_ignore_class_names = ['construction_vehicle', 'trailer', 'other_flat']
dynamic_occ_class_names = [
    'bicycle', 'bus', 'car', 'motorcycle', 'pedestrian', 'truck'
]
static_occ_class_names = [
    'others', 'barrier', 'traffic_cone', 'driveable_surface', 'sidewalk',
    'terrain', 'manmade', 'vegetation'
] + miou_ignore_class_names

class_weights = [
    0.07234071, 0.07220178, 0.07239130, 0.07213703, 0.07185178, 0.00000000,
    0.07238842, 0.07225458, 0.07226201, 0.00000000, 0.07236045, 0.06171535,
    0.00000000, 0.06796922, 0.07167508, 0.06174097, 0.06881871, 0.01789261
]
num_classes = len(occ_class_names)
empty_idx = occ_class_names.index('free')

data_config = {
    'cams': ['CAM_FRONT', 'CAM_LEFT', 'CAM_BACK', 'CAM_RIGHT'],
    'Ncams': 4,
    'input_size': (256, 704),
    'src_size': (1080, 1920),
    'resize': (-0.06, 0.11),
    'rot': (-5.4, 5.4),
    'flip': True,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}
bda_aug_conf = dict(
    rot_lim=(0, 0), scale_lim=(1., 1.), flip_dx_ratio=0.5, flip_dy_ratio=0.5)

multi_adj_frame_id_cfg = (1, 1, 1)
point_cloud_range = [-64.0, -64.0, -4.8, 64.0, 64.0, 1.6]
grid_config = {
    'x': [-64.0, 64.0, 0.8],
    'y': [-64.0, 64.0, 0.8],
    'z': [-4.8, 1.6, 0.8],
    'depth': [1.0, 60.0, 1.0],
}
bev_h_ = int(
    (point_cloud_range[3] - point_cloud_range[0]) / grid_config['x'][2])
bev_w_ = int(
    (point_cloud_range[4] - point_cloud_range[1]) / grid_config['y'][2])
bev_z_ = int(
    (point_cloud_range[5] - point_cloud_range[2]) / grid_config['z'][2])
img_feat_downsample_rate = 16
forward_numC_Trans = 80
backward_num_layer = [1, 1, 1]
backward_numC_Trans = 80
_pos_dim_ = backward_numC_Trans // 2
_num_levels_ = 1

train_sequences_split_num = 1
test_sequences_split_num = 1
num_gpus = 4
samples_per_gpu = 4
workers_per_gpu = 4
max_epochs = 36
work_dir = './work_dirs/prosd_occ/c_prosd_occ_4x4_36e'

SAVED_INTERVALS = 25
num_stage = 3
nonfree_threshold = 0.2
occ_loss_weight = [1.0, 0.5, 0.25, 0.125]
prior_config = dict(
    path='projects/ProSDOcc/preprocess/stat_occ_dense.npz',
    use_static_prior=False)
progressive_prior_config = dict(
    path=prior_config['path'],
    use_static_prior=False,
    bias_loss_weight=0.0,
    bias_alpha_init=0.0,
    bias_consistency_loss_weight=0.0)
modality_config = dict(
    use_camera=input_modality['use_camera'],
    use_lidar=input_modality['use_lidar'],
    with_depth_loss=True)
spatials_config = dict(
    point_cloud_range=point_cloud_range,
    grid_config=grid_config,
    bev=dict(w=bev_h_, h=bev_w_, z=bev_z_))
mulstage_config = dict(
    num_stage=num_stage,
    backward_num_layer=backward_num_layer,
    occ_loss_weight=occ_loss_weight)
semantic_config = dict(
    class_names=occ_class_names,
    class_weights=class_weights,
    static_class_names=static_occ_class_names)

model = dict(
    type='InfraOcc',
    modality_config=modality_config,
    spatials_config=spatials_config,
    mulstage_config=mulstage_config,
    semantic_config=semantic_config,
    prior_config=progressive_prior_config,
    SAVED_INTERVALS=SAVED_INTERVALS,
    forward_projection=dict(
        type='BEVDetStereoForwardProjection',
        align_after_view_transfromation=False,
        return_intermediate=True,
        num_adj=len(range(*multi_adj_frame_id_cfg)),
        adjust_channel=backward_numC_Trans,
        img_backbone=dict(
            type='ResNet',
            depth=50,
            num_stages=4,
            out_indices=(0, 2, 3),
            frozen_stages=-1,
            norm_cfg=dict(type='BN', requires_grad=True),
            norm_eval=False,
            with_cp=True,
            style='pytorch',
            init_cfg=dict(
                type='Pretrained', checkpoint='torchvision://resnet50')),
        img_neck=dict(
            type='CustomFPN',
            in_channels=[1024, 2048],
            out_channels=256,
            num_outs=1,
            start_level=0,
            out_ids=[0]),
        img_view_transformer=dict(
            type='LSSVStereoForwardPorjection',
            grid_config=grid_config,
            input_size=data_config['input_size'],
            in_channels=256,
            out_channels=forward_numC_Trans,
            sid=False,
            collapse_z=False,
            loss_depth_weight=0.5,
            depthnet_cfg=dict(
                use_dcn=False, aspp_mid_channels=96, stereo=True, bias=5.),
            downsample=img_feat_downsample_rate),
        img_bev_encoder_backbone=dict(
            type='CustomResNet3D',
            numC_input=forward_numC_Trans *
            (len(range(*multi_adj_frame_id_cfg)) + 1),
            num_layer=[1, 2, 4],
            with_cp=False,
            num_channels=[
                backward_numC_Trans, forward_numC_Trans * 2,
                forward_numC_Trans * 4
            ],
            adjust_number_channel=backward_numC_Trans,
            stride=[1, 2, 2],
            backbone_output_ids=[0, 1, 2])),
    backward_projection=dict(
        type='BEVFormerBackwardProjection',
        bev_h_=bev_h_,
        bev_w_=bev_w_,
        in_channels=backward_numC_Trans,
        out_channels=backward_numC_Trans,
        pc_range=point_cloud_range,
        transformer=dict(
            type='BEVFormer',
            num_cams=data_config['Ncams'],
            use_cams_embeds=False,
            embed_dims=backward_numC_Trans,
            encoder=dict(
                type='BEVFormerEncoder',
                num_layers=2,
                use_temporal=False,
                pc_range=point_cloud_range,
                grid_config=grid_config,
                data_config=data_config,
                return_intermediate=False,
                predictor_in_channels=backward_numC_Trans,
                predictor_out_channels=backward_numC_Trans,
                predictor_num_calsses=num_classes,
                transformerlayers=dict(
                    type='BEVFormerEncoderLayer',
                    attn_cfgs=[
                        dict(
                            type='OA_SpatialCrossAttention',
                            pc_range=point_cloud_range,
                            dbound=grid_config['depth'],
                            num_cams=data_config['Ncams'],
                            nonfree_threshold=nonfree_threshold,
                            dropout=0.0,
                            deformable_attention=dict(
                                type='OA_MSDeformableAttention3D',
                                embed_dims=backward_numC_Trans,
                                num_points=bev_z_,
                                num_levels=_num_levels_),
                            embed_dims=backward_numC_Trans)
                    ],
                    conv_cfgs=dict(embed_dims=backward_numC_Trans),
                    operation_order=('predictor', 'cross_attn', 'norm',
                                     'conv')))),
        positional_encoding=dict(
            type='CustormLearnedPositionalEncoding',
            num_feats=_pos_dim_,
            row_num_embed=bev_h_,
            col_num_embed=bev_w_)),
    occupancy_head=dict(
        type='InfraOccProgressiveHead',
        in_channels=backward_numC_Trans,
        out_channels=backward_numC_Trans,
        num_classes=num_classes,
        empty_idx=empty_idx,
        class_names=occ_class_names,
        class_weights=class_weights,
        static_class_names=static_occ_class_names,
        dynamic_class_names=dynamic_occ_class_names,
        static_branch_cfg=dict(hidden_channels=40, num_convs=1, with_cp=True),
        suppression_cfg=dict(
            alpha_init=0.5, learnable_alpha=True, detach_static_conf=True),
        dynamic_branch_cfg=dict(
            hidden_channels=64,
            num_convs=1,
            use_raw_feature_bypass=False,
            raw_bypass_scale_init=0.0,
            raw_bypass_scale_learnable=False,
            with_cp=True),
        fusion_cfg=dict(
            gate_hidden_channels=64,
            gate_mode='group_wise',
            use_branch_probs=True,
            use_branch_conf=True),
        loss_cfg=dict(
            static_loss_weight=1.0,
            dynamic_loss_weight=1.0,
            static_ce_loss_weight=1.0,
            static_semscal_loss_weight=1.0,
            static_lovasz_loss_weight=1.0,
            dynamic_ce_loss_weight=1.0,
            dynamic_semscal_loss_weight=1.0,
            dynamic_lovasz_loss_weight=1.0,
            static_consistency_loss_weight=0.1,
            consistency_mode='batch_mean',
            consistency_conf_thresh=0.7)))

train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config,
        sequential=True),
    dict(type='LoadAnnotations'),
    dict(
        type='LoadOccGTFromFile',
        scale_1_2=True,
        scale_1_4=True,
        scale_1_8=True),
    dict(type='BEVAug', bda_aug_conf=bda_aug_conf, classes=occ_class_names),
    dict(
        type='LoadStaticPrior',
        prior_path=prior_config['path'],
        bev_shape=(bev_w_ * 2, bev_h_ * 2, bev_z_ * 2),
        num_stage=num_stage,
        use_static_prior=prior_config['use_static_prior']),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=4,
        file_client_args=file_client_args),
    dict(type='PointToMultiViewDepth', downsample=1, grid_config=grid_config),
    dict(type='DefaultFormatBundle3D', class_names=occ_class_names),
    dict(
        type='Collect3D',
        keys=[
            'img_inputs', 'gt_depth', 'voxel_semantic', 'voxel_semantic_1_2',
            'voxel_semantic_1_4', 'voxel_semantic_1_8', 'static_prior_1_1',
            'static_prior_1_2', 'static_prior_1_4', 'static_prior_1_8'
        ])
]

test_pipeline = [
    dict(type='PrepareImageInputs', data_config=data_config, sequential=True),
    dict(type='LoadAnnotations'),
    dict(
        type='BEVAug',
        bda_aug_conf=bda_aug_conf,
        classes=occ_class_names,
        is_train=False),
    dict(
        type='LoadStaticPrior',
        prior_path=prior_config['path'],
        bev_shape=(bev_w_ * 2, bev_h_ * 2, bev_z_ * 2),
        num_stage=num_stage,
        use_static_prior=prior_config['use_static_prior']),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=4,
        file_client_args=file_client_args),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=data_config['input_size'],
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=occ_class_names,
                with_label=False),
            dict(
                type='Collect3D',
                keys=[
                    'points', 'img_inputs', 'static_prior_1_1',
                    'static_prior_1_2', 'static_prior_1_4', 'static_prior_1_8'
                ])
        ])
]

share_data_config = dict(
    type=dataset_type,
    data_root=data_root,
    dataset_name=dataset_name,
    classes=occ_class_names,
    modality=input_modality,
    bda_aug_conf=bda_aug_conf,
    eval_metric=eval_metric,
    miou_ignore_class_names=miou_ignore_class_names,
    img_info_prototype='bevdet4d',
    multi_adj_frame_id_cfg=multi_adj_frame_id_cfg,
    stereo=True,
    filter_empty_gt=False,
    use_sequence_group_flag=True,
    eval_show=True)

data = dict(
    samples_per_gpu=samples_per_gpu,
    workers_per_gpu=workers_per_gpu,
    val_dataloader=dict(runner_type='EpochBasedRunnerEval'),
    test_dataloader=dict(runner_type='EpochBasedRunnerEval'),
    train=dict(
        data_root=data_root,
        ann_file=train_ann_file,
        pipeline=train_pipeline,
        classes=occ_class_names,
        test_mode=False,
        use_valid_flag=True,
        box_type_3d='LiDAR',
        sequences_split_num=train_sequences_split_num,
        use_sequence_group_flag=True),
    val=dict(pipeline=test_pipeline, ann_file=val_ann_file),
    test=dict(pipeline=test_pipeline, ann_file=val_ann_file))

for key in ['val', 'train', 'test']:
    data[key].update(share_data_config)

for key in ['val', 'test']:
    data[key].update(test_mode=True, box_type_3d='LiDAR')

lr = 1e-4
optimizer = dict(type='AdamW', lr=lr, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))
runner = dict(type='EpochBasedRunner', max_epochs=max_epochs)
lr_config = dict(
    policy='CosineAnnealing',
    by_epoch=False,
    warmup=None,
    warmup_iters=500,
    warmup_ratio=1.0 / 10,
    min_lr_ratio=1e-5)

evaluation = dict(interval=2, pipeline=test_pipeline, broadcast_bn_buffer=False)
checkpoint_config = dict(interval=2, max_keep_ckpts=2)
custom_hooks = [dict(type='VisualizationContextHook', priority='HIGHEST')]
log_config = dict(
    interval=25,
    hooks=[dict(type='TextLoggerHook'),
           dict(type='TensorboardLoggerHook')])
dist_params = dict(backend='gloo')
log_level = 'INFO'
workflow = [('train', 1)]
opencv_num_threads = 0
mp_start_method = 'fork'
gpu_ids = range(0, num_gpus)

# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> per class IoU of 1970 samples:
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> mIoU ignores classes: construction_vehicle, trailer, other_flat
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> others - IoU = 65.99
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> barrier - IoU = 72.72
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> bicycle - IoU = 22.74
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> bus - IoU = 55.45
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> car - IoU = 47.84
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> motorcycle - IoU = 12.27
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> pedestrian - IoU = 21.01
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> traffic_cone - IoU = 82.14
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> truck - IoU = 14.49
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> driveable_surface - IoU = 93.84
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> sidewalk - IoU = 86.88
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> terrain - IoU = 93.31
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> manmade - IoU = 86.09
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> vegetation - IoU = 86.38
# 2026-06-26 02:03:38,467 - mmdet3d - INFO - ===> empty - IoU = 98.78
# 2026-06-26 02:03:38,468 - mmdet3d - INFO - ===> mIoU of 1970 samples: 60.08
# 2026-06-26 02:03:38,468 - mmdet3d - INFO - ===> dynamic mIoU of 1970 samples: 28.97
# 2026-06-26 02:03:38,468 - mmdet3d - INFO - ===> static mIoU of 1970 samples: 83.42
# ===> geometric IoU of 1970 samples: 89.08
# {'miou': np.float64(60.08), 'geom_iou': np.float64(89.08)}
