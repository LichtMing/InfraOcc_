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
    use_lidar=True,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

# occupancy label settings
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
    'terrain', 'manmade', 'vegetation', 'construction_vehicle', 'trailer',
    'other_flat'
]
class_weights = [
    0.07234071, 0.07220178, 0.07239130, 0.07213703, 0.07185178, 0.00000000,
    0.07238842, 0.07225458, 0.07226201, 0.00000000, 0.07236045, 0.06171535,
    0.00000000, 0.06796922, 0.07167508, 0.06174097, 0.06881871, 0.01789261
]
num_classes = len(occ_class_names)
empty_idx = occ_class_names.index('free')

# dataloader image and BEV augmentation settings
data_config = dict(
    cams=['CAM_FRONT', 'CAM_LEFT', 'CAM_BACK', 'CAM_RIGHT'],
    Ncams=4,
    input_size=(256, 704),
    src_size=(1080, 1920),
    resize=(-0.06, 0.11),
    rot=(-5.4, 5.4),
    flip=True,
    crop_h=(0.0, 0.0),
    resize_test=0.0)
bda_aug_conf = dict(
    rot_lim=(0, 0),
    scale_lim=(1.0, 1.0),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5)
multi_adj_frame_id_cfg = (1, 1, 1)
lidar_sweeps_num = 1
lidar_input_channel = 5
lidar_base_channel = 16
lidar_voxel_size = [0.1, 0.1, 0.1]

# model geometry settings
point_cloud_range = [-64.0, -64.0, -4.8, 64.0, 64.0, 1.6]
grid_config = dict(
    x=[-64.0, 64.0, 0.8],
    y=[-64.0, 64.0, 0.8],
    z=[-4.8, 1.6, 0.8],
    depth=[1.0, 60.0, 1.0])
bev_h_ = int((point_cloud_range[3] - point_cloud_range[0]) / grid_config['x'][2])
bev_w_ = int((point_cloud_range[4] - point_cloud_range[1]) / grid_config['y'][2])
bev_z_ = int((point_cloud_range[5] - point_cloud_range[2]) / grid_config['z'][2])
lidar_sparse_h_ = int((point_cloud_range[3] - point_cloud_range[0]) / lidar_voxel_size[0])
lidar_sparse_w_ = int((point_cloud_range[4] - point_cloud_range[1]) / lidar_voxel_size[1])
lidar_sparse_z_ = int((point_cloud_range[5] - point_cloud_range[2]) / lidar_voxel_size[2])
img_feat_downsample_rate = 16
forward_numC_Trans = 80
backward_num_layer = [1, 1, 1]
backward_numC_Trans = 80
_pos_dim_ = backward_numC_Trans // 2
_num_levels_ = 1
nonfree_threshold = 0.2

# runtime basics
num_gpus = 4
samples_per_gpu = 4
workers_per_gpu = 4
max_epochs = 36
work_dir = './work_dirs/prosd_occ/m_prosd_occ_4x4_36e'
train_sequences_split_num = 1
test_sequences_split_num = 1

# InfraOcc progressive S2D settings
SAVED_INTERVALS = 25
num_stage = 3
occ_loss_weight = [1.0, 0.5, 0.25, 0.125]
prior_config = dict(
    path='projects/ProSDOcc/preprocess/stat_occ_dense.npz',
    use_static_prior=False)
progressive_prior_config = dict(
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
    pts_voxel_layer=dict(
        max_num_points=10,
        point_cloud_range=point_cloud_range,
        voxel_size=lidar_voxel_size,
        max_voxels=(90000, 120000)),
    pts_voxel_encoder=dict(type='SimpleMeanVFE', num_features=lidar_input_channel),
    pts_middle_encoder=dict(
        type='SparseLiDAREnc8x',
        input_channel=lidar_input_channel,
        base_channel=lidar_base_channel,
        out_channel=backward_numC_Trans,
        norm_cfg=dict(type='BN1d', eps=0.001, momentum=0.01),
        sparse_shape_xyz=[lidar_sparse_h_, lidar_sparse_w_, lidar_sparse_z_]),
    pts_voxel_backbone=dict(
        type='CustomResNet3D',
        numC_input=backward_numC_Trans,
        num_layer=[1, 2, 4],
        with_cp=False,
        num_channels=[backward_numC_Trans, backward_numC_Trans * 2, backward_numC_Trans * 4],
        adjust_number_channel=backward_numC_Trans,
        stride=[1, 2, 2],
        backbone_output_ids=[0, 1, 2]),
    forward_projection=dict(
        type='BEVDetStereoForwardProjection',
        align_after_view_transfromation=False,
        return_intermediate=True,
        num_adj=0,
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
            input_size=(256, 704),
            in_channels=256,
            out_channels=backward_numC_Trans,
            sid=False,
            collapse_z=False,
            loss_depth_weight=0.5,
            depthnet_cfg=dict(
                use_dcn=False, aspp_mid_channels=96, stereo=True, bias=5.0),
            downsample=16),
        img_bev_encoder_backbone=dict(
            type='CustomResNet3D',
            numC_input=backward_numC_Trans,
            num_layer=[1, 2, 4],
            with_cp=False,
            num_channels=[backward_numC_Trans, backward_numC_Trans * 2, backward_numC_Trans * 4],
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
    cross_modality_fusion=dict(
        type='Cross_Modal_Fusion', in_channels=backward_numC_Trans, out_channels=backward_numC_Trans),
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
        static_branch_cfg=dict(hidden_channels=40, num_convs=1, with_cp=False),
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
            consistency_conf_thresh=0.7)),
    meta_info=dict(
        figures_path=work_dir + '/figures_path',
        project_name='infraocc_main_table'))


# data pipeline settings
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
        type='LoadMultiFramePointsFromFiles',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=4,
        sweeps_num=lidar_sweeps_num,
        num_adj_frames=0,
        file_client_args=file_client_args),
    dict(type='PointToMultiViewDepth', downsample=1, grid_config=grid_config),
    dict(type='DefaultFormatBundle3D', class_names=occ_class_names),
    dict(
        type='Collect3D',
        keys=[
            'points', 'img_inputs', 'gt_depth', 'voxel_semantic',
            'voxel_semantic_1_2', 'voxel_semantic_1_4', 'voxel_semantic_1_8',
            'static_prior_1_1', 'static_prior_1_2', 'static_prior_1_4',
            'static_prior_1_8'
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
        type='LoadMultiFramePointsFromFiles',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=4,
        sweeps_num=lidar_sweeps_num,
        num_adj_frames=0,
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
    lidar_sweeps_num=lidar_sweeps_num,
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
        ann_file=train_ann_file,
        pipeline=train_pipeline,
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

# optimizer and schedule settings
lr = 4e-4
optimizer = dict(type='AdamW', lr=lr, weight_decay=0.01)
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
checkpoint_config = dict(interval=2, max_keep_ckpts=8)
custom_hooks = [
    dict(type='VisualizationContextHook', priority='HIGHEST'),
    dict(type='MEGVIIEMAHook', init_updates=10560, priority='NORMAL', interval=-1)
]
log_config = dict(
    interval=25,
    hooks=[dict(type='TextLoggerHook'), dict(type='TensorboardLoggerHook')])
dist_params = dict(backend='gloo')
log_level = 'INFO'
workflow = [('train', 1)]
opencv_num_threads = 0
mp_start_method = 'fork'
gpu_ids = range(0, num_gpus)

# 2026-06-30 19:59:05,758 - mmdet3d - INFO - ===> per class IoU of 1970 samples:
# 2026-06-30 19:59:05,758 - mmdet3d - INFO - ===> mIoU ignores classes: construction_vehicle, trailer, other_flat
# 2026-06-30 19:59:05,758 - mmdet3d - INFO - ===> others - IoU = 72.31
# 2026-06-30 19:59:05,758 - mmdet3d - INFO - ===> barrier - IoU = 73.79
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> bicycle - IoU = 30.07
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> bus - IoU = 66.95
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> car - IoU = 58.55
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> motorcycle - IoU = 19.82
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> pedestrian - IoU = 34.65
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> traffic_cone - IoU = 89.68
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> truck - IoU = 17.51
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> driveable_surface - IoU = 94.25
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> sidewalk - IoU = 88.35
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> terrain - IoU = 94.73
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> manmade - IoU = 90.37
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> vegetation - IoU = 91.12
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> empty - IoU = 99.09
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> mIoU of 1970 samples: 65.87
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> dynamic mIoU of 1970 samples: 37.92
# 2026-06-30 19:59:05,759 - mmdet3d - INFO - ===> static mIoU of 1970 samples: 86.82
# ===> geometric IoU of 1970 samples: 91.78
# {'miou': np.float64(65.87), 'geom_iou': np.float64(91.78)}
