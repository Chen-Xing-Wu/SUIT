import torch
import torch.nn as nn
from ltr.train.dataset.HOT23 import HOT23
from ltr.train.data import processing, sampler, LTRLoader
import ltr.models.suit.suittrack as suit_models
import ltr.train.actors as actors
from ltr.train.trainers import LTRTrainer
import ltr.train.data.transforms as tfm
from ltr.train.admin.multigpu import MultiGPU
from ltr.train.admin import loading
import math
from torch.optim.lr_scheduler import LambdaLR

def freeze_model(model):
    for name, param in model.named_parameters():
        if 'backbone' not in name:
            param.requires_grad = True
            continue
        param.requires_grad = 'conv1_t' in name or 'conv2_t' in name

    for module in model.backbone.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm3d)):
            module.eval()
    return model

def get_scheduler(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(current_epoch):
        if current_epoch < warmup_epochs:
            return float(current_epoch) / float(max(1, warmup_epochs))
        else:
            return 0.5 * (1. + math.cos(math.pi * (current_epoch - warmup_epochs) / (total_epochs - warmup_epochs)))
    return LambdaLR(optimizer, lr_lambda)

def run(settings):
    # Most common settings are assigned in the settings struct
    settings.device = 'cuda'
    settings.description = 'SUIT spatial-spectral union-intersection tracker.'
    settings.batch_size = 16
    settings.num_workers = 4
    settings.multi_gpu = True
    settings.print_interval = 1
    settings.normalize_mean = [0.485, 0.456, 0.406]
    settings.normalize_std = [0.229, 0.224, 0.225]
    # settings.normalize_mean = [0.27278575,0.27952254, 0.28009502, 0.28216583, 0.28265587, 0.28417576,0.28685521,
    #                             0.28727857, 0.28794264, 0.28865369, 0.29007472, 0.29116371,0.29274766, 0.2929739,
    #                             0.29322546, 0.29299591, 0.2915221,  0.29145977,0.29047699, 0.28824998, 0.28797549,
    #                             0.28734478, 0.28662342, 0.28631776,0.28691148]
    # settings.normalize_std = [0.15897606, 0.16013011, 0.15977827, 0.16089888, 0.16105189, 0.16269106,0.16539545,
    #                         0.16649507, 0.16723785, 0.16728543, 0.16815902, 0.16928296, 0.17046535, 0.17112172, 
    #                         0.17121381, 0.17164157, 0.17125548, 0.17096767, 0.1700312,  0.16886468, 0.1688989, 
    #                         0.16942839, 0.16932187, 0.16927929, 0.17007175]
    settings.search_area_factor = 4.0
    settings.template_area_factor = 2.0
    settings.search_feature_sz = 32
    settings.template_feature_sz = 16
    settings.search_sz = settings.search_feature_sz * 8
    settings.temp_sz = settings.template_feature_sz * 8
    settings.center_jitter_factor = {'search': 3, 'template': 0}
    settings.scale_jitter_factor = {'search': 0.25, 'template': 0}

    # Transformer
    settings.position_embedding = 'sine'
    settings.hidden_dim = 256
    settings.dropout = 0.1
    settings.nheads = 8
    settings.dim_feedforward = 2048
    settings.featurefusion_layers = 4

    # Train
    settings.max_epoches = 200
    settings.spectral_loss_weight = 1.0
    settings.spectral_loss_dw = 5.0

    # Train datasets

    HOT23_train = HOT23(settings.env.hot23_dir, modality='VIS')

    # The joint augmentation transform, that is applied to the pairs jointly
    transform_joint = tfm.Transform(tfm.ToGrayscale(probability=0.05),
                                    tfm.RandomHorizontalFlip(probability=0.5))

    # The augmentation transform applied to the training set (individually to each image in the pair)
    transform_train = tfm.Transform(tfm.ToTensorAndJitter(0.2),
                                    tfm.RandomHorizontalFlip_Norm(probability=0.5),
                                    tfm.Normalize(mean=settings.normalize_mean, std=settings.normalize_std))

    # Data processing to do on the training pairs
    data_processing_train = processing.SUITProcessing(search_area_factor=settings.search_area_factor,
                                                      template_area_factor=settings.template_area_factor,
                                                      search_sz=settings.search_sz,
                                                      temp_sz=settings.temp_sz,
                                                      center_jitter_factor=settings.center_jitter_factor,
                                                      scale_jitter_factor=settings.scale_jitter_factor,
                                                      mode='sequence',
                                                      transform=transform_train,
                                                      joint_transform=transform_joint)

    # The sampler for training
    dataset_train = sampler.TransTSampler([HOT23_train], [1],
                                samples_per_epoch=1000*settings.batch_size, max_gap=100, processing=data_processing_train)

    # The loader for training
    loader_train = LTRLoader('train', dataset_train, training=True, batch_size=settings.batch_size, num_workers=settings.num_workers,
                             shuffle=True, drop_last=True, stack_dim=0, pin_memory=True)

    # Create network and actor
    model = suit_models.suit_resnet50(settings)
    try:
        pretrained_model, _ = loading.load_network('pretrain_models/suit_init.pth')
        missing_keys, unexpected_keys = model.load_state_dict(pretrained_model.state_dict(), strict=False)
        print(f"Loaded SUIT initialization. Missing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")
    except Exception as exc:
        print(f"Skip pretrained loading: {exc}")
    model = freeze_model(model)
    

    # Wrap the network for multi GPU training
    if settings.multi_gpu:
        model = MultiGPU(model, dim=0)

    objective = suit_models.suit_loss(settings)
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_parameters_m = n_parameters / 1_000_000  
    print(f"Number of trainable parameters: {n_parameters_m:.2f}M")

    actor = actors.TranstActor(net=model, objective=objective)

    # Optimizer
    param_dicts = [
        {"params": [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": 1e-5,

        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=1e-4,
                                  weight_decay=1e-4)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 50, gamma=0.1)
    # lr_scheduler = get_scheduler(optimizer, warmup_epochs=10, total_epochs=settings.max_epoches)
    
    # Create trainer
    trainer = LTRTrainer(actor, [loader_train], optimizer, settings, lr_scheduler)

    # Run training (set fail_safe=False if you are debugging)
    trainer.train(settings.max_epoches, load_latest=False, fail_safe=False)
