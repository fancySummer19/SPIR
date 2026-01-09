import argparse
import json
import os

import clip
import numpy as np
import torch
import torch.optim as optim
from torch.cuda.amp import autocast as autocast, GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from pathlib import Path
from dataset import ImageNetDataset
from dataset import CIRCustomDataset, CC3MDataset
from utils import targetpad_transform, RunningAverage, collate_fn
from i2t_model import IMG2TEXT, Phi
from torch.utils.tensorboard import SummaryWriter


device = "cuda" if torch.cuda.is_available() else "cpu"

parser = argparse.ArgumentParser()

parser.add_argument('--optimizer', default='adam')
parser.add_argument('--clip_model_name', type=str, default='ViT-L/14')  # "ViT-L/14"
parser.add_argument('--pre_dataset', type=str, default="ImageNetDataset")  # ImageNetDataset
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--ImageNetPath', type=str, default="/data/ImageNet/")
parser.add_argument('--imgCaptionPath', type=str, default="./blip_pairs.json")

parser.add_argument('--model_dir', default='./save_model',
                    help="Directory containing params.json")
parser.add_argument('--num_workers', type=int, default=8)
parser.add_argument('--preprocess_type', type=str, default="targetpad")

parser.add_argument("--validation_frequency", default=1, type=int, help="Validation frequency expressed in epochs")
parser.add_argument("--save_training", default=True, type=bool, help="Whether save the model checkpoints or not")
parser.add_argument("--save_frequency", default=1, type=int, help="Saving frequency expressed in epochs")

parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--num_epochs', type=int, default=80)
parser.add_argument('--eps', type=float, default=1e-8)
parser.add_argument('--tf_layer', type=int, default=3)
parser.add_argument('--tf_head', type=int, default=1)
parser.add_argument('--wd', type=float, default=0.01)
parser.add_argument('--num_k', type=int, default=24)
parser.add_argument('--topk', type=int, default=12)
parser.add_argument('--epsilon', type=float, default=0.05)
parser.add_argument('--lr', type=float, default=4e-5)
parser.add_argument('--lr_decay', type=int, default=10)
parser.add_argument('--lr_div', type=float, default=0.1)
parser.add_argument('--hy_regLoss', type=float, default=1.40)
parser.add_argument('--temperature', type=float, default=0.20)
parser.add_argument('--custom_data_path', type=str, default="", help="Path to custom data.csv")
parser.add_argument('--image_root', type=str, default="", help="Root directory for images")
parser.add_argument('--use_custom_training', action='store_true', help="Use custom training mode")
parser.add_argument('--attr_selection_k', type=int, default=5, help="Number of attributes to select by similarity")
parser.add_argument('--no_similarity_filter', action='store_true', help="Disable similarity filtering")
parser.add_argument('--no_ortho_loss', action='store_true', help="Disable orthogonal loss")
parser.add_argument('--no_reg_loss', action='store_true', help="Disable regularization loss")
parser.add_argument('--use_dual_loss', action='store_true', help="Use dual loss training mode")
parser.add_argument('--dual_loss_weight', type=float, default=1, help="Weight for custom loss in dual loss mode")
parser.add_argument('--cc3m_epochs', type=int, default=0, help="Number of epochs to train with CC3M (only contrastive loss)")
parser.add_argument('--cc3m_csv_path', type=str, default="", help="Path to cc3m_train.csv (required if cc3m_epochs > 0)")
parser.add_argument('--resume_from_pretrained', action='store_true', 
                    help="Whether to resume training from a pretrained model (skip CC3M stage)")
parser.add_argument('--pretrained_model_path', type=str, default="", 
                    help="Path to pretrained model (required if resume_from_pretrained=True, e.g., CC3M 2-epoch model)")
parser.add_argument('--start_epoch', type=int, default=0, 
                    help="Start epoch for training (set to cc3m_epochs to skip CC3M stage, e.g., 2)")
parser.add_argument('--use_single_loss', action='store_true', help="Use single custom loss training mode")

args = parser.parse_args()

#test => change


def load_Clip(clip_model_name):
    clip_model, clip_preprocess = clip.load(clip_model_name, device=device, jit=False)
    clip_model = clip_model.eval().float()

    # Define the preprocess function
    if args.preprocess_type == "clip":
        preprocess = clip_preprocess
        print('CLIP default preprocess pipeline is used for training')
    elif args.preprocess_type == "targetpad":
        preprocess = targetpad_transform(1.25, clip_model.visual.input_resolution)
        print(f'Target pad  preprocess pipeline is used for training')
    else:
        raise ValueError(f"preprocess_type should be either clip or targetpad, got {args.preprocess_type}")

    return clip_model, preprocess


def create_model_and_optimizer():
    clip_model, preprocess = load_Clip(args.clip_model_name)
    phi_s = Phi(input_dim=clip_model.visual.output_dim, hidden_dim=clip_model.visual.output_dim * 4,
                output_dim=clip_model.token_embedding.embedding_dim, dropout=0.5)
    phi_a = Phi(input_dim=clip_model.visual.output_dim, hidden_dim=clip_model.visual.output_dim * 4,
                output_dim=clip_model.token_embedding.embedding_dim, dropout=0.5)
    
    if args.clip_model_name == "ViT-L/14":
        img_dim = 1024
    elif args.clip_model_name == "ViT-B/32":
        img_dim = 768
    else:
        raise ValueError(f"Unsupported CLIP model: {args.clip_model_name}")
    
    img2text = IMG2TEXT(
        img_patch_dim=img_dim,
        token_feat=clip_model.token_embedding.embedding_dim,
        phi_s=phi_s,
        phi_a=phi_a,
        num_k=args.num_k,
        hy_regLoss=args.hy_regLoss,
        temperature=args.temperature,
        tf_layer=args.tf_layer,
        tf_head=args.tf_head,
        topk=args.topk,
        epsilon=args.epsilon,
        use_similarity_filter=not args.no_similarity_filter,
        use_ortho_loss=not args.no_ortho_loss,
        use_reg_loss=not args.no_reg_loss,
        use_dual_loss=args.use_dual_loss,
        dual_loss_weight=args.dual_loss_weight,
    ).to(device, non_blocking=True)
    img2text = img2text.float()

    datasets = {}
    if args.use_single_loss:
        datasets['custom'] = CIRCustomDataset(
            csv_path=args.custom_data_path,
            image_root=args.image_root,
            preprocess=preprocess
        )
    elif args.cc3m_epochs > 0:
        datasets['cc3m'] = CC3MDataset(
            csv_path=args.cc3m_csv_path,
            image_root=args.image_root,
            preprocess=preprocess
        )
        if args.use_custom_training or args.use_dual_loss:
            datasets['custom'] = CIRCustomDataset(
                csv_path=args.custom_data_path,
                image_root=args.image_root,
                preprocess=preprocess
            )
    else:
        datasets['custom'] = CIRCustomDataset(
            csv_path=args.custom_data_path,
            image_root=args.image_root,
            preprocess=preprocess
        )
    if not datasets:
        raise ValueError("No dataset loaded: Either cc3m_epochs > 0 or use_custom_training=True is required")

    optimizer = optim.AdamW(img2text.parameters(), lr=args.lr, weight_decay=args.wd)
    
    os.makedirs(args.model_dir, exist_ok=True)
    with open(args.model_dir + '/hyperparameters.json', 'w') as f:
        json.dump(vars(args), f, sort_keys=True, indent=4)
        
        
    if args.resume_from_pretrained:
        if not args.pretrained_model_path:
            raise ValueError("pretrained_model_path is required when resume_from_pretrained=True")
        print(f"Resuming training from pretrained model: {args.pretrained_model_path}")
        pretrained_state = torch.load(args.pretrained_model_path, map_location=device)
        img2text.load_state_dict(pretrained_state.state_dict(), strict=False)
        img2text = img2text.to(device, non_blocking=True)
        print("Pretrained model loaded successfully")
        
    tensorboard_log_dir = os.path.join(args.model_dir, 'tensorboard_logs')
    os.makedirs(tensorboard_log_dir, exist_ok=True)  
    writer = SummaryWriter(log_dir=tensorboard_log_dir)
    print(f"TensorBoard SummaryWriter initialized: Logs saved to {tensorboard_log_dir}")

    return img2text, clip_model, datasets, optimizer, preprocess, writer


def train(img2text, clip_model, optimizer, dataloader, current_epoch, cc3m_epochs, writer):
    img2text.train()
    loss_avg = RunningAverage()
    
    contrastive_loss_avg = RunningAverage()
    ortho_loss_avg = RunningAverage()
    
    orig_loss_avg = RunningAverage()  
    custom_loss_avg = RunningAverage()  
    weighted_custom_loss_avg = RunningAverage()  
    with tqdm(total=len(dataloader)) as t:
        for batch_idx, batch in enumerate(dataloader):
            if not batch:
                continue
            optimizer.zero_grad()
            
            if args.use_single_loss:
                # 单一损失模式：仅使用自定义损失
                images = batch.get('reference_image').cuda(non_blocking=True)
                fine_grained_tokens = batch.get('fine_grained_token')
                osrcir_texts = batch.get('osrcir_text')
                target_descriptions = batch.get('target_description')
                
                total_loss, contrastive_loss_value, ortho_loss_value = img2text.get_custom_loss(
                    images, fine_grained_tokens, osrcir_texts, target_descriptions,
                    clip_model, k=args.attr_selection_k
                )
                original_loss = 0.0
                custom_loss = total_loss.item()
                weighted_custom_loss = total_loss.item()
                
            total_loss.backward()
            optimizer.step()

            def get_loss_value(loss):
                if isinstance(loss, torch.Tensor):
                    return loss.item() 
                else:
                    return loss  

            loss_avg.update(get_loss_value(total_loss))
            orig_loss_avg.update(get_loss_value(original_loss))
            custom_loss_avg.update(get_loss_value(custom_loss))  
            weighted_custom_loss_avg.update(get_loss_value(weighted_custom_loss))
            
            contrastive_loss_avg.update(get_loss_value(contrastive_loss_value))
            ortho_loss_avg.update(get_loss_value(ortho_loss_value))
            
            postfix_dict = {
                "epoch": current_epoch,
                "total_loss": f"{loss_avg():.3f}",
                "contrastive_loss": f"{contrastive_loss_avg():.3f}",
                "ortho_loss": f"{ortho_loss_avg():.3f}",
                "original_loss": f"{orig_loss_avg():.3f}",
                "custom_loss": f"{custom_loss_avg():.3f}",
                "w_custom_loss": f"{weighted_custom_loss_avg():.3f}",
                "stage": "CC3M" if current_epoch < args.cc3m_epochs else "Custom-DualLoss",
                "speed": f"{t.format_dict['elapsed']/(batch_idx+1):.2f}s/it"
            }
            t.set_postfix(**postfix_dict)
            t.update()
            
            global_step = current_epoch * len(dataloader) + batch_idx
            
            writer.add_scalar('Loss/Total', total_loss.item(), global_step)
            writer.add_scalar('Loss/Contrastive', get_loss_value(contrastive_loss_value), global_step)
            writer.add_scalar('Loss/Orthogonal', get_loss_value(ortho_loss_value), global_step)
            writer.add_scalar('Loss/original', get_loss_value(original_loss), global_step)
            writer.add_scalar('Loss/Type', 1 if args.use_single_loss else 0, global_step)  


def train_and_evaluate(img2text, clip_model, datasets, optimizer, preprocess, writer):
    dataloaders = {}
    if args.use_single_loss:
        if 'custom' not in datasets:
            raise RuntimeError("Custom DataLoader missing for single loss mode")
        dataloaders['custom'] = DataLoader(
            dataset=datasets['custom'], batch_size=args.batch_size, num_workers=args.num_workers,
            pin_memory=True, drop_last=False, shuffle=True, collate_fn=collate_fn
        )
    model_save_dir = os.path.join(args.model_dir, "save_model")
    os.makedirs(model_save_dir, exist_ok=True)
    print(f"Start training: Total epochs={args.num_epochs}, Start epoch={args.start_epoch}")

    for epoch in range(args.start_epoch, args.num_epochs):
        if epoch == args.lr_decay:
            for g in optimizer.param_groups:
                g['lr'] *= args.lr_div
                print(f"LR decayed to {g['lr']} at epoch {epoch}")

        if args.use_single_loss:
            current_dataloader = dataloaders['custom']
            print(f"\nEpoch {epoch}/{args.num_epochs}: Using Single Custom Loss mode")
        elif epoch < args.cc3m_epochs:
            current_dataloader = dataloaders['cc3m']
            print(f"\nEpoch {epoch}/{args.num_epochs}: Using CC3M dataset")
        else:
            current_dataloader = dataloaders['custom']
            print(f"\nEpoch {epoch}/{args.num_epochs}: Using Custom dataset (dual loss)")
        train(img2text, clip_model, optimizer, current_dataloader, epoch, args.cc3m_epochs, writer)

        if args.save_training and (epoch % args.save_frequency == 0):
            model_path = os.path.join(model_save_dir, f"model_epoch_{epoch}.pth")
            torch.save(img2text, model_path)
            print(f"Model saved to {model_path}")

    writer.close()
    print("Training finished. TensorBoard SummaryWriter closed.")

if __name__ == '__main__':
    seed = args.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)  # Numpy module.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False

    img2text, clip_model, datasets, optimizer, preprocess, writer = create_model_and_optimizer()

    train_and_evaluate(img2text, clip_model, datasets, optimizer, preprocess, writer)

