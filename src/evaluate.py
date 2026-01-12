from argparse import ArgumentParser
from statistics import mean
from typing import List, Tuple


import shutil
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn.functional as F
from clip.model import CLIP
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import FashionIQDataset, CIRRDataset, CIRCODataset

from utils import extract_index_features, collate_fn, device, targetpad_transform
import json
import os

@torch.no_grad()
def compute_fiq_val_metrics(relative_val_dataset: FashionIQDataset, clip_model: CLIP, img2text,
                            index_features: torch.tensor,
                            index_names: List[str]):
    compose_features, target_names = generate_fiq_val_predictions(clip_model,
                                                                  img2text,
                                                                  relative_val_dataset
                                                                  )

    print(f"Compute FashionIQ {relative_val_dataset.dress_types} validation metrics")

    # Move the features to the device
    index_features = index_features.to(device)
    compose_features = compose_features.to(device)

    # Normalize the index features
    index_features = F.normalize(index_features, dim=-1).float()

    # Compute the distances and sort the results
    distances = 1 - compose_features @ index_features.T
    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(index_names)[sorted_indices]

    # Compute the ground-truth labels wrt the predictions
    labels = torch.tensor(
        sorted_index_names == np.repeat(np.array(target_names), len(index_names)).reshape(len(target_names), -1))
    assert torch.equal(torch.sum(labels, dim=-1).int(), torch.ones(len(target_names)).int())

    # Compute the metrics
    recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
    recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100

    return recall_at10, recall_at50


@torch.no_grad()
def generate_fiq_val_predictions(clip_model: CLIP, img2text, relative_val_dataset: FashionIQDataset):
    print(f"Compute FashionIQ {relative_val_dataset.dress_types} validation predictions")

    relative_val_loader = DataLoader(dataset=relative_val_dataset, batch_size=32,
                                     num_workers=8, pin_memory=True, collate_fn=collate_fn,
                                     shuffle=False)

    predicted_features_list = []
    target_names_list = []
    img2text = img2text.cuda()
    # Compute features
    for batch in tqdm(relative_val_loader):
        reference_image = batch['reference_image']
        target_names = batch['target_name']
        relative_captions = batch['relative_captions']

        # Concatenate the captions in a deterministic way
        flattened_captions: list = np.array(relative_captions).T.flatten().tolist()
        input_captions = [
            f"{flattened_captions[i].strip('.?, ').capitalize()} and {flattened_captions[i + 1].strip('.?, ')}" for
            i in range(0, len(flattened_captions), 2)]

        input_captions_reversed = [
            f"{flattened_captions[i + 1].strip('.?, ')} and {flattened_captions[i].strip('.?, ')}" for
            i in range(0, len(flattened_captions), 2)]

        reference_image = reference_image.cuda()
        # Compute the predicted features
        with torch.no_grad():
            text_img_feature = img2text.img_to_text(reference_image, clip_model, input_captions)
            text_img_feature_reversed = img2text.img_to_text(reference_image, clip_model, input_captions_reversed)

        predicted_features = F.normalize((F.normalize(text_img_feature) + F.normalize(text_img_feature_reversed)) / 2)
        predicted_features_list.append(predicted_features)
        target_names_list.extend(target_names)
    predicted_features = torch.vstack(predicted_features_list)
    return predicted_features, target_names_list


@torch.no_grad()
def fashioniq_val_retrieval(datapath, clip_model, dress_type, img2text, preprocess: callable):
    # Load the model
    clip_model = clip_model.float().eval().requires_grad_(False)
    img2text.eval()
    # Define the validation datasets and extract the index features
    classic_val_dataset = FashionIQDataset(datapath, 'val', [dress_type], 'classic', preprocess)
    index_features, index_names = extract_index_features(classic_val_dataset, clip_model)
    relative_val_dataset = FashionIQDataset(datapath, 'val', [dress_type], 'relative', preprocess)

    return compute_fiq_val_metrics(relative_val_dataset, clip_model, img2text, index_features, index_names)


# CIRR
@torch.no_grad()
def cirr_compute_val_metrics(relative_val_dataset, clip_model, img2text, index_features, index_names):
    """
    Compute the retrieval metrics on the CIRR validation set given the dataset, pseudo tokens and the reference names
    """

    # Generate the predicted features
    predicted_features, reference_names, target_names, group_members = cirr_generate_val_predictions(clip_model,
                                                                                                     img2text,
                                                                                                     relative_val_dataset)

    index_features = index_features.to(device)
    predicted_features = predicted_features.to(device)

    # Normalize the index features
    index_features = F.normalize(index_features, dim=-1).float()

    # Compute the distances and sort the results
    distances = 1 - predicted_features @ index_features.T
    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(index_names)[sorted_indices]

    # Delete the reference image from the results
    reference_mask = torch.tensor(
        sorted_index_names != np.repeat(np.array(reference_names), len(index_names)).reshape(len(target_names), -1))
    sorted_index_names = sorted_index_names[reference_mask].reshape(sorted_index_names.shape[0],
                                                                    sorted_index_names.shape[1] - 1)
    # Compute the ground-truth labels wrt the predictions
    labels = torch.tensor(
        sorted_index_names == np.repeat(np.array(target_names), len(index_names) - 1).reshape(len(target_names), -1))

    # Compute the subset predictions and ground-truth labels
    group_members = np.array(group_members)
    group_mask = (sorted_index_names[..., None] == group_members[:, None, :]).sum(-1).astype(bool)
    group_labels = labels[group_mask].reshape(labels.shape[0], -1)

    assert torch.equal(torch.sum(labels, dim=-1).int(), torch.ones(len(target_names)).int())
    assert torch.equal(torch.sum(group_labels, dim=-1).int(), torch.ones(len(target_names)).int())

    # Compute the metrics
    recall_at1 = (torch.sum(labels[:, :1]) / len(labels)).item() * 100
    recall_at5 = (torch.sum(labels[:, :5]) / len(labels)).item() * 100
    recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
    recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100
    group_recall_at1 = (torch.sum(group_labels[:, :1]) / len(group_labels)).item() * 100
    group_recall_at2 = (torch.sum(group_labels[:, :2]) / len(group_labels)).item() * 100
    group_recall_at3 = (torch.sum(group_labels[:, :3]) / len(group_labels)).item() * 100

    return {
        'cirr_recall_at1': recall_at1,
        'cirr_recall_at5': recall_at5,
        'cirr_recall_at10': recall_at10,
        'cirr_recall_at50': recall_at50,
        'cirr_group_recall_at1': group_recall_at1,
        'cirr_group_recall_at2': group_recall_at2,
        'cirr_group_recall_at3': group_recall_at3,
    }


@torch.no_grad()
def cirr_generate_val_predictions(clip_model, img2text, relative_val_dataset):
    # Define the dataloader
    relative_val_loader = DataLoader(dataset=relative_val_dataset, batch_size=32, num_workers=8,
                                     pin_memory=False, collate_fn=collate_fn)
    predicted_features_list = []
    target_names_list = []
    group_members_list = []
    reference_names_list = []

    for batch in tqdm(relative_val_loader):
        reference_names = batch['reference_name']
        target_names = batch['target_name']
        relative_captions = batch['relative_caption']
        group_members = batch['group_members']
        reference_image = batch['reference_image'].cuda()

        group_members = np.array(group_members).T.tolist()

        # Compute the predicted features
        with torch.no_grad():
            text_img_feature = img2text.img_to_text(reference_image, clip_model, relative_captions)

        predicted_features = F.normalize(text_img_feature)

        predicted_features_list.append(predicted_features)
        target_names_list.extend(target_names)
        group_members_list.extend(group_members)
        reference_names_list.extend(reference_names)

    predicted_features = torch.vstack(predicted_features_list)

    return predicted_features, reference_names_list, target_names_list, group_members_list


@torch.no_grad()
def cirr_val_retrieval(datapath, clip_model, img2text, preprocess):
    """
    Compute the retrieval metrics on the CIRR validation set given the pseudo tokens and the reference names
    """
    # Load the model
    clip_model = clip_model.float().eval().requires_grad_(False)
    img2text.eval()
    # Extract the index features
    classic_val_dataset = CIRRDataset(datapath, 'val', 'classic', preprocess)
    index_features, index_names = extract_index_features(classic_val_dataset, clip_model)

    # Define the relative validation dataset
    relative_val_dataset = CIRRDataset(datapath, 'val', 'relative', preprocess)

    return cirr_compute_val_metrics(relative_val_dataset, clip_model, img2text, index_features, index_names)


@torch.no_grad()
def cirr_compute_val_metrics_with_errors(relative_val_dataset, clip_model, img2text, index_features, index_names, 
                                        error_save_dir=None, fine_grained_tokens=None, _texts=None, 
                                        attr_selection_k=5, save_results_path=None):
    """
    Compute the retrieval metrics on the CIRR validation set with error case collection and custom inference
    """
    # Generate the predicted features with custom inference
    if fine_grained_tokens is not None and _texts is not None:
        print("Using custom inference mode for CIRR validation")
        predicted_features, reference_names, target_names, group_members = cirr_generate_val_predictions_custom(
            clip_model, img2text, relative_val_dataset, fine_grained_tokens, _texts, attr_selection_k
        )
    else:
        print("Using original inference mode for CIRR validation")
        predicted_features, reference_names, target_names, group_members = cirr_generate_val_predictions(
            clip_model, img2text, relative_val_dataset
        )
    
    if error_save_dir:
        img_paths_map = relative_val_dataset.name_to_relpath
        error_root = Path(error_save_dir)
        error_root.mkdir(exist_ok=True, parents=True)
        error_count = 0

    index_features = index_features.to(device)
    predicted_features = predicted_features.to(device)

    # Normalize the index features
    index_features = F.normalize(index_features, dim=-1).float()

    # Compute the distances and sort the results
    distances = 1 - predicted_features @ index_features.T
    sorted_indices = torch.argsort(distances, dim=-1).cpu()
    sorted_index_names = np.array(index_names)[sorted_indices]

    # Delete the reference image from the results
    reference_mask = torch.tensor(
        sorted_index_names != np.repeat(np.array(reference_names), len(index_names)).reshape(len(target_names), -1))
    sorted_index_names = sorted_index_names[reference_mask].reshape(sorted_index_names.shape[0],
                                                                    sorted_index_names.shape[1] - 1)
    
    # Compute the ground-truth labels wrt the predictions
    labels = torch.tensor(
        sorted_index_names == np.repeat(np.array(target_names), len(index_names) - 1).reshape(len(target_names), -1))

    # Compute the subset predictions and ground-truth labels
    max_group_size = max(len(members) for members in group_members)
    
    group_mask_list = []
    for i, members in enumerate(group_members):
        member_mask = (sorted_index_names[i][:, None] == np.array(members)[None, :]).any(axis=1)
        group_mask_list.append(member_mask)
    
    group_mask = np.array(group_mask_list)
    group_labels = labels[group_mask].reshape(labels.shape[0], -1)

    assert torch.equal(torch.sum(labels, dim=-1).int(), torch.ones(len(target_names)).int())

    if error_save_dir:
        for idx, (reference_name, target_name, query_sorted_names, query_labels) in enumerate(zip(
                reference_names, target_names, sorted_index_names, labels)):
            
            top10_contains_target = bool(torch.sum(query_labels[:10]))
            if not top10_contains_target:
                error_count += 1
                
                query_triplet = relative_val_dataset.triplets[idx]
                pair_id = query_triplet.get('pairid', idx)
                
                error_dir = error_root / f"error_{error_count}_{pair_id}"
                error_dir.mkdir(exist_ok=True)
                
                error_info = {
                    "pair_id": pair_id,
                    "dataset_index": idx,
                    "error_count": error_count,
                    "reference_name": reference_name,
                    "target_name": target_name,
                    "relative_caption": query_triplet['caption'],
                    "group_members": query_triplet['img_set']['members'],
                    "top10_results": query_sorted_names[:10].tolist(),
                    "top10_contains_target": top10_contains_target,
                    "target_rank": int(torch.nonzero(query_labels).squeeze()) + 1 if torch.sum(query_labels) > 0 else -1,
                    "all_ranks": {
                        "recall_at1": bool(torch.sum(query_labels[:1])),
                        "recall_at5": bool(torch.sum(query_labels[:5])),
                        "recall_at10": bool(torch.sum(query_labels[:10])),
                        "recall_at50": bool(torch.sum(query_labels[:50]))
                    },
                    "inference_mode": "custom" if (fine_grained_tokens is not None and _texts is not None) else "original"
                }
                
                if fine_grained_tokens is not None and _texts is not None and idx < len(fine_grained_tokens):
                    error_info.update({
                        "fine_grained_token": fine_grained_tokens[idx],
                        "Target_text": _texts[idx]
                    })
                
                with open(error_dir / "error_info.json", 'w') as f:
                    json.dump(error_info, f, indent=2)

                ref_target_dir = error_dir / "reference_and_target"
                ref_target_dir.mkdir(exist_ok=True)
                
                ref_path = relative_val_dataset.dataset_path / img_paths_map[reference_name]
                if ref_path.exists():
                    shutil.copyfile(ref_path, ref_target_dir / f"reference_{reference_name}.jpg")
                
                target_path = relative_val_dataset.dataset_path / img_paths_map[target_name]
                if target_path.exists():
                    shutil.copyfile(target_path, ref_target_dir / f"target_{target_name}.jpg")

                top10_dir = error_dir / "top10_results"
                top10_dir.mkdir(exist_ok=True)
                
                for i, result_name in enumerate(query_sorted_names[:10]):
                    result_path = relative_val_dataset.dataset_path / img_paths_map[result_name]
                    if result_path.exists():
                        is_target = result_name == target_name
                        prefix = "TARGET_" if is_target else f"{i+1}_"
                        shutil.copyfile(result_path, top10_dir / f"{prefix}{result_name}.jpg")

                group_dir = error_dir / "group_members"
                group_dir.mkdir(exist_ok=True)
                
                for member_name in query_triplet['img_set']['members']:
                    member_path = relative_val_dataset.dataset_path / img_paths_map[member_name]
                    if member_path.exists():
                        is_target = member_name == target_name
                        prefix = "TARGET_" if is_target else ""
                        shutil.copyfile(member_path, group_dir / f"{prefix}{member_name}.jpg")
                
                print(f"Saving error sample {error_count}: error_{error_count}_{pair_id}")

        print(f"Found a total of {error_count} error samples")

    # Compute the metrics
    recall_at1 = (torch.sum(labels[:, :1]) / len(labels)).item() * 100
    recall_at5 = (torch.sum(labels[:, :5]) / len(labels)).item() * 100
    recall_at10 = (torch.sum(labels[:, :10]) / len(labels)).item() * 100
    recall_at50 = (torch.sum(labels[:, :50]) / len(labels)).item() * 100
    
    # Fix: Calculate group recall metrics
    group_recall_at1 = (torch.sum(group_labels[:, :1]) / len(group_labels)).item() * 100
    group_recall_at2 = (torch.sum(group_labels[:, :2]) / len(group_labels)).item() * 100
    group_recall_at3 = (torch.sum(group_labels[:, :3]) / len(group_labels)).item() * 100

    return {
        'cirr_recall_at1': recall_at1,
        'cirr_recall_at5': recall_at5,
        'cirr_recall_at10': recall_at10,
        'cirr_recall_at50': recall_at50,
        'cirr_group_recall_at1': group_recall_at1,
        'cirr_group_recall_at2': group_recall_at2,
        'cirr_group_recall_at3': group_recall_at3,
        'total_errors': error_count if error_save_dir else 0
    }

@torch.no_grad()
def cirr_generate_val_predictions_custom(clip_model, img2text, relative_val_dataset, 
                                       fine_grained_tokens, _texts, attr_selection_k):
    """
    Custom validation predictions for CIRR using fine-grained tokens and Target texts
    """
    # Define the dataloader
    relative_val_loader = DataLoader(dataset=relative_val_dataset, batch_size=32, num_workers=8,
                                     pin_memory=False, collate_fn=collate_fn)
    predicted_features_list = []
    target_names_list = []
    group_members_list = []
    reference_names_list = []

    for batch_idx, batch in enumerate(tqdm(relative_val_loader)):
        reference_names = batch['reference_name']
        target_names = batch['target_name']
        group_members = batch['group_members']
        reference_image = batch['reference_image'].cuda()

        # Fix: Use group_members directly, do not transpose
        # group_members = np.array(group_members).T.tolist()

        # Get fine_grained_tokens and _texts corresponding to the current batch
        batch_fine_grained = fine_grained_tokens[batch_idx * 32: (batch_idx + 1) * 32]
        batch_Target = _texts[batch_idx * 32: (batch_idx + 1) * 32]

        # Clean text data
        cleaned_Target = []
        for item in batch_Target:
            try:
                text = str(item).strip()
                if text.lower() in ["nan", "none", ""]:
                    text = "a photo"
                text = text if text else "a photo"
            except Exception as e:
                text = "a photo"
            cleaned_Target.append(text)

        # Compute the predicted features using custom method
        with torch.no_grad():
            text_img_feature = img2text.img_to_text_custom(
                img=reference_image,
                clip_model=clip_model,
                fine_grained_tokens=batch_fine_grained,
                _texts=cleaned_Target,
                k=attr_selection_k
            )

        predicted_features = F.normalize(text_img_feature)

        predicted_features_list.append(predicted_features)
        target_names_list.extend(target_names)
        group_members_list.extend(group_members)  # Add directly, do not transpose
        reference_names_list.extend(reference_names)

    predicted_features = torch.vstack(predicted_features_list)

    return predicted_features, reference_names_list, target_names_list, group_members_list

@torch.no_grad()
def cirr_val_retrieval_with_errors(datapath, clip_model, img2text, preprocess, error_save_dir=None,
                                  merged_responses_path=None, attr_selection_k=5, save_results_path=None):
    """
    Compute the retrieval metrics on the CIRR validation set with error case collection and custom inference
    """
    # Load the model
    clip_model = clip_model.float().eval().requires_grad_(False)
    img2text.eval()
    
    # Extract the index features
    classic_val_dataset = CIRRDataset(datapath, 'val', 'classic', preprocess)
    index_features, index_names = extract_index_features(classic_val_dataset, clip_model)

    # Define the relative validation dataset
    relative_val_dataset = CIRRDataset(datapath, 'val', 'relative', preprocess)

    # Check if custom inference mode is used
    fine_grained_tokens = None
    _texts = None
    
    if merged_responses_path and os.path.exists(merged_responses_path):
        print(f"Loading merged responses from {merged_responses_path}")
        import pandas as pd
        merged_responses = pd.read_csv(merged_responses_path, sep='\t')
        fine_grained_tokens = merged_responses['Fine grained token'].tolist()
        _texts = merged_responses['Target'].tolist()
        print(f"Loaded {len(fine_grained_tokens)} fine-grained tokens and {len(_texts)} Target texts")
    else:
        print("Using original inference mode (no merged_responses_path provided)")

    return cirr_compute_val_metrics_with_errors(
        relative_val_dataset, 
        clip_model, 
        img2text, 
        index_features, 
        index_names,
        error_save_dir,
        fine_grained_tokens=fine_grained_tokens,
        _texts=_texts,
        attr_selection_k=attr_selection_k,
        save_results_path=save_results_path
    )

# CIRCO
"""
    Extend original function, adding error sample collection and custom inference parameters
    error_save_dir: directory to save error samples
    """
@torch.no_grad()
def circo_compute_val_metrics(relative_val_dataset, clip_model, img2text, index_features, index_names, 
                             error_save_dir=None, fine_grained_tokens=None, _texts=None, attr_selection_k=5,
                             save_results_path=None):  # New parameter
    """
    Extend original function, adding error sample collection and custom inference parameters
    error_save_dir: directory to save error samples
    save_results_path: path to save all inference results
    """
    # Generate predicted features (passing custom inference parameters)
    predicted_features, target_names, gts_img_ids = circo_generate_val_predictions(
        clip_model, img2text, relative_val_dataset,
        fine_grained_tokens=fine_grained_tokens,
        _texts=_texts,
        attr_selection_k=attr_selection_k
    )
    
    # Prepare image path mapping (for copying images)
    img_paths_map = {
        str(img_id).split('.')[0]: path  # Remove extension, keep ID consistent
        for img_id, path in zip(relative_val_dataset.img_ids, relative_val_dataset.img_paths)
    }
    
    # Create main directory for saving errors
    if error_save_dir:
        error_root = Path(error_save_dir)
        error_root.mkdir(exist_ok=True, parents=True)
        error_count = 0  # Error sample counter

    # New: Prepare to save all inference results
    all_results = []
    ap_at5 = []
    ap_at10 = []
    ap_at25 = []
    ap_at50 = []

    # Move features to device
    index_features = index_features.to(device)
    predicted_features = predicted_features.to(device)

    # Normalize features
    index_features = F.normalize(index_features.float())

    for idx, (predicted_feature, target_name, gt_img_ids) in enumerate(tqdm(zip(
            predicted_features, target_names, gts_img_ids))):
        # Process GT image IDs, remove empty strings
        gt_img_ids = np.array(gt_img_ids)[np.array(gt_img_ids) != '']
        
        if target_name not in gt_img_ids:
            print(f"Warning: target_name {target_name} of sample {idx} is not in gt_img_ids")
        
        # Compute similarity and sort
        similarity = predicted_feature @ index_features.T
        sorted_indices = torch.topk(similarity, dim=-1, k=50).indices.cpu()
        sorted_index_names = np.array(index_names)[sorted_indices]
        
        # Compute relevant metrics
        map_labels = torch.tensor(np.isin(sorted_index_names, gt_img_ids), dtype=torch.uint8)
        precisions = torch.cumsum(map_labels, dim=0) * map_labels
        precisions = precisions / torch.arange(1, map_labels.shape[0] + 1)

        ap_at5.append(float(torch.sum(precisions[:5]) / min(len(gt_img_ids), 5)))
        ap_at10.append(float(torch.sum(precisions[:10]) / min(len(gt_img_ids), 10)))
        ap_at25.append(float(torch.sum(precisions[:25]) / min(len(gt_img_ids), 25)))
        ap_at50.append(float(torch.sum(precisions[:50]) / min(len(gt_img_ids), 50)))

        # New: Save complete inference results for each query
        query_result = {
            "query_id": relative_val_dataset.annotations[idx]['id'],
            "reference_img_id": relative_val_dataset.annotations[idx]['reference_img_id'],
            "target_img_id": relative_val_dataset.annotations[idx]['target_img_id'],
            "relative_caption": relative_val_dataset.annotations[idx]['relative_caption'],
            "shared_concept": relative_val_dataset.annotations[idx]['shared_concept'],
            "gt_img_ids": gt_img_ids.tolist(),
            "top50_results": sorted_index_names.tolist(),
            "top50_contains_target": bool(torch.sum(map_labels[:50])),
            "ap_at5": float(torch.sum(precisions[:5]) / min(len(gt_img_ids), 5)),
            "ap_at10": float(torch.sum(precisions[:10]) / min(len(gt_img_ids), 10)),
            "ap_at25": float(torch.sum(precisions[:25]) / min(len(gt_img_ids), 25)),
            "ap_at50": float(torch.sum(precisions[:50]) / min(len(gt_img_ids), 50))
        }
        all_results.append(query_result)

        # Check if it is an error sample (no GT in top50)
        top50_contains_gt = torch.sum(map_labels[:50]) > 0
        if not top50_contains_gt and error_save_dir:
            error_count += 1
            # Create folder for current error sample
            query_annotation = relative_val_dataset.annotations[idx]
            error_dir = error_root / f"error_{error_count}_{query_annotation['id']}"
            error_dir.mkdir(exist_ok=True)

            # Save error info
            error_info = {
                "query_id": query_annotation['id'],
                "reference_img_id": query_annotation['reference_img_id'],
                "target_img_id": query_annotation['target_img_id'],
                "relative_caption": query_annotation['relative_caption'],
                "shared_concept": query_annotation['shared_concept'],
                "gt_img_ids": gt_img_ids.tolist(),
                "semantic_aspects": query_annotation.get('semantic_aspects', []),
                "top5_results": sorted_index_names[:5].tolist(),
                "top50_contains_target": bool(torch.sum(map_labels[:50]))
            }
            
            with open(error_dir / "error_info.json", 'w') as f:
                json.dump(error_info, f, indent=2)

            # Copy images (original logic)
            gt_dir = error_dir / "ground_truth"
            copy_images(gt_img_ids, img_paths_map, gt_dir)

            top5_dir = error_dir / "top5_results"
            copy_images(sorted_index_names[:5], img_paths_map, top5_dir)

            ref_target_dir = error_dir / "reference_and_target"
            copy_images([query_annotation['reference_img_id']], img_paths_map, ref_target_dir)
            copy_images([query_annotation['target_img_id']], img_paths_map, ref_target_dir)

    # Compute and return metrics
    map_at5 = np.mean(ap_at5) * 100
    map_at10 = np.mean(ap_at10) * 100
    map_at25 = np.mean(ap_at25) * 100
    map_at50 = np.mean(ap_at50) * 100

    # New: Save all inference results to JSON file
    if save_results_path:
        results_dict = {
            "metrics": {
                'circo_map_at5': map_at5,
                'circo_map_at10': map_at10,
                'circo_map_at25': map_at25,
                'circo_map_at50': map_at50,
            },
            "all_results": all_results
        }
        
        # Ensure directory exists
        save_path = Path(save_results_path)
        save_path.parent.mkdir(exist_ok=True, parents=True)
        
        with open(save_path, 'w') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        
        print(f"All inference results saved to: {save_results_path}")

    return {
        'circo_map_at5': map_at5,
        'circo_map_at10': map_at10,
        'circo_map_at25': map_at25,
        'circo_map_at50': map_at50,
    }

@torch.no_grad()
def circo_generate_val_predictions(clip_model, img2text, relative_val_dataset, fine_grained_tokens=None, _texts=None, attr_selection_k=5):
    """
    Modified CIRCO validation prediction generation function, supporting custom inference mode
    """
    # Create the data loader
    relative_val_loader = DataLoader(dataset=relative_val_dataset, batch_size=32, num_workers=8,
                                     pin_memory=False, collate_fn=collate_fn, shuffle=False)

    predicted_features_list = []
    target_names_list = []
    gts_img_ids_list = []

    # Check if using custom inference mode
    use_custom_inference = (fine_grained_tokens is not None and _texts is not None)
    
    if use_custom_inference:
        print("Using custom inference mode for CIRCO validation")
    else:
        print("Using original inference mode for CIRCO validation")

    # Compute the features
    for batch_idx, batch in enumerate(tqdm(relative_val_loader)):
        reference_names = batch['reference_name']
        target_names = batch['target_name']
        gt_img_ids = batch['gt_img_ids']
        reference_image = batch['reference_image'].cuda()

        # gt_img_ids = np.array(gt_img_ids).T.tolist()
        gt_img_ids = [ids for ids in gt_img_ids] 

        # Compute the predicted features
        with torch.no_grad():
            if use_custom_inference:
                # Custom inference mode: Use Target text and attribute pseudo-tokens
                # Get fine_grained_tokens and _texts corresponding to the current batch
                batch_fine_grained = fine_grained_tokens[batch_idx * 32: (batch_idx + 1) * 32]
                batch_Target = _texts[batch_idx * 32: (batch_idx + 1) * 32]
                
                # Clean text data
                cleaned_Target = []
                for item in batch_Target:
                    try:
                        text = str(item).strip()
                        if text.lower() in ["nan", "none", ""]:
                            text = "a photo"
                        text = text if text else "a photo"
                    except Exception as e:
                        text = "a photo"
                    cleaned_Target.append(text)
                
                # Use custom inference method
                text_img_feature = img2text.img_to_text_custom(
                    img=reference_image,
                    clip_model=clip_model,
                    fine_grained_tokens=batch_fine_grained,
                    _texts=cleaned_Target,
                    k=attr_selection_k
                )
            else:
                # Original inference mode: Use relative captions
                relative_captions = batch['relative_caption']
                text_img_feature = img2text.img_to_text(reference_image, clip_model, relative_captions)

        predicted_feature = F.normalize(text_img_feature)

        predicted_features_list.append(predicted_feature)
        target_names_list.extend(target_names)
        gts_img_ids_list.extend(gt_img_ids)

    predicted_features = torch.vstack(predicted_features_list)

    return predicted_features, target_names_list, gts_img_ids_list


@torch.no_grad()
def circo_val_retrieval(datapath, clip_model, img2text, preprocess, error_save_dir=None, 
                       merged_responses_path=None, attr_selection_k=5, save_results_path=None):  # New parameter
    """
    Compute retrieval metrics on CIRCO validation set
    Add custom inference related parameters
    """
    # Load model
    clip_model = clip_model.float().eval()
    img2text.eval()

    # Extract index features
    classic_val_dataset = CIRCODataset(datapath, 'val', 'classic', preprocess)
    index_features, index_names = extract_index_features(classic_val_dataset, clip_model)

    # Define relative validation dataset
    relative_val_dataset = CIRCODataset(datapath, 'val', 'relative', preprocess)

    # Check if using custom inference mode
    fine_grained_tokens = None
    _texts = None
    
    if merged_responses_path and os.path.exists(merged_responses_path):
        print(f"Loading merged responses from {merged_responses_path}")
        import pandas as pd
        merged_responses = pd.read_csv(merged_responses_path, sep='\t')
        fine_grained_tokens = merged_responses['Fine grained token'].tolist()
        _texts = merged_responses['Target'].tolist()
        print(f"Loaded {len(fine_grained_tokens)} fine-grained tokens and {len(_texts)} Target texts")
    else:
        print("Using original inference mode (no merged_responses_path provided)")

    return circo_compute_val_metrics(
        relative_val_dataset, 
        clip_model, 
        img2text, 
        index_features, 
        index_names,
        error_save_dir,
        fine_grained_tokens=fine_grained_tokens,
        _texts=_texts,
        attr_selection_k=attr_selection_k,
        save_results_path=save_results_path  # Pass new parameter
    )

def copy_images(img_ids, img_paths_map, dest_dir):
    """Copy images to target directory"""
    dest_dir.mkdir(exist_ok=True)
    for img_id in img_ids:
        if str(img_id) in img_paths_map:
            src_path = img_paths_map[str(img_id)]
            dest_path = dest_dir / f"{img_id}.jpg"
            shutil.copyfile(src_path, dest_path)

def main():
    global preprocess
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=['cirr', 'fashioniq', 'circo'], default="fashioniq",
                        help="Dataset to use")
    # test dataset path
    parser.add_argument('--Fashion_IQ_path', type=str, default="/data/FashionIQ/")
    parser.add_argument('--CIRR_path', type=str, default="/data/CIRR/")
    parser.add_argument('--CIRCO_path', type=str, default="/data/CIRCO/")

    parser.add_argument('--preprocess_type', type=str, default="targetpad")
    parser.add_argument("--save_path", type=str, default="./save_path")
    parser.add_argument("--model_path", type=str, default="./save_model/FTI4CIR_model.pth")
    parser.add_argument('--clip_model_name', type=str, default='ViT-L/14')
    
    parser.add_argument("--error_save_dir", type=str, default=None, 
                        help="Directory to save retrieval error cases (for CIRCO only)")
    
        # New arguments: Custom inference related
    parser.add_argument('--use_custom_inference', action='store_true', 
                        help="Use custom inference mode")
    parser.add_argument('--merged_responses_path', type=str, default="", 
                        help="Path to merged_responses.csv")
    parser.add_argument('--attr_selection_k', type=int, default=5, 
                        help="Number of attributes to select by similarity")

    args = parser.parse_args()

    # load clip and preprocess
    clip_model, clip_preprocess = clip.load(args.clip_model_name, device=device, jit=False)
    clip_model = clip_model.eval().float()

    # Define the preprocess function
    if args.preprocess_type == "clip":
        preprocess = clip_preprocess
        print('CLIP default preprocess pipeline is used for training')
    elif args.preprocess_type == "targetpad":
        preprocess = targetpad_transform(1.25, clip_model.visual.input_resolution)
        print(f'Target pad  preprocess pipeline is used for training')

    # load img2text model
    img2text = torch.load(args.model_path)
    img2text.eval()

        # If using custom inference mode, modify model behavior
    if args.use_custom_inference:
        img2text.use_similarity_filter = False
        img2text.use_ortho_loss = False
        img2text.use_reg_loss = False

    if args.dataset.lower() == 'fashioniq':
        average_recall10_list = []
        average_recall50_list = []

        shirt_recallat10, shirt_recallat50 = fashioniq_val_retrieval(args.Fashion_IQ_path, clip_model,
                                                                     'shirt', img2text, preprocess)
        average_recall10_list.append(shirt_recallat10)
        average_recall50_list.append(shirt_recallat50)

        dress_recallat10, dress_recallat50 = fashioniq_val_retrieval(args.Fashion_IQ_path, clip_model,
                                                                     'dress', img2text, preprocess)
        average_recall10_list.append(dress_recallat10)
        average_recall50_list.append(dress_recallat50)

        toptee_recallat10, toptee_recallat50 = fashioniq_val_retrieval(args.Fashion_IQ_path, clip_model,
                                                                       'toptee', img2text, preprocess)
        average_recall10_list.append(toptee_recallat10)
        average_recall50_list.append(toptee_recallat50)

        metrics = {"dress_10": dress_recallat10, "dress_50": dress_recallat50,
                   "shirt_10": shirt_recallat10, "shirt_50": shirt_recallat50,
                   "toptee_10": toptee_recallat10, "toptee_50": toptee_recallat50,
                   "average_10": mean(average_recall10_list), "average_50": mean(average_recall50_list)}
        print(metrics)
    elif args.dataset.lower() == 'cirr':
        # metrics = cirr_val_retrieval(args.CIRR_path, clip_model, img2text, preprocess)
        # print(metrics)
        error_save_dir = args.error_save_dir or os.path.join(args.save_path, "errors")
        save_results_path = os.path.join(args.save_path, "all_inference_results.json")
        
        # Pass appropriate parameters based on whether custom inference mode is used
        if args.use_custom_inference:
            metrics = cirr_val_retrieval_with_errors(
                args.CIRR_path, clip_model, img2text, preprocess, error_save_dir,
                merged_responses_path=args.merged_responses_path,
                attr_selection_k=args.attr_selection_k,
                save_results_path=save_results_path
            )
        else:
            metrics = cirr_val_retrieval_with_errors(
                args.CIRR_path, clip_model, img2text, preprocess, error_save_dir
            )
        print(metrics)
    elif args.dataset.lower() == 'circo':
        error_save_dir = args.error_save_dir or os.path.join(args.save_path, "errors")
        save_results_path = os.path.join(args.save_path, "all_inference_results.json")

        
        # Pass appropriate parameters based on whether custom inference mode is used
        if args.use_custom_inference:
            metrics = circo_val_retrieval(
                args.CIRCO_path, clip_model, img2text, preprocess, error_save_dir,
                merged_responses_path=args.merged_responses_path,
                attr_selection_k=args.attr_selection_k,
                save_results_path=save_results_path
            )
        else:
            metrics = circo_val_retrieval(
                args.CIRCO_path, clip_model, img2text, preprocess, error_save_dir
            )
        print(metrics)
    else:
        raise ValueError("Dataset should be either 'CIRR' or 'FashionIQ' or CIRCO'")


if __name__ == '__main__':
    main()
