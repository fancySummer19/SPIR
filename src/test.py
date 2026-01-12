import os
from argparse import ArgumentParser
import clip
import torch
import generate_test_json
import pandas as pd
from dataset import FashionIQDataset, CIRRDataset, CIRCODataset

from utils import extract_index_features, device, targetpad_transform, save_dict_to_json
import evaluate


def main():
    parser = ArgumentParser()
    parser.add_argument("--dataset", type=str, choices=['cirr', 'fashioniq', 'circo'], default="fashioniq",
                        help="Dataset to use")
    # test dataset path
    parser.add_argument('--Fashion_IQ_path', type=str, default="/data/FashionIQ/")
    parser.add_argument('--CIRR_path', type=str, default="/data/CIRR/")
    parser.add_argument('--CIRCO_path', type=str, default="/data/CIRCO/")

    parser.add_argument('--preprocess_type', type=str, default="targetpad")
    parser.add_argument("--save_path", type=str, default="./save_model")
    parser.add_argument("--model_path", type=str, default="./save_model/FTI4CIR_model.pth")
    parser.add_argument('--clip_model_name', type=str, default='ViT-L/14')
    parser.add_argument('--use_custom_inference', action='store_true', help="Use custom inference mode")
    parser.add_argument('--merged_responses_path', type=str, default="", help="Path to merged_responses.csv")
    parser.add_argument('--attr_selection_k', type=int, default=20, help="Number of attributes to select by similarity")

    parser.add_argument('--fashion_dress_type', type=str, default="dress", choices=['dress', 'shirt', 'toptee'], help="Fashion-IQ dress type for custom inference")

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

    # merged_responses.csv
    if args.use_custom_inference:
        if not args.merged_responses_path:
            raise ValueError("merged_responses_path is required for custom inference")
        
        print(f"Loading merged responses from {args.merged_responses_path}")
        merged_responses = pd.read_csv(args.merged_responses_path, sep='\t')
        fine_grained_tokens = merged_responses['Fine grained token'].tolist()
        target_texts = merged_responses['Target'].tolist()
        
        print(f"Loaded {len(fine_grained_tokens)} fine-grained tokens and {len(target_texts)} Target texts")

    # load dataset
    if args.dataset.lower() == 'fashioniq':
        # Extract the index features
        classic_val_dataset = FashionIQDataset(args.Fashion_IQ_path, 'val', [args.fashion_dress_type], 'classic', preprocess)
        index_features, index_names = extract_index_features(classic_val_dataset, clip_model)
        # Define the relative validation dataset
        relative_val_dataset = FashionIQDataset(args.Fashion_IQ_path, 'val', [args.fashion_dress_type], 'relative', preprocess)
        
    elif args.dataset.lower() == 'cirr':
        # Extract the index features
        classic_test_dataset = CIRRDataset(args.CIRR_path, 'test', 'classic', preprocess)
        index_features, index_names = extract_index_features(classic_test_dataset, clip_model)
        relative_test_dataset = CIRRDataset(args.CIRR_path, 'test', 'relative', preprocess)
    elif args.dataset.lower() == 'circo':
        # Extract the index features
        classic_test_dataset = CIRCODataset(args.CIRCO_path, 'test', 'classic', preprocess)
        index_features, index_names = extract_index_features(classic_test_dataset, clip_model)
        # Define the relative validation dataset
        relative_test_dataset = CIRCODataset(args.CIRCO_path, 'test', 'relative', preprocess)
    else:
        raise ValueError("Dataset not supported")

    # load the model
    img2text = torch.load(args.model_path)
    img2text.eval()
    
    if args.use_custom_inference:
        img2text.use_similarity_filter = False
        img2text.use_ortho_loss = False
        img2text.use_reg_loss = False

    # load dataset
    if args.dataset.lower() == 'fashioniq':
        if args.use_custom_inference:
            from generate_test_json import compute_fiq_val_metrics_custom
            
            recall_at10, recall_at50 = compute_fiq_val_metrics_custom(
                relative_val_dataset, clip_model, img2text, index_features, index_names,
                fine_grained_tokens, target_texts, args.attr_selection_k
            )
            
            metrics = {
                f"{args.fashion_dress_type}_recall_at10": recall_at10,
                f"{args.fashion_dress_type}_recall_at50": recall_at50
            }
            
            print(f"Fashion-IQ {args.fashion_dress_type} Custom Inference Results:")
            print(f"Recall@10: {recall_at10:.2f}%")
            print(f"Recall@50: {recall_at50:.2f}%")
            
            fiq_json_path = os.path.join(args.save_path, f"metrics_fashioniq_{args.fashion_dress_type}_custom.json")
            save_dict_to_json(metrics, fiq_json_path)
            
        else:
            recall_at10, recall_at50 = evaluate.compute_fiq_val_metrics(
                relative_val_dataset, clip_model, img2text, index_features, index_names
            )
            
            metrics = {
                f"{args.fashion_dress_type}_recall_at10": recall_at10,
                f"{args.fashion_dress_type}_recall_at50": recall_at50
            }
            
            # Validation CSV logging
            fiq_json_path = os.path.join(args.save_path, f"metrics_fashioniq_{args.fashion_dress_type}.json")
            save_dict_to_json(metrics, fiq_json_path)


    elif args.dataset.lower() == 'cirr':
        if args.use_custom_inference:
            from generate_test_json import cirr_generate_test_predictions_custom,cirr_generate_test_submission_file_custom
            
            predicted_features, reference_names, pairs_id, group_members = \
                cirr_generate_test_predictions_custom(
                    clip_model, img2text, relative_test_dataset, 
                    fine_grained_tokens, target_texts, args.attr_selection_k
                )
            
            generate_test_json.cirr_generate_test_submission_file_custom(
                predicted_features, reference_names, pairs_id, group_members,
                index_features, index_names, f"cirr_custom", args.save_path
            )
        else:
            generate_test_json.cirr_generate_test_submission_file(img2text, clip_model, index_features, index_names,
                                                                  relative_test_dataset,
                                                                  f"cirr", args.save_path)

    elif args.dataset.lower() == 'circo':
        if args.use_custom_inference:
            from generate_test_json import circo_generate_test_predictions_custom,circo_generate_test_submission_file_custom
            
            predicted_features, query_ids = circo_generate_test_predictions_custom(
                clip_model, img2text, relative_test_dataset,
                fine_grained_tokens, target_texts, args.attr_selection_k
            )
            
            generate_test_json.circo_generate_test_submission_file_custom(
                predicted_features, query_ids, index_features, index_names,
                f"circo_custom", args.save_path
            )
        else:
            generate_test_json.circo_generate_test_submission_file(img2text, clip_model, index_features,
                                                                   index_names,
                                                                   relative_test_dataset,
                                                                   f"circo", args.save_path)


if __name__ == '__main__':
    main()