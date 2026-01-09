import torch
import torch.nn as nn
import clip
import torch.nn.functional as F
import MHTransformer
from utils import get_img_patch_feats, contrastive_loss, token_replace, compose_text_with_pseudo_tokens


class Phi(nn.Module):
    """
    Textual Inversion Phi network.
    Takes as input the visual features of an image and outputs the pseudo-word token embedding.
    简单的 MLP 网络，用于将视觉特征映射到文本 token 空间
    """

    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.layers(x)


class IMG2TEXT(nn.Module):
    """
        Pseudo-word mapping network, we simply named IMG2TEXT.
    """

    def __init__(self, img_patch_dim, token_feat, phi_s, phi_a, num_k, hy_regLoss, temperature, tf_layer,
                 tf_head, topk, epsilon, use_similarity_filter=True, use_ortho_loss=True, use_reg_loss=True,
                 use_dual_loss=False, dual_loss_weight=1):
        super().__init__()
        self.num_k = num_k
        self.topk = topk
        self.epsilon = epsilon
        self.phi_s = phi_s
        self.phi_a = phi_a
        self.hy_regLoss = hy_regLoss
        self.temperature = temperature
        self.local_atte_fc = nn.Sequential(nn.Linear(img_patch_dim, token_feat), nn.Sigmoid())
        self.cosine_criterion = nn.CosineEmbeddingLoss()
        self.criterion_target = torch.as_tensor([1])
        self.ortho_loss = torch.nn.MSELoss()
        self.transformer = MHTransformer.Transformer(dim_self=img_patch_dim, num_heads=tf_head, dim_ref=img_patch_dim,
                                                     num_layers=tf_layer)
        self.templates = nn.Parameter(torch.randn(1, num_k, img_patch_dim))
        self.use_similarity_filter = use_similarity_filter
        self.use_ortho_loss = use_ortho_loss
        self.use_reg_loss = use_reg_loss
        self.compose_text_with_pseudo_tokens = compose_text_with_pseudo_tokens
        self.use_dual_loss = use_dual_loss
        self.dual_loss_weight = dual_loss_weight



    # Extract attribute features using Transformers
    def get_latent_local_attributes_feats(self, featuremap):
        batch_size = featuremap.shape[0]
        feature_dim = featuremap.shape[2]

        initial_templates = self.templates.expand(batch_size, self.num_k, feature_dim)
        cat_feature = torch.cat([initial_templates, featuremap], dim=1)
        latent_local_feats = self.transformer(cat_feature, mask=None)[:, :self.num_k, :]
        latent_local_feats = self.local_atte_fc(latent_local_feats)

        return latent_local_feats
    
    # Get all local features without filtering for similarity
    def get_all_local_attributes_feats(self, featuremap):
        """
        获取所有局部属性特征，不进行相似度筛选
        """
        batch_size = featuremap.shape[0]
        feature_dim = featuremap.shape[2]

        initial_templates = self.templates.expand(batch_size, self.num_k, feature_dim)
        cat_feature = torch.cat([initial_templates, featuremap], dim=1)
        latent_local_feats = self.transformer(cat_feature, mask=None)[:, :self.num_k, :]
        latent_local_feats = self.local_atte_fc(latent_local_feats)

        return F.normalize(latent_local_feats, dim=-1)

    # Select attributes based on fine-grained target text similarity
    def select_attributes_by_text_similarity(self, img_attr_tokens, target_texts, clip_model, k=1):
        """
        根据目标文本相似度选择属性
        """

        target_texts = [str(text) if not isinstance(text, str) else text for text in target_texts]
        
        batch_size = img_attr_tokens.shape[0]
        selected_attrs = []
        selected_indices = []
        
        # 编码目标文本
        with torch.no_grad():
            target_tokens = clip.tokenize(target_texts, truncate=True).to(img_attr_tokens.device)
            target_features = clip_model.encode_text(target_tokens)
            target_features = F.normalize(target_features, dim=-1)
        
        # 对每个样本选择最相似的k个属性
        for i in range(batch_size):
            # 计算属性token与目标文本的相似度
            attr_features = img_attr_tokens[i]  # [num_k, dim]
            similarities = attr_features @ target_features[i].unsqueeze(1)  # [num_k, 1]
            similarities = similarities.squeeze(1)  # [num_k]
            
            # 选择top-k相似的属性
            _, topk_indices = torch.topk(similarities, k=min(k, self.num_k))
            selected_attrs.append(img_attr_tokens[i, topk_indices])
            selected_indices.append(topk_indices)
        
        return torch.stack(selected_attrs), selected_indices

    def img_to_text_custom(self, img, clip_model, fine_grained_tokens, osrcir_texts, k=5):
        """
        自定义推理方法，当fine_grained_tokens为"none"时直接使用osrcir文本
        """
        with torch.no_grad():
            # 提取特征
            img_global_feat = clip_model.encode_image(img)
            img_patch_feats = get_img_patch_feats(img, clip_model)
            
            # 获取所有局部属性特征
            img_all_local_feats = self.get_all_local_attributes_feats(img_patch_feats)
            img_attr_tokens = self.phi_a(img_all_local_feats)
            
            # 筛选出fine_grained_tokens不是"none"的样本索引
            valid_mask = [str(t).lower() != "none" for t in fine_grained_tokens]
            # valid_indices = torch.where(torch.tensor(valid_mask))[0]
            # invalid_indices = torch.where(~torch.tensor(valid_mask))[0]
            valid_mask_tensor = torch.tensor(valid_mask, dtype=torch.bool)  # 明确指定为布尔类型
        
            valid_indices = torch.where(valid_mask_tensor)[0]
            invalid_indices = torch.where(~valid_mask_tensor)[0]  # 现在应该可以正常工作
            # invalid_indices = torch.where(~torch.tensor(valid_mask, dtype=torch.bool))[0]

            
            # 初始化特征张量
            batch_size = img.shape[0]
            composed_features = torch.zeros(batch_size, img_global_feat.shape[1], device=img.device)
            
            # 处理有效样本（fine_grained_tokens不是"none"）
            if len(valid_indices) > 0:
                # 筛选有效样本的属性和文本
                valid_attr_tokens = img_attr_tokens[valid_indices]
                valid_fine_grained = [fine_grained_tokens[i] for i in valid_indices]
                valid_osrcir = [osrcir_texts[i] for i in valid_indices]
                
                # 根据文本相似度筛选属性
                selected_attr_tokens, _ = self.select_attributes_by_text_similarity(
                    valid_attr_tokens, valid_fine_grained, clip_model, k=k
                )
                
                # 构建并编码文本
                valid_composed = compose_text_with_pseudo_tokens(
                    selected_attr_tokens, valid_osrcir, clip_model
                )
                composed_features[valid_indices] = valid_composed
            
            # 处理无效样本（fine_grained_tokens是"none"）
            if len(invalid_indices) > 0:
                # 直接使用osrcir文本编码
                invalid_osrcir = [osrcir_texts[i] for i in invalid_indices]
                invalid_tokens = clip.tokenize(invalid_osrcir, truncate=True).to(img.device)
                invalid_features = clip_model.encode_text(invalid_tokens)
                composed_features[invalid_indices] = invalid_features
                # composed_features = (composed_features + img_global_feat) / 2 
            
            return composed_features

    def orthogonal_loss(self, img_salient_local_feats):
        # Orthogonal loss
        batch_size, length, dim = img_salient_local_feats.size()
        img_salient_local_feats = F.normalize(img_salient_local_feats, p=2, dim=-1)

        cosine_score = torch.matmul(img_salient_local_feats, img_salient_local_feats.permute(0, 2, 1))

        eye_matrix = torch.eye(length).unsqueeze(0).repeat(batch_size, 1, 1).to(img_salient_local_feats.device)

        return self.ortho_loss(cosine_score, eye_matrix)

    def cosine_loss(self, pseudo_word_based_feat, img_global_feat):
        cosine_loss = self.cosine_criterion(img_global_feat, pseudo_word_based_feat, self.criterion_target.cuda())
        return cosine_loss

    def get_templates(self, local_attr_num):
        template_list = []
        bs = len(local_attr_num)
        for i in range(bs):
            template = f"a photo of * with {'* ' * local_attr_num[i]}"
            template_list.append(template)
        templates = clip.tokenize(template_list, truncate=True).cuda(non_blocking=True)
        return templates

    def get_custom_loss(self, images, fine_grained_tokens, osrcir_texts, target_descriptions, clip_model, k=5):
        
        with torch.no_grad():
            # img_global_feat = clip_model.encode_image(images)
            img_patch_feats = get_img_patch_feats(images, clip_model)

        # 获取所有局部属性特征（不筛选）
        img_all_local_feats = self.get_all_local_attributes_feats(img_patch_feats)
        
        # 检查局部特征的范数
        # print(f"Local features norm: {img_all_local_feats.norm(dim=-1).mean().item():.6f}")
        
        # 映射到伪词标记空间
        # img_subj_token = self.phi_s(img_global_feat)
        img_attr_tokens = self.phi_a(img_all_local_feats)  # [batch_size, num_k, dim]
        
        # print(f"Attribute tokens norm Before select: {img_attr_tokens.norm(dim=-1).mean().item():.6f}")

        
        # print(f"Attribute tokens shape: {img_attr_tokens.shape}")

        # 根据目标文本相似度选择属性
        selected_attr_tokens, _ = self.select_attributes_by_text_similarity(
            img_attr_tokens, fine_grained_tokens, clip_model, k=k
        )
        
        # print(f"Selected attribute tokens shape: {selected_attr_tokens.shape}")

        # 使用筛选后的属性伪词标记构建描述并编码
        composed_features = compose_text_with_pseudo_tokens(
            selected_attr_tokens, osrcir_texts, clip_model
        )
        
        # 检查属性token的范数
        # print(f"Attribute tokens norm: {img_attr_tokens.norm(dim=-1).mean().item():.6f}")

        
        with torch.no_grad():
            target_tokens = clip.tokenize(target_descriptions, truncate=True).to(images.device)
            target_features = clip_model.encode_text(target_tokens)
            target_features = F.normalize(target_features, dim=-1)
        
            # 计算对比损失
        contrastive_loss_value = contrastive_loss(target_features, composed_features, self.temperature)
        
        # 计算正交损失（如果启用）
        ortho_loss_value = 0.0
        if self.use_ortho_loss:
            # 使用所有局部特征计算正交损失，而不仅仅是筛选后的
            ortho_loss_value = self.orthogonal_loss(img_all_local_feats)
        
        # 总损失 = 对比损失 + 正交损失
        total_loss = contrastive_loss_value + ortho_loss_value
        
        return total_loss, contrastive_loss_value, ortho_loss_value
