import torch
import torch.nn as nn
import torch.nn.functional as F

from ltr import model_constructor
from ltr.models.backbone.transt_backbone import build_3d_backbone
from ltr.models.loss.matcher import build_matcher
from ltr.models.neck.union_intersection_network import build_union_intersection_network
from utils import box_ops
from utils.misc import NestedTensor, accuracy, nested_tensor_from_tensor


class SUIT(nn.Module):
    """Spatial-Spectral Union-Intersection tracker."""

    def __init__(self, backbone, interaction_network, num_classes):
        super().__init__()
        hidden_dim = interaction_network.d_model
        self.backbone = backbone
        self.interaction_network = interaction_network
        self.featurefusion_network = interaction_network
        self.input_proj = nn.Conv3d(backbone.num_channels, hidden_dim, kernel_size=1)
        self.class_embed = MLP(hidden_dim, hidden_dim, num_classes + 1, 3)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

    def forward(self, search, template):
        search_features, search_pos = self._extract_features(search)
        template_features, template_pos = self._extract_features(template)

        src_search, mask_search = search_features[-1].decompose()
        src_template, mask_template = template_features[-1].decompose()
        assert mask_search is not None and mask_template is not None

        src_search = self.input_proj(src_search)
        src_template = self.input_proj(src_template)
        hs = self.interaction_network(
            src_template, mask_template, src_search, mask_search,
            template_pos[-1], search_pos[-1],
        )

        outputs_class = self.class_embed(hs)
        outputs_coord = self.bbox_embed(hs).sigmoid()
        return {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}

    def template(self, z):
        self.zf, self.pos_template = self._extract_features(z)

    def track(self, search):
        search_features, search_pos = self._extract_features(search)
        src_search, mask_search = search_features[-1].decompose()
        src_template, mask_template = self.zf[-1].decompose()
        assert mask_search is not None and mask_template is not None

        hs = self.interaction_network(
            self.input_proj(src_template), mask_template,
            self.input_proj(src_search), mask_search,
            self.pos_template[-1], search_pos[-1],
        )
        outputs_class = self.class_embed(hs)
        outputs_coord = self.bbox_embed(hs).sigmoid()
        return {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}

    def _extract_features(self, image):
        if isinstance(image, NestedTensor):
            tensor = image
        else:
            if image.ndim != 4:
                raise ValueError("Expected hyperspectral input with shape [B, Bands, H, W].")
            tensor = nested_tensor_from_tensor(image.unsqueeze(1))
        return self.backbone(tensor)


class SetCriterion(nn.Module):
    """Compute classification, box regression, and optional spectral losses."""

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,
                 spectral_dw=5.0, spectral_temperature=20.0):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        self.spectral_dw = spectral_dw
        self.spectral_temperature = spectral_temperature
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"]
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        losses = {"loss_ce": F.cross_entropy(src_logits.transpose(1, 2),
                                             target_classes, self.empty_weight)}
        if log:
            losses["class_error"] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")
        giou, iou = box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes),
        )
        losses = {
            "loss_bbox": loss_bbox.sum() / num_boxes,
            "loss_giou": (1 - torch.diag(giou)).sum() / num_boxes,
            "iou": torch.diag(iou).sum() / num_boxes,
        }
        return losses

    def loss_spectral(self, outputs, targets, indices, num_boxes, spectral_data):
        if spectral_data is None:
            return {"loss_spectral": outputs["pred_boxes"].sum() * 0.0}

        batch_idx, src_idx = self._get_src_permutation_idx(indices)
        pred_boxes = outputs["pred_boxes"][batch_idx, src_idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        search_images = spectral_data["search_images"]
        template_images = spectral_data["template_images"]
        template_boxes = spectral_data["template_boxes"]

        losses = []
        for out_id, batch_id in enumerate(batch_idx):
            b = int(batch_id.item())
            losses.append(self._spectral_pair_loss(
                template_images[b], search_images[b],
                template_boxes[b], pred_boxes[out_id], target_boxes[out_id],
            ))
        return {"loss_spectral": torch.stack(losses).sum() / num_boxes}

    def _spectral_pair_loss(self, template, search, template_box_xywh,
                            pred_box_cxcywh, target_box_cxcywh):
        _, template_h, template_w = template.shape
        _, search_h, search_w = search.shape
        template_box = _xywh_to_cxcywh(template_box_xywh, template_w, template_h)
        pred_box = _scale_cxcywh(pred_box_cxcywh, search_w, search_h)
        target_box = _scale_cxcywh(target_box_cxcywh, search_w, search_h)

        base_axis = torch.clamp(
            torch.minimum(template_box[2], template_box[3]) / 2.0,
            min=1.0,
        )
        num_rings = torch.clamp(torch.floor(base_axis / self.spectral_dw), min=1, max=6).long()
        total_loss = template.new_tensor(0.0)
        count = 0

        for ring_id in range(1, int(num_rings.item()) + 1):
            t_mask = _soft_ellipse_ring(
                template_h, template_w, template_box, ring_id,
                int(num_rings.item()), self.spectral_temperature, template.device)
            s_mask = _soft_ellipse_ring(
                search_h, search_w, pred_box, ring_id,
                int(num_rings.item()), self.spectral_temperature, search.device)
            g_mask = _soft_ellipse_ring(
                search_h, search_w, target_box, ring_id,
                int(num_rings.item()), self.spectral_temperature, search.device)

            template_spectrum = _masked_average(template, t_mask)
            pred_spectrum = _masked_average(search, s_mask)
            gt_spectrum = _masked_average(search, g_mask).detach()
            reference = 0.5 * (template_spectrum + gt_spectrum)
            cosine = F.cosine_similarity(reference[None], pred_spectrum[None]).clamp(-1 + 1e-6, 1 - 1e-6)
            total_loss = total_loss + 1.0 - torch.exp(-ring_id * torch.acos(cosine)).squeeze(0)
            count += 1

        return total_loss / max(count, 1)

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, spectral_data=None):
        loss_map = {
            "labels": self.loss_labels,
            "boxes": self.loss_boxes,
            "spectral": self.loss_spectral,
        }
        if loss == "spectral":
            return loss_map[loss](outputs, targets, indices, num_boxes, spectral_data)
        return loss_map[loss](outputs, targets, indices, num_boxes)

    def forward(self, outputs, targets, spectral_data=None):
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}
        indices = self.matcher(outputs_without_aux, targets)
        num_boxes_pos = sum(len(t[0]) for t in indices)
        num_boxes_pos = torch.as_tensor(
            [num_boxes_pos], dtype=torch.float, device=next(iter(outputs.values())).device)
        num_boxes_pos = torch.clamp(num_boxes_pos, min=1).item()

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes_pos, spectral_data))
        return losses


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def _xywh_to_cxcywh(box, width, height):
    box = box.to(dtype=torch.float32)
    return torch.stack([
        box[0] + box[2] / 2.0,
        box[1] + box[3] / 2.0,
        box[2],
        box[3],
    ]).to(box.device)


def _scale_cxcywh(box, width, height):
    scale = box.new_tensor([width, height, width, height])
    return box * scale


def _soft_ellipse_ring(height, width, box, ring_id, num_rings, temperature, device):
    y, x = torch.meshgrid(
        torch.arange(height, device=device, dtype=box.dtype),
        torch.arange(width, device=device, dtype=box.dtype),
        indexing="ij",
    )
    cx, cy, bw, bh = box
    bw = torch.clamp(bw, min=1.0)
    bh = torch.clamp(bh, min=1.0)
    outer_scale = ring_id / num_rings
    inner_scale = (ring_id - 1) / num_rings
    outer = ((x - cx) / (bw * outer_scale / 2.0 + 1e-6)) ** 2
    outer = outer + ((y - cy) / (bh * outer_scale / 2.0 + 1e-6)) ** 2
    outer_mask = torch.sigmoid((1.0 - outer) * temperature)
    if ring_id == 1:
        return outer_mask
    inner = ((x - cx) / (bw * inner_scale / 2.0 + 1e-6)) ** 2
    inner = inner + ((y - cy) / (bh * inner_scale / 2.0 + 1e-6)) ** 2
    inner_mask = torch.sigmoid((1.0 - inner) * temperature)
    return torch.clamp(outer_mask - inner_mask, min=0.0)


def _masked_average(image, mask):
    weighted = image * mask.unsqueeze(0)
    return weighted.sum(dim=(1, 2)) / mask.sum().clamp_min(1e-6)


@model_constructor
def suit_resnet50(settings):
    num_classes = 1
    backbone = build_3d_backbone(settings, backbone_pretrained=True)
    interaction_network = build_union_intersection_network(settings)
    model = SUIT(backbone, interaction_network, num_classes=num_classes)
    model.to(torch.device(settings.device))
    return model


def build_suittrack(cfg, training=True):
    """Compatibility builder for legacy config-based scripts."""
    class Settings:
        pass

    settings = Settings()
    settings.device = "cuda" if torch.cuda.is_available() else "cpu"
    settings.position_embedding = "sine"
    settings.hidden_dim = getattr(getattr(cfg, "MODEL", None), "HEAD", {}).get("NUM_CHANNELS", 256) \
        if isinstance(getattr(getattr(cfg, "MODEL", None), "HEAD", None), dict) else 256
    settings.dropout = getattr(getattr(cfg, "MODEL", None), "DROPOUT", 0.1)
    settings.nheads = getattr(getattr(cfg, "MODEL", None), "NHEADS", 8)
    settings.dim_feedforward = getattr(getattr(cfg, "MODEL", None), "DIM_FEEDFORWARD", 2048)
    settings.featurefusion_layers = getattr(getattr(cfg, "MODEL", None), "FEATUREFUSION_LAYERS", 4)
    model = suit_resnet50(settings)

    pretrain_file = getattr(getattr(cfg, "MODEL", None), "PRETRAIN_FILE", "")
    if training and pretrain_file and "SUIT" in pretrain_file.upper():
        checkpoint = torch.load(pretrain_file, map_location="cpu")
        state_dict = checkpoint.get("net", checkpoint)
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        print(f"Loaded pretrained model from: {pretrain_file}")
        print(f"Missing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")
    return model


def suit_loss(settings):
    num_classes = 1
    matcher = build_matcher()
    weight_dict = {"loss_ce": 8.334, "loss_bbox": 5, "loss_giou": 2}
    spectral_weight = getattr(settings, "spectral_loss_weight", 1.0)
    if spectral_weight > 0:
        weight_dict["loss_spectral"] = spectral_weight
    losses = ["labels", "boxes"]
    if spectral_weight > 0:
        losses.append("spectral")
    criterion = SetCriterion(
        num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
        eos_coef=0.0625,
        losses=losses,
        spectral_dw=getattr(settings, "spectral_loss_dw", 5.0),
    )
    criterion.to(torch.device(settings.device))
    return criterion


transt_resnet50 = suit_resnet50
transt_loss = suit_loss
