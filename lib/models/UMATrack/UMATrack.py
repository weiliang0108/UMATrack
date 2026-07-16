from functools import partial
import torch
import torch.nn as nn
from timm.models.layers import DropPath, Mlp, trunc_normal_
from lib.utils.misc import is_main_process
from lib.models.UMATrack.head_256 import build_box_head
from lib.utils.box_ops import box_xyxy_to_cxcywh
from lib.models.UMATrack.pos_utils import get_2d_sincos_pos_embed
from lib.models.UMATrack.efficientvit import EfficientViT_M4
from lib.models.UMATrack.mobilenetv3 import MobileNetV3Backbone
from lib.models.UMATrack.tinyvit import TinyViTBackbone


class UnidirectionalMixedAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.qkvs = nn.ModuleList([
            nn.Linear(dim // num_heads, (dim * 3) // num_heads, bias=qkv_bias)
            for _ in range(num_heads)
        ])

    def forward(self, x_t, x_s, t_h, t_w, s_h, s_w):
        x = torch.cat([x_t, x_s], dim=1)
        B, N, C = x.shape
        feats_in = x.chunk(len(self.qkvs), dim=2)
        feats_ins = x_s.chunk(len(self.qkvs), dim=2)
        feats_out = []
        feat = feats_in[0]
        for i, qkv in enumerate(self.qkvs):
            if i > 0:
                feat_t, _ = torch.split(feats_in[i], [t_h * t_w * 2, s_h * s_w], dim=1)
                feat_s = feat_s + feats_ins[i]
                feat = torch.cat([feat_t, feat_s], dim=1)
            qkvss = qkv(feat).reshape(B, N, 3, 1, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkvss.unbind(0)

            _, q_s = torch.split(q, [t_h * t_w * 2, s_h * s_w], dim=2)

            attn = (q_s @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x_s = (attn @ v).transpose(1, 2).reshape(B, s_h * s_w, C // self.num_heads)
            feat_s = x_s
            feats_out.append(feat_s)
        x = self.proj(torch.cat(feats_out, 2))
        x = self.proj_drop(x)
        return x


class MHM(nn.Module):
    def __init__(
            self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
            drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = UnidirectionalMixedAttention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.num_heads = num_heads

    def forward(self, x, t_h, t_w, s_h, s_w):
        x = self.norm1(x)
        x_t, x_s = torch.split(x, [t_h * t_w * 2, s_h * s_w], dim=1)

        x = x_s + self.drop_path1(self.attn(x_t, x_s, t_h, t_w, s_h, s_w))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class EffivientTrack(nn.Module):
    def __init__(self, img_size_s=288, img_size_t=128, patch_size=[4, 2, 2], embed_dim=[256, 384, 768],
                 depth=[2, 2, 11], num_heads=12, mlp_ratio=[4, 4, 4], num_classes=1000,
                 qkv_bias=False, drop_rate=0., attn_drop_rate=0., backbone_type='efficientvit_m4',
                 pretrained=False, pretrained_path='', drop_path_rate=0., norm_layer=None):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.backbone_type = backbone_type

        if backbone_type == 'efficientvit_m4':
            self.efficientvit = EfficientViT_M4()
            feature_dim = embed_dim[1]
        elif backbone_type == 'mobilenetv3_large':
            self.mobilenetv3 = MobileNetV3Backbone(
                'large', pretrained=pretrained, pretrained_path=pretrained_path)
            feature_dim = self.mobilenetv3.out_channels
        elif backbone_type == 'mobilenetv3_small':
            self.mobilenetv3 = MobileNetV3Backbone(
                'small', pretrained=pretrained, pretrained_path=pretrained_path)
            feature_dim = self.mobilenetv3.out_channels
        elif backbone_type == 'tinyvit_5m':
            self.tinyvit = TinyViTBackbone(
                '5m', pretrained=pretrained, pretrained_path=pretrained_path)
            feature_dim = self.tinyvit.out_channels
        elif backbone_type == 'tinyvit_11m':
            self.tinyvit = TinyViTBackbone(
                '11m', pretrained=pretrained, pretrained_path=pretrained_path)
            feature_dim = self.tinyvit.out_channels
        else:
            raise ValueError(f"Unsupported backbone type: {backbone_type}")

        self.patch_embed4 = nn.Linear(feature_dim, embed_dim[2])
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depth))]
        self.blocks3 = nn.ModuleList([
            MHM(
                dim=embed_dim[2], num_heads=num_heads, mlp_ratio=mlp_ratio[2], qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[depth[0] + depth[1] + i], norm_layer=norm_layer)
            for i in range(depth[2])])

        self.apply(self._init_weights)

        self.grid_size_s = img_size_s // (patch_size[0] * patch_size[1] * patch_size[2])
        self.grid_size_t = img_size_t // (patch_size[0] * patch_size[1] * patch_size[2])
        self.num_patches_s = self.grid_size_s ** 2
        self.num_patches_t = self.grid_size_t ** 2
        self.pos_embed_s = nn.Parameter(torch.zeros(1, self.num_patches_s, embed_dim[2]), requires_grad=False)
        self.pos_embed_t = nn.Parameter(torch.zeros(1, self.num_patches_t, embed_dim[2]), requires_grad=False)

        self.init_pos_embed()
        self.template_tokens = None

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def init_pos_embed(self):
        pos_embed_t = get_2d_sincos_pos_embed(self.pos_embed_t.shape[-1], int(self.num_patches_t ** .5),
                                              cls_token=False)
        self.pos_embed_t.data.copy_(torch.from_numpy(pos_embed_t).float().unsqueeze(0))

        pos_embed_s = get_2d_sincos_pos_embed(self.pos_embed_s.shape[-1], int(self.num_patches_s ** .5),
                                              cls_token=False)
        self.pos_embed_s.data.copy_(torch.from_numpy(pos_embed_s).float().unsqueeze(0))

    def _embed(self, x):
        if self.backbone_type == 'efficientvit_m4':
            x = self.efficientvit(x)
        elif self.backbone_type.startswith('tinyvit_'):
            x = self.tinyvit(x)
        else:
            x = self.mobilenetv3(x)
        x = x.flatten(2).permute(0, 2, 1)
        return self.patch_embed4(x)

    def _forward_tokens(self, template_tokens, search_tokens):
        B, C = search_tokens.size(0), search_tokens.size(-1)
        H_s = W_s = self.grid_size_s
        H_t = W_t = self.grid_size_t

        x = torch.cat([template_tokens, search_tokens], dim=1)
        x = self.pos_drop(x)

        for blk in self.blocks3:
            x = blk(x, H_t, W_t, H_s, W_s)

        return x.transpose(1, 2).reshape(B, C, H_s, W_s)

    def forward(self, x_t, x_ot, x_s):
        x_t = self._embed(x_t)
        x_ot = self._embed(x_ot)
        x_s = self._embed(x_s)

        x_t = x_t + self.pos_embed_t
        x_ot = x_ot + self.pos_embed_t
        x_s = x_s + self.pos_embed_s

        template_tokens = torch.cat([x_t, x_ot], dim=1)
        return self._forward_tokens(template_tokens, x_s)

    def set_online(self, x_t, x_ot):
        x_t = self._embed(x_t) + self.pos_embed_t
        x_ot = self._embed(x_ot) + self.pos_embed_t
        self.template_tokens = torch.cat([x_t, x_ot], dim=1)

    def forward_test(self, x_s):
        if self.template_tokens is None:
            raise RuntimeError("set_online() must be called before forward_test().")
        x_s = self._embed(x_s) + self.pos_embed_s
        return self._forward_tokens(self.template_tokens, x_s)


def get_UMATrack_backbone(config, train):
    img_size_s = config.DATA.SEARCH.SIZE
    img_size_t = config.DATA.TEMPLATE.SIZE
    backbone_type = config.MODEL.BACKBONE.TYPE
    pretrained = config.MODEL.BACKBONE.PRETRAINED and train
    pretrained_path = config.MODEL.BACKBONE.PRETRAINED_PATH
    backbone = EffivientTrack(
        img_size_s=img_size_s, img_size_t=img_size_t, patch_size=[4, 2, 2], embed_dim=[128, 256, 256], depth=[0, 0, 1], num_heads=8, mlp_ratio=[4, 4, 4], qkv_bias=True,
        backbone_type=backbone_type, pretrained=pretrained, pretrained_path=pretrained_path,
        norm_layer=partial(nn.LayerNorm, eps=1e-6))


    if backbone_type == 'efficientvit_m4' and pretrained:
        ckpt_path = pretrained_path
        ckpt = torch.load(ckpt_path, map_location='cpu')
        new_dict = {}
        for k, v in ckpt.items():
            if 'pos_embed' not in k and 'mask_token' not in k:
                new_dict[k] = v
        missing_keys, unexpected_keys = backbone.load_state_dict(new_dict, strict=False)
        if is_main_process():
            print("Load pretrained backbone checkpoint from:", ckpt_path)
            print("missing keys:", missing_keys)
            print("unexpected keys:", unexpected_keys)
            print("Loading pretrained ViT done.")

    return backbone


class UMATrack(nn.Module):
    def __init__(self, backbone, box_head, head_type="CORNER"):
        super().__init__()
        self.backbone = backbone
        self.box_head = box_head
        self.head_type = head_type

    def forward(self, template, online_template, search, run_score_head=False, gt_bboxes=None):
        if template.dim() == 5:
            template = template.squeeze(0)
        if online_template.dim() == 5:
            online_template = online_template.squeeze(0)
        if search.dim() == 5:
            search = search.squeeze(0)
        search = self.backbone(template, online_template, search)
        return self.forward_box_head(search)

    def set_online(self, template, online_template):
        if template.dim() == 5:
            template = template.squeeze(0)
        if online_template.dim() == 5:
            online_template = online_template.squeeze(0)
        self.backbone.set_online(template, online_template)

    def forward_test(self, search, run_score_head=True, gt_bboxes=None):
        if search.dim() == 5:
            search = search.squeeze(0)
        search = self.backbone.forward_test(search)
        return self.forward_box_head(search)

    def forward_box_head(self, search):
        if "CORNER" in self.head_type:
            b = search.size(0)
            outputs_coord = box_xyxy_to_cxcywh(self.box_head(search))
            outputs_coord_new = outputs_coord.view(b, 1, 4)
            out_dict = {'pred_boxes': outputs_coord_new}
            return out_dict, outputs_coord_new
        else:
            raise KeyError


def build_UMATrack(cfg, train=True) -> UMATrack:
    backbone = get_UMATrack_backbone(cfg, train)
    box_head = build_box_head(cfg)
    model = UMATrack(
        backbone,
        box_head,
        head_type=cfg.MODEL.HEAD_TYPE
    )
    return model
