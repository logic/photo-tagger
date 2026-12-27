#!/usr/bin/env python3
"""Turn RAM++'s own model file into the two files photo-tagger loads.

    convert.py WORKDIR OUTDIR

make.sh runs it and puts the inputs in WORKDIR:
src/ (the authors' code), model.pth and bert/ (the text model's settings and
word list). OUTDIR gets ram.onnx, with 8-bit weights, and labels.tsv: each
tag with the score a picture needs to get it, in the model's order.
"""
import pathlib
import sys
import types

work, out = map(pathlib.Path, sys.argv[1:])

# The authors' code imports a training helper from fairscale. It is never
# used here, so a stand-in saves installing it.
for name in ("fairscale", "fairscale.nn", "fairscale.nn.checkpoint"):
    sys.modules[name] = types.ModuleType(name)
helper = types.ModuleType("fairscale.nn.checkpoint.checkpoint_activations")
helper.checkpoint_wrapper = lambda module, *args, **kwargs: module
sys.modules[helper.__name__] = helper
sys.path.insert(0, str(work / "src"))

import onnx  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from ram.models import ram_plus  # noqa: E402


class Scores(torch.nn.Module):
    """A picture in, a score from 0 to 1 for each tag out.

    The same steps as RAM_plus.generate_tag, for one picture, but it stops
    before the thresholds: the service applies those.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.tags = model.num_class
        self.descriptions = model.label_embed.shape[0] // model.num_class

    def forward(self, image):
        model = self.model
        seen = model.image_proj(model.visual_encoder(image))
        mask = torch.ones(seen.shape[:-1], dtype=torch.long)
        whole = seen[:, 0, :]
        whole = whole / whole.norm(dim=-1, keepdim=True)
        weight = model.reweight_scale.exp() * whole @ model.label_embed.t()
        weight = F.softmax(weight.view(self.tags, self.descriptions), dim=1)
        labels = model.label_embed.view(self.tags, self.descriptions, 512)
        labels = (weight.unsqueeze(-1) * labels).sum(1).unsqueeze(0)
        labels = F.relu(model.wordvec_proj(labels))
        found = model.tagging_head(
            encoder_embeds=labels, encoder_hidden_states=seen, encoder_attention_mask=mask,
            return_dict=False, mode="tagging")
        return torch.sigmoid(model.fc(found[0]).squeeze(-1))


torch.manual_seed(0)
model = ram_plus(pretrained=str(work / "model.pth"), image_size=384, vit="swin_l",
                 text_encoder_type=str(work / "bert")).eval()
with torch.no_grad():
    torch.onnx.export(Scores(model).eval(), (torch.randn(1, 3, 384, 384),), str(work / "one.onnx"),
                      input_names=["image"], output_names=["scores"], opset_version=17,
                      dynamo=False, do_constant_folding=True)
labels = zip(model.tag_list, model.class_threshold.tolist(), strict=True)
(out / "labels.tsv").write_text("".join(f"{tag}\t{score:.4f}\n" for tag, score in labels))
del model

# The converter below can't read a file this big in one piece.
onnx.save(onnx.load(work / "one.onnx"), work / "full.onnx", save_as_external_data=True,
          all_tensors_to_one_file=True, location="full.onnx.data", size_threshold=1024)
(work / "one.onnx").unlink()
quantize_dynamic(work / "full.onnx", out / "ram.onnx", weight_type=QuantType.QInt8,
                 op_types_to_quantize=["MatMul"], per_channel=True)
