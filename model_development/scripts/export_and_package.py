"""Optional export recipe for the four documented trained PyTorch checkpoints."""
import argparse
import hashlib
from pathlib import Path
import tempfile

MODELS = (
    ("A", "Unet", "resnet50", "resnet50_unet.pt", "A"),
    ("B", "DeepLabV3Plus", "efficientnet-b0", "efficientnet-b0_deeplabv3plus.pt", "B"),
    ("C", "UnetPlusPlus", "efficientnet-b2", "efficientnet-b2_unetplusplus.pt", "C"),
    ("D", "FPN", "se_resnext50_32x4d", "se_resnext50_32x4d_fpn.pt", "model"),
)
CHUNK_SIZE = 20 * 1024 * 1024


def export_and_package(checkpoints, output):
    import onnx
    import segmentation_models_pytorch as smp
    import torch

    missing = [name for _, _, _, name, _ in MODELS if not (checkpoints / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing checkpoints: " + ", ".join(missing))
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory to avoid mixing artifact versions.")

    with tempfile.TemporaryDirectory() as temp:
        staging = Path(temp)
        manifest = []
        for key, arch, encoder, name, prefix in MODELS:
            model = getattr(smp, arch)(
                encoder_name=encoder, encoder_weights=None, in_channels=3, classes=4, activation=None
            ).eval()
            model.load_state_dict(torch.load(checkpoints / name, map_location="cpu", weights_only=True), strict=True)
            example = torch.zeros(1, 3, 128, 800)
            with torch.inference_mode():
                if model(example).shape != (1, 4, 128, 800):
                    raise ValueError(f"Unexpected output shape for {key}")
            graph = staging / f"{key}.onnx"
            with torch.no_grad():
                torch.onnx.export(
                    model, example, str(graph), input_names=["image"], output_names=["logits"],
                    opset_version=17, dynamo=False, external_data=False
                )
            onnx.checker.check_model(str(graph))
            digest = hashlib.sha256()
            with graph.open("rb") as stream:
                i = 0
                while block := stream.read(CHUNK_SIZE):
                    if i >= 100:
                        raise ValueError("Too many parts for the two-digit filename convention.")
                    (staging / f"{prefix}.onnx.part-{i:02d}").write_bytes(block)
                    digest.update(block)
                    i += 1
            manifest.append(f"{digest.hexdigest()}  {key}.onnx")
            graph.unlink()
            del model
        (staging / "ensemble-models.sha256").write_text("\n".join(manifest) + "\n")
        output.mkdir(parents=True, exist_ok=True)
        for part in staging.iterdir():
            (output / part.name).write_bytes(part.read_bytes())
    print(f"Exported four graphs to {output}. Validate prediction parity before deploying.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_and_package(args.checkpoints, args.output)
