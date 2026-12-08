# Steel Surface Inspection

Server-side Model D inference for the IIT Madras project. The weights are included in split ONNX form at the repository root. Keep this bundle and its deployment source private. The public web service only serves the interface and prediction results.

The app resizes RGB images to 128 × 800, scales pixel values to 0–1, applies four flip views, averages the aligned sigmoid probabilities, and uses a fixed 0.50 threshold. The overlay shows the strongest class where predictions overlap. The threshold is the standalone demo setting.

## Render

Use a separate **private** deployment repository. Put the contents of this directory at its root, including all six files named `model.onnx.part-*` and the checksum at the repository root. Connect that repository to a Render **Free** Docker web service and use `/health` as the health check. The Docker build assembles and verifies the model. Use a workspace without a payment method to avoid usage charges. Render resumes an idle free service on its next request.

## Verify

Open the public service URL in a signed-out browser, upload an approved steel image, and check that the four class results and overlay render. Verify that `/health` returns `ready` and that `/model.onnx` returns 404. The local HTTP checks used synthetic images and tested serving and inference, so use approved labeled steel images for any accuracy comparison.
