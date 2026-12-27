# Rock, paper, scissors in the browser

Static page for Vercel. Set **Root Directory** to `web`, framework preset "Other", no build command.
Run locally with `python -m http.server 8000` inside this folder.

| File | Contents |
|---|---|
| `index.html` | The game |
| `classifier.js` | Finds the hand, cuts it out on white, turns it upright and classifies it |
| `rps-resnet18.onnx` | The fine-tuned ResNet18 (weights stored as FP16, computed in FP32) |
| `hands/` | MediaPipe Hands 0.4.1675469240 by Google (Apache 2.0) |
| `ort/` | ONNX Runtime Web 1.27.0 by Microsoft (MIT) |
| `samples/` | Hands from the Rock Paper Scissors dataset by Laurence Moroney, with saved answers |
