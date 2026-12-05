# Perceptron Learning Rule — Animated Visualization

An Applied Machine Learning mini-project that shows, step by step, how a single-layer
perceptron **learns** a straight-line decision boundary. The Perceptron Learning Rule is
written by hand (NumPy only, no `sklearn.Perceptron`).

> **Story of the animation:**
> Input Data → Initial Boundary → Prediction → Error → Weight Update → Boundary Moves →
> Repeated Learning → Correct Classification

## Folder structure

```
perceptron_project/
├── main.py                  # run this: parses options, builds data, starts the animation
├── perceptron.py            # the perceptron + the learning rule (the algorithm itself)
├── visualization.py         # the Matplotlib animation, controls and explanations
├── requirements.txt         # numpy, matplotlib
├── README.md                # this file
├── REPORT_AND_VIVA.md       # report-ready content + viva questions and answers
└── perceptron_learning_demo.mp4   # a pre-rendered recording of the animation
```

## Install and run (VS Code, Windows)

1. Open the `perceptron_project` folder in VS Code (**File → Open Folder**).
2. Open a terminal (**Terminal → New Terminal**) and create a virtual environment:
   ```powershell
   python -m venv .venv
   (Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& .\.venv\Scripts\Activate.ps1)
   ```
   The prompt should now start with `(.venv)`.
3. Install the requirements:
   ```powershell
   pip install -r requirements.txt
   ```
4. Run the project:
   ```powershell
   python main.py
   ```
   A Matplotlib window opens and the animation starts by itself.

macOS / Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python3 main.py`

If VS Code asks for an interpreter, choose the one inside `.venv`
(**Ctrl+Shift+P → Python: Select Interpreter**).

## Controls (bottom of the window)

| Control | What it does |
|---|---|
| **Pause / Start / Replay** | stop and continue the animation (becomes *Replay* at the end) |
| **Next Step** | pauses, then plays exactly ONE sample (or one banner/card) — best for explaining in the viva |
| **Skip Phase** | jumps to the next part of the story (e.g. finishes training instantly) |
| **Reset** | starts again from the same data and the same bad starting boundary |
| **Speed** slider | 1 = slow … 10 = fast |
| **Learning rate η** | 0.01 / 0.1 / 0.5 / 1.0 — restarts the training with that η |

## Command-line options

```powershell
python main.py --lr 0.5            # start with a different learning rate
python main.py --seed 7            # different data and different starting weights
python main.py --points 20         # 20 training points per class
python main.py --text              # no window: print the training log in the terminal
python main.py --save demo.gif     # save the whole animation as a GIF
python main.py --save demo.mp4     # ... or an MP4 (needs ffmpeg; `pip install imageio-ffmpeg` is enough)
```
Saving renders about 770 frames and takes a few minutes.

## What you will see

1. **Intro card** — what a perceptron is, with all key terms.
2. **Training** — one sample at a time: gold ring on the sample → inputs, weights, Σ, step
   function, prediction (diagram, top right) → *Correct ✓ — No Update* or
   *Misclassified ✗ — Updating Weights* → the update arithmetic with real numbers (right panel)
   → the decision boundary slides to its new position (dashed grey line = old position).
   Black rings mark every point that is currently on the wrong side.
3. **Epoch N Complete** banners, then **Training Complete — Perceptron Converged**.
4. **Before vs After** — the initial wrong boundary next to the learned one.
5. **XOR limitation** — errors never reach zero.
6. **Applications and summary.**

## Where is the algorithm in the code?

| Idea | File → function |
|---|---|
| Weighted sum `z = w₁x₁ + w₂x₂ + b` | `perceptron.py` → `Perceptron.weighted_sum()` |
| Step activation `ŷ = 1 if z ≥ 0 else 0` | `perceptron.py` → `Perceptron.step()` |
| Error `y − ŷ` and the **learning rule** | `perceptron.py` → `Perceptron.update()` |
| Weight / bias update | the two lines `self.w = self.w + self.lr * error * x` and `self.b = self.b + self.lr * error` |
| Repeat epochs until no errors | `perceptron.py` → `Perceptron.fit()` (console) and `visualization.py` → `_refill_train()` (animation) |
| Animation calls the rule for each sample | `visualization.py` → `_sample_frames()` |
| Drawing the decision boundary | `visualization.py` → `_draw_line()` / `_draw_plot()` |

The animation does **not** fake anything: for every sample it calls `Perceptron.update()`,
and the numbers shown on screen are exactly what that function returned.

## Troubleshooting

* **`ModuleNotFoundError: No module named 'matplotlib'`** — the virtual environment is not active
  or you skipped step 3. Activate `.venv` and run `pip install -r requirements.txt`.
* **No window opens / backend error** — install Tk (Linux: `sudo apt install python3-tk`) or run
  `pip install PyQt5`. Or use `python main.py --save demo.gif` and open the file.
* **Window too big for the screen** — maximise/resize the window; everything scales.
