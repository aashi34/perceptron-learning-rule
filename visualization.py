"""
visualization.py
================
The animated story of the Perceptron Learning Rule (Matplotlib only).

HOW IT WORKS (read this once, it is simple)
-------------------------------------------
* The training is NOT faked. For every sample we call Perceptron.update() and get
  a StepResult back (z, prediction, error, old/new weights ...).
* From that result we build a short list of "frames" (select point -> compute
  -> verdict -> update -> boundary moves). A timer plays one frame per tick.
* Each frame is just a dictionary that says what to draw. `_render()` draws it.

Phases of the story:
    intro -> training (epochs) -> converged -> before vs after
          -> XOR limitation -> applications / summary
"""
import textwrap

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.widgets import Button, RadioButtons, Slider

from perceptron import Perceptron, make_xor_dataset

# ----------------------------- look & feel ---------------------------------
BLUE, RED, GOLD = "#1f77b4", "#d62728", "#f2b600"
GREEN, ORANGE, NAVY = "#1a9850", "#e07b00", "#1F3864"
LIM = (-4.0, 4.0)                                   # axis range of the scatter plots
REGION_CMAP = ListedColormap(["#dce9f7", "#f9dede"])  # light blue = predict 0, light red = predict 1

# ----------------------------- timing (in "ticks") -------------------------
INTRO_TICKS = 90          # how long the intro card stays
DETAILED_SAMPLES = 3      # the first few samples show every sub-step of the diagram
MOVE_TICKS = 6            # frames used to slide the boundary to its new place
EPOCH_END_TICKS = 8
CONVERGED_TICKS = 16
COMPARE_TICKS = 40
XOR_EPOCHS = 12
XOR_TICKS_PER_EPOCH = 3
XOR_FINAL_TICKS = 30
APPS_TICKS = 70

# Short explanations shown in the "concept" box while the animation runs.
CONCEPTS = {
    "features": ("Input features  (x\u2081, x\u2082)",
                 "Each data point is described by two numbers. The perceptron looks at ONE point at a time."),
    "weights": ("Weights (w\u2081, w\u2082) and bias (b)",
                "A weight says how much a feature matters. The bias shifts the decision boundary "
                "away from the origin. Both are learned."),
    "weighted_sum": ("Weighted sum  z = w\u2081x\u2081 + w\u2082x\u2082 + b",
                     "Multiply every input by its weight, add them up, add the bias. "
                     "The sign of z tells which side of the line the point is on."),
    "activation": ("Step activation function",
                   "\u0177 = 1 if z \u2265 0, otherwise 0. It turns the number z into a class decision."),
    "prediction": ("Prediction is correct",
                   "\u0177 equals the true label y, so error = y \u2212 \u0177 = 0 and the weights stay unchanged."),
    "error": ("Error = y \u2212 \u0177",
              "A wrong prediction gives error +1 (said 0, should be 1) or \u22121 (said 1, should be 0). "
              "The sign tells us which way to push the boundary."),
    "update": ("Weight update",
               "w\u1d62 \u2190 w\u1d62 + \u03b7(y \u2212 \u0177)x\u1d62  and  b \u2190 b + \u03b7(y \u2212 \u0177). "
               "The learning rate \u03b7 controls how big the step is."),
    "boundary": ("Decision boundary",
                 "The line w\u2081x\u2081 + w\u2082x\u2082 + b = 0 (where z = 0). Changing w and b rotates and "
                 "shifts the line towards the misclassified point."),
    "learning_rate": ("Learning rate (\u03b7)",
                      "Small \u03b7 = tiny safe steps (slow learning). Large \u03b7 = big jumps that may overshoot."),
    "epoch": ("Epoch",
              "One complete pass over ALL training samples. Training repeats epochs until one epoch has zero errors."),
    "convergence": ("Convergence",
                    "An epoch with no mistakes means every point is on the correct side: the perceptron has converged."),
}


def _ease(t):
    """Smooth 0 -> 1 curve used to slide the decision boundary."""
    return t * t * (3 - 2 * t)


class PerceptronAnimator:
    """Builds the figure, the controls and plays the frames."""

    def __init__(self, X, y, w0, b0, learning_rate=0.1, max_epochs=50, interactive=True):
        self.X, self.y = X, y
        self.w0, self.b0 = np.array(w0, float), float(b0)
        self.lr = float(learning_rate)
        self.max_epochs = int(max_epochs)
        self.n = len(y)

        gx, gy = np.meshgrid(np.linspace(*LIM, 100), np.linspace(*LIM, 100))
        self._grid = (gx, gy)                       # grid used to tint the two decision regions

        self._build_figure(interactive)
        self.reset()

    # ======================================================================
    # figure + controls
    # ======================================================================
    def _build_figure(self, interactive):
        self.fig = plt.figure(figsize=(14, 8))
        try:
            self.fig.canvas.manager.set_window_title("Perceptron Learning Rule")
        except Exception:
            pass
        self.fig.text(0.5, 0.968, "Perceptron Learning Rule \u2014 watching a single neuron learn",
                      ha="center", fontsize=17, fontweight="bold", color=NAVY)
        self.fig.text(0.5, 0.928,
                      "\u0177 = step(w\u2081x\u2081 + w\u2082x\u2082 + b)        error = y \u2212 \u0177        "
                      "w\u1d62 \u2190 w\u1d62 + \u03b7(y \u2212 \u0177)x\u1d62        b \u2190 b + \u03b7(y \u2212 \u0177)",
                      ha="center", fontsize=12, color="#333333")

        # drawing areas ("layouts"): card = full-width text, main = training view, cmp = two plots
        self.ax_card = self.fig.add_axes([0.04, 0.21, 0.92, 0.67])
        self.ax_main = self.fig.add_axes([0.05, 0.21, 0.50, 0.67])
        self.ax_diag = self.fig.add_axes([0.58, 0.60, 0.40, 0.28])
        self.ax_info = self.fig.add_axes([0.58, 0.21, 0.40, 0.37])
        self.ax_c1 = self.fig.add_axes([0.05, 0.21, 0.43, 0.67])
        self.ax_c2 = self.fig.add_axes([0.54, 0.21, 0.43, 0.67])
        self._groups = {"card": [self.ax_card],
                        "main": [self.ax_main, self.ax_diag, self.ax_info],
                        "cmp": [self.ax_c1, self.ax_c2]}

        self.timer = None
        self.running = False
        if not interactive:
            return

        # ---- buttons -------------------------------------------------------
        def make_button(rect, label):
            btn = Button(self.fig.add_axes(rect), label, color="#e8eef7", hovercolor="#cfdcf0")
            return btn

        self.btn_start = make_button([0.05, 0.06, 0.08, 0.06], "Pause")
        self.btn_next = make_button([0.14, 0.06, 0.08, 0.06], "Next Step")
        self.btn_skip = make_button([0.23, 0.06, 0.08, 0.06], "Skip Phase")
        self.btn_reset = make_button([0.32, 0.06, 0.08, 0.06], "Reset")
        self.btn_start.on_clicked(lambda e: self.toggle())
        self.btn_next.on_clicked(lambda e: self.step_once())
        self.btn_skip.on_clicked(lambda e: self.skip_phase())
        self.btn_reset.on_clicked(lambda e: self.reset(start=True))

        # ---- speed slider ----------------------------------------------------
        self.slider = Slider(self.fig.add_axes([0.50, 0.085, 0.16, 0.03]), "Speed", 1, 10,
                             valinit=4, valstep=0.5, color="#7aa6d8")
        self.slider.on_changed(lambda v: self._apply_speed())

        # ---- learning-rate selector -------------------------------------------
        ax_radio = self.fig.add_axes([0.76, 0.02, 0.20, 0.15], facecolor="#f4f6fa")
        ax_radio.set_title("Learning rate \u03b7  (restarts training)", fontsize=9)
        lr_options = ["0.01", "0.1", "0.5", "1.0"]
        active = lr_options.index(f"{self.lr:g}") if f"{self.lr:g}" in lr_options else 1
        self.radio = RadioButtons(ax_radio, lr_options, active=active)
        self.radio.on_clicked(self._on_lr_change)

        self.fig.text(0.05, 0.015,
                      "Controls: Pause/Start \u2022 Next Step (one sample) \u2022 Skip Phase \u2022 "
                      "Reset \u2022 Speed slider \u2022 Learning-rate selector",
                      fontsize=9, color="#555555")

        self.timer = self.fig.canvas.new_timer(interval=self._interval())
        self.timer.add_callback(self._on_timer)

    # ======================================================================
    # state / reset
    # ======================================================================
    def reset(self, start=False):
        """Go back to the very beginning (same data, same starting weights)."""
        if self.timer is not None:
            self.timer.stop()
        self.model = Perceptron(self.w0.copy(), self.b0, self.lr)   # fresh model
        self.queue = []            # frames waiting to be played
        self.view = None           # frame currently on screen
        self.phase = "intro"       # which part of the story we are generating
        self.epoch = 0
        self.idx = 0               # index of the next sample inside the epoch
        self.epoch_updates = 0     # mistakes made in the current epoch
        self.total_updates = 0
        self.samples_seen = 0
        self.converged = False
        self.final_epochs = 0
        self.finished = False
        self.xor_hist = None
        self._last_sig = None
        self.initial_mis = int(np.sum((self.X @ self.w0 + self.b0 >= 0).astype(int) != self.y))
        self._advance()
        self._render()
        if self.timer is not None:
            self.running = bool(start)
            self._set_label()
            if start:
                self.timer.start()

    def _interval(self):
        speed = self.slider.val if hasattr(self, "slider") else 4
        return int(1000 / speed ** 1.5)

    def _apply_speed(self):
        if self.timer is not None:
            self.timer.interval = self._interval()

    def _set_label(self):
        if hasattr(self, "btn_start"):
            self.btn_start.label.set_text("Pause" if self.running else ("Replay" if self.finished else "Start"))
            self.fig.canvas.draw_idle()

    def _on_lr_change(self, label):
        self.lr = float(label)
        self.reset(start=True)

    # ======================================================================
    # play controls
    # ======================================================================
    def show(self):
        self.running = True
        self._set_label()
        self.timer.start()
        plt.show()

    def toggle(self):
        if self.finished:
            self.reset(start=True)
            return
        self.running = not self.running
        if self.running:
            self.timer.start()
        else:
            self.timer.stop()
        self._set_label()

    def _on_timer(self):
        if not self.running:
            return
        self._advance()
        self._render()
        if self.finished:
            self.running = False
            self.timer.stop()
            self._set_label()

    def step_once(self):
        """Pause, then play frames until the end of the current logical step
        (one sample, one epoch banner, one phase card ...)."""
        self.running = False
        if self.timer is not None:
            self.timer.stop()
        for _ in range(10000):
            frame = self._advance()
            if frame is None or frame.get("step_end"):
                break
        self._render()
        self._set_label()

    def skip_phase(self):
        """Jump to the first frame of the next phase (e.g. finish training instantly)."""
        start_phase = self.view.get("phase") if self.view else None
        for _ in range(1000000):
            frame = self._advance()
            if frame is None or frame.get("phase") != start_phase:
                break
        self._render()
        self._set_label()

    def save(self, path, fps=10, dpi=80):
        """Render the whole story into a video (.mp4) or animated GIF (.gif)."""
        from matplotlib.animation import FFMpegWriter, PillowWriter
        if path.lower().endswith(".gif"):
            writer = PillowWriter(fps=fps)
        else:
            try:                                   # use imageio-ffmpeg's binary if available
                import imageio_ffmpeg
                plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                pass
            writer = FFMpegWriter(fps=fps, bitrate=2500)
        count = 0
        with writer.saving(self.fig, path, dpi):
            while not self.finished:
                self._render()
                writer.grab_frame()
                self._advance()
                count += 1
                if count % 100 == 0:
                    print(f"  rendered {count} frames ...", flush=True)
        print(f"Saved {path} ({count} frames, about {count / fps:.0f} s)")

    # ======================================================================
    # frame generation  (this is where the story is written)
    # ======================================================================
    def _advance(self):
        """Move to the next frame. Returns it (or None when the story is over)."""
        if not self.queue:
            self._refill()
        if not self.queue:
            self.finished = True
            return None
        self.view = self.queue.pop(0)
        return self.view

    def _refill(self):
        ph = self.phase
        if ph == "intro":
            self.queue += self._hold("intro", "intro", INTRO_TICKS)
            self.phase = "train"
        elif ph == "train":
            self._refill_train()
        elif ph == "compare":
            self.queue += self._hold("compare", "compare", COMPARE_TICKS)
            self.phase = "xor"
        elif ph == "xor":
            self._make_xor_frames()
            self.phase = "apps"
        elif ph == "apps":
            self.queue += self._hold("apps", "apps", APPS_TICKS)
            self.phase = "end"

    @staticmethod
    def _hold(kind, phase, ticks, **extra):
        """`ticks` identical frames (a static card that stays on screen)."""
        frames = [dict(kind=kind, phase=phase, sig=(kind,) + tuple(extra.values()), step_end=False, **extra)
                  for _ in range(ticks)]
        frames[-1]["step_end"] = True
        return frames

    def _plain_frame(self, kind, ticks, banner=None, subtext=None, concept=None, phase="train", step_end=True, k=0):
        """Frames that are not about one particular sample (epoch start/end, converged)."""
        frames = []
        for _ in range(ticks):
            frames.append(dict(
                kind=kind, phase=phase, res=None, i=None, k=k, stage=0, epoch=self.epoch,
                w=self.model.w.copy(), b=self.model.b, bw=self.model.w.copy(), bb=self.model.b,
                epoch_errors=self.epoch_updates, banner=banner, subtext=subtext, concept=concept,
                sig=(kind, self.epoch, self.epoch_updates), step_end=False))
        frames[-1]["step_end"] = step_end
        return frames

    def _refill_train(self):
        if self.idx == 0:                                   # a new epoch begins
            self.epoch += 1
            self.epoch_updates = 0
            concept = "learning_rate" if self.epoch == 1 else "epoch"
            self.queue += self._plain_frame("epoch_start", 3, banner=(f"Epoch {self.epoch} begins", NAVY),
                                            concept=concept, step_end=False)
        if self.idx < self.n:                               # one more sample
            self.queue += self._sample_frames(self.idx)
            self.idx += 1
            return
        # ---- all samples processed: the epoch is complete ----------------------
        self.queue += self._plain_frame("epoch_end", EPOCH_END_TICKS,
                                        banner=(f"Epoch {self.epoch} Complete", NAVY), concept="epoch", k=self.n)
        self.idx = 0
        self.final_epochs = self.epoch
        if self.epoch_updates == 0:
            self.converged = True
            self.queue += self._plain_frame("converged", CONVERGED_TICKS,
                                            banner=("Training Complete \u2014 Perceptron Converged", GREEN),
                                            subtext=f"Total epochs required: {self.epoch}  "
                                                    f"(epoch {self.epoch} had zero errors)",
                                            concept="convergence", phase="converged", k=self.n)
            self.phase = "compare"
        elif self.epoch >= self.max_epochs:
            self.queue += self._plain_frame("converged", CONVERGED_TICKS,
                                            banner=("Maximum epochs reached \u2014 did not converge", ORANGE),
                                            subtext=f"Stopped after {self.epoch} epochs",
                                            concept="convergence", phase="converged", k=self.n)
            self.phase = "compare"

    def _sample_frames(self, i):
        """Frames for ONE training sample: select -> compute -> verdict -> (update -> move)."""
        detailed = self.samples_seen < DETAILED_SAMPLES
        self.samples_seen += 1
        errors_before = self.epoch_updates

        res = self.model.update(self.X[i], self.y[i])        # <-- the real learning rule runs here
        if res.updated:
            self.epoch_updates += 1
            self.total_updates += 1

        def frame(kind, stage, w, b, errs, **kw):
            d = dict(kind=kind, phase="train", res=res, i=i, k=i + 1, stage=stage, epoch=self.epoch,
                     w=w, b=b, bw=w, bb=b, epoch_errors=errs, sig=None, step_end=False)
            d.update(kw)
            return d

        old, new = (res.w_old, res.b_old), (res.w_new, res.b_new)
        frames = [frame("select", 1, *old, errors_before, concept="features")]
        if detailed:
            for stage, concept in ((2, "weights"), (3, "weighted_sum"), (4, "activation")):
                frames.append(frame("compute", stage, *old, errors_before, concept=concept))
        else:
            frames.append(frame("compute", 4, *old, errors_before, concept="activation"))

        if not res.updated:                                   # ---- correct: nothing changes
            banner = ("Correct Prediction \u2713 \u2014 No Update", GREEN)
            frames += [frame("verdict", 4, *old, errors_before, banner=banner, concept="prediction")
                       for _ in range(2)]
        else:                                                 # ---- wrong: update + move boundary
            banner = ("Misclassified \u2717 \u2014 Updating Weights", RED)
            frames += [frame("verdict", 4, *old, errors_before, banner=banner, concept="error")
                       for _ in range(2)]
            frames += [frame("update", 4, *new, errors_before + 1, bw=old[0], bb=old[1], banner=banner,
                             concept="update") for _ in range(2)]
            for t in range(1, MOVE_TICKS + 1):                # slide the line old -> new
                s = _ease(t / MOVE_TICKS)
                frames.append(frame("move", 4, *new, errors_before + 1, banner=banner, concept="boundary",
                                    bw=old[0] + (new[0] - old[0]) * s, bb=old[1] + (new[1] - old[1]) * s,
                                    ghost=(old[0], old[1])))
        frames[-1]["step_end"] = True
        return frames

    def _make_xor_frames(self):
        """Train the same perceptron on XOR data and record what happens each epoch."""
        Xx, yx = make_xor_dataset()
        p = Perceptron([0.3, -0.2], 0.1, self.lr)
        hist = []
        for _ in range(XOR_EPOCHS):
            errs = sum(p.update(xi, yi).updated for xi, yi in zip(Xx, yx))
            hist.append((p.w.copy(), p.b, int(errs)))
        self.xor_data, self.xor_hist = (Xx, yx), hist
        for e in range(1, XOR_EPOCHS + 1):
            self.queue += [dict(kind="xor", phase="xor", epoch=e, final=False, sig=("xor", e), step_end=False)
                           for _ in range(XOR_TICKS_PER_EPOCH)]
        self.queue += [dict(kind="xor", phase="xor", epoch=XOR_EPOCHS, final=True, sig=("xor", "final"),
                            step_end=False) for _ in range(XOR_FINAL_TICKS)]
        self.queue[-1]["step_end"] = True

    # ======================================================================
    # drawing
    # ======================================================================
    def _show_layout(self, name):
        for key, axes in self._groups.items():
            for ax in axes:
                ax.set_visible(key == name)

    def _render(self):
        v = self.view
        if v is None:
            return
        if v.get("sig") is not None and v["sig"] == self._last_sig:
            return                                           # identical static frame, nothing to redraw
        self._last_sig = v.get("sig")
        kind = v["kind"]
        if kind == "intro":
            self._show_layout("card")
            self._draw_intro()
        elif kind == "apps":
            self._show_layout("card")
            self._draw_apps()
        elif kind == "compare":
            self._show_layout("cmp")
            self._draw_compare()
        elif kind == "xor":
            self._show_layout("cmp")
            self._draw_xor(v)
        else:
            self._show_layout("main")
            self._draw_training(v)
        self.fig.canvas.draw_idle()

    # ---------- generic scatter plot with decision boundary ----------
    @staticmethod
    def _draw_line(ax, w, b, **style):
        if abs(w[1]) > 1e-9:                                  # y = -(w1*x + b) / w2
            xs = np.array(LIM)
            ax.plot(xs, -(w[0] * xs + b) / w[1], **style)
        elif abs(w[0]) > 1e-9:                                # vertical line x = -b / w1
            ax.axvline(-b / w[0], **style)

    def _draw_plot(self, ax, X, y, w, b, mis=None, highlight=None, ghost=None, title="", title_color="black"):
        ax.clear()
        gx, gy = self._grid
        region = (w[0] * gx + w[1] * gy + b >= 0).astype(float)
        ax.imshow(region, origin="lower", extent=(*LIM, *LIM), cmap=REGION_CMAP, vmin=0, vmax=1,
                  aspect="auto", zorder=0)
        if ghost is not None:
            self._draw_line(ax, ghost[0], ghost[1], color="gray", ls="--", lw=1.8, label="Previous boundary")
        self._draw_line(ax, w, b, color="black", lw=2.8, label="Decision boundary")
        ax.scatter(X[y == 0, 0], X[y == 0, 1], c=BLUE, s=75, edgecolor="white", zorder=3, label="Class 0")
        ax.scatter(X[y == 1, 0], X[y == 1, 1], c=RED, s=75, edgecolor="white", zorder=3, label="Class 1")
        if mis is not None and mis.any():
            ax.scatter(X[mis, 0], X[mis, 1], s=210, facecolors="none", edgecolors="black",
                       linewidths=1.4, zorder=4, label="Misclassified now")
        if highlight is not None:
            ax.scatter([X[highlight, 0]], [X[highlight, 1]], s=480, facecolors="none", edgecolors=GOLD,
                       linewidths=3.8, zorder=5, label="Current sample")
        ax.set_xlim(*LIM)
        ax.set_ylim(*LIM)
        ax.set_xlabel("x\u2081")
        ax.set_ylabel("x\u2082")
        ax.grid(alpha=0.25)
        ax.set_title(title, fontsize=10, color=title_color)
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.92)

    # ---------- training view ----------
    def _draw_training(self, v):
        w, b = v["bw"], v["bb"]
        mis = (self.X @ w + b >= 0).astype(int) != self.y
        title = (f"Epoch {v['epoch']}   |   Sample {v['k']}/{self.n}   |   "
                 f"Errors this epoch: {v['epoch_errors']}   |   Misclassified now: {int(mis.sum())}")
        self._draw_plot(self.ax_main, self.X, self.y, w, b, mis=mis, highlight=v["i"],
                        ghost=v.get("ghost"), title=title)
        if v.get("banner"):
            text, color = v["banner"]
            self.ax_main.text(0.5, 0.965, text, transform=self.ax_main.transAxes, ha="center", va="top",
                              fontsize=14, fontweight="bold", color="white", zorder=10,
                              bbox=dict(boxstyle="round,pad=0.4", fc=color, ec="none"))
        if v.get("subtext"):
            self.ax_main.text(0.5, 0.865, v["subtext"], transform=self.ax_main.transAxes, ha="center",
                              va="top", fontsize=12, fontweight="bold", color=NAVY, zorder=10,
                              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=NAVY))
        self._draw_diagram(v)
        self._draw_info(v)

    # ---------- the little perceptron diagram ----------
    def _panel(self, ax):
        ax.clear()
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc="#f7f9fc", ec="#c9d3e3", lw=1.3, transform=ax.transAxes, zorder=0))

    def _draw_diagram(self, v):
        ax = self.ax_diag
        self._panel(ax)
        ax.set_xlim(0, 2.2)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        stage, w, b, res = v["stage"], v["w"], v["b"], v.get("res")
        grey = "#9aa3b2"
        c_in = GOLD if stage >= 1 else grey
        c_w = BLUE if stage >= 2 else grey
        c_sum = GOLD if stage >= 3 else grey
        c_act = GOLD if stage >= 4 else grey

        # inputs x1, x2
        for j, (yy, name) in enumerate(((0.78, "x\u2081"), (0.22, "x\u2082"))):
            ax.add_patch(Circle((0.22, yy), 0.11, fc="white", ec=c_in, lw=2.6, zorder=3))
            ax.text(0.22, yy, name, ha="center", va="center", fontsize=11, fontweight="bold", zorder=4)
            if res is not None and stage >= 1:
                ax.text(0.22, yy - 0.17 if j == 0 else yy + 0.17, f"{res.x[j]:+.2f}", ha="center",
                        va="center", fontsize=9, color="#7a5c00", fontweight="bold")
        # arrows with weights
        for j, (y_start, y_text, name) in enumerate(((0.78, 0.86, "w\u2081"), (0.22, 0.10, "w\u2082"))):
            ax.annotate("", xy=(0.90, 0.56 if j == 0 else 0.44), xytext=(0.34, y_start),
                        arrowprops=dict(arrowstyle="->", lw=2.2, color=c_w))
            label = f"{name} = {w[j]:+.2f}"
            if res is not None and stage >= 2:
                sub = "\u2081" if j == 0 else "\u2082"
                label += f"\n{name}x{sub} = {w[j] * res.x[j]:+.2f}"
            ax.text(0.60, y_text, label, ha="center", va="center", fontsize=8.5, color=BLUE, fontweight="bold")
        # bias
        ax.add_patch(Circle((1.05, 0.90), 0.075, fc="white", ec=c_sum, lw=2.2, zorder=3))
        ax.text(1.05, 0.90, "b", ha="center", va="center", fontsize=10, fontweight="bold", zorder=4)
        ax.text(1.16, 0.90, f"b = {b:+.2f}", ha="left", va="center", fontsize=8.5, color=BLUE, fontweight="bold")
        ax.annotate("", xy=(1.05, 0.66), xytext=(1.05, 0.82), arrowprops=dict(arrowstyle="->", lw=2, color=c_w))
        # sum
        ax.add_patch(Circle((1.05, 0.50), 0.15, fc="white", ec=c_sum, lw=2.6, zorder=3))
        ax.text(1.05, 0.50, "\u03a3", ha="center", va="center", fontsize=18, fontweight="bold", zorder=4)
        if res is not None and stage >= 3:
            ax.text(1.05, 0.27, f"z = {res.z:+.2f}", ha="center", va="center", fontsize=9.5, fontweight="bold")
        # activation
        ax.annotate("", xy=(1.34, 0.50), xytext=(1.21, 0.50), arrowprops=dict(arrowstyle="->", lw=2, color=c_act))
        ax.add_patch(FancyBboxPatch((1.35, 0.37), 0.30, 0.26, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="white", ec=c_act, lw=2.6, zorder=3))
        ax.plot([1.40, 1.50, 1.50, 1.60], [0.44, 0.44, 0.56, 0.56], color="black", lw=2, zorder=4)
        ax.text(1.50, 0.28, "step: z\u22650 \u2192 1", ha="center", va="center", fontsize=7.5)
        # output
        ax.annotate("", xy=(1.82, 0.50), xytext=(1.66, 0.50), arrowprops=dict(arrowstyle="->", lw=2, color=c_act))
        ax.add_patch(Circle((1.95, 0.50), 0.12, fc="white", ec=c_act, lw=2.6, zorder=3))
        ax.text(1.95, 0.50, "\u0177", ha="center", va="center", fontsize=13, fontweight="bold", zorder=4)
        if res is not None and stage >= 4:
            ok = res.y_hat == res.y_true
            ax.text(1.95, 0.30, f"\u0177 = {res.y_hat}", ha="center", va="center", fontsize=9.5, fontweight="bold")
            ax.text(1.95, 0.19, f"target y = {res.y_true}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold", color=GREEN if ok else RED)
        ax.set_title("Single-layer perceptron (current sample)", fontsize=10)

    # ---------- live numbers + concept box ----------
    def _draw_info(self, v):
        ax = self.ax_info
        self._panel(ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        res, w, b, stage, lr = v.get("res"), v["w"], v["b"], v["stage"], self.lr
        lines = [(f"Epoch {v['epoch']}   Sample {v['k']}/{self.n}   Errors this epoch: {v['epoch_errors']}",
                  "black", "bold"),
                 (f"\u03b7 = {lr:g}   w\u2081 = {w[0]:+.3f}   w\u2082 = {w[1]:+.3f}   b = {b:+.3f}", NAVY, "bold")]
        if res is not None:
            if stage >= 1:
                lines.append((f"x = ({res.x[0]:+.2f}, {res.x[1]:+.2f})    true label y = {res.y_true}", "black", "normal"))
            if stage >= 3:
                wo, bo = res.w_old, res.b_old
                lines.append((f"z = ({wo[0]:+.2f})({res.x[0]:+.2f}) + ({wo[1]:+.2f})({res.x[1]:+.2f}) + "
                              f"({bo:+.2f}) = {res.z:+.3f}", "black", "normal"))
            if stage >= 4:
                lines.append((f"\u0177 = step(z) = {res.y_hat}      error = y \u2212 \u0177 = {res.error:+d}",
                              GREEN if res.error == 0 else RED, "bold"))
            if v["kind"] == "verdict":
                lines.append(("error = 0 \u2192 weights and bias stay the same" if res.error == 0
                              else "error \u2260 0 \u2192 weights and bias must change", GREEN if res.error == 0 else RED,
                              "normal"))
            if v["kind"] in ("update", "move"):
                e = res.error
                for j, name in enumerate(("w\u2081", "w\u2082")):
                    lines.append((f"{name} \u2190 {res.w_old[j]:+.3f} + {lr:g}\u00d7({e:+d})\u00d7({res.x[j]:+.2f})"
                                  f" = {res.w_new[j]:+.3f}", RED, "normal"))
                lines.append((f"b  \u2190 {res.b_old:+.3f} + {lr:g}\u00d7({e:+d}) = {res.b_new:+.3f}", RED, "normal"))
        y = 0.94
        for text, color, weight in lines:
            ax.text(0.03, y, text, fontsize=9, family="monospace", color=color, fontweight=weight, va="center")
            y -= 0.072
        concept = v.get("concept")
        if concept:
            title, body = CONCEPTS[concept]
            ax.plot([0.03, 0.97], [0.30, 0.30], color="#c9d3e3", lw=1)
            ax.text(0.03, 0.245, "Concept:  " + title, fontsize=9.5, color=NAVY, fontweight="bold", va="center")
            ax.text(0.03, 0.17, textwrap.fill(body, 70), fontsize=8.6, va="top", linespacing=1.35)

    # ---------- intro and summary cards ----------
    def _card(self, title, subtitle):
        ax = self.ax_card
        ax.clear()
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0.003, 0.005), 0.994, 0.99, boxstyle="round,pad=0,rounding_size=0.02",
                                    fc="#f7f9fc", ec="#c9d3e3", lw=1.5))
        ax.text(0.5, 0.925, title, ha="center", va="center", fontsize=25, fontweight="bold", color=NAVY)
        ax.text(0.5, 0.855, subtitle, ha="center", va="center", fontsize=13, color="#555555")
        return ax

    def _draw_intro(self):
        ax = self._card("The Perceptron Learning Rule",
                        "How ONE artificial neuron learns a straight-line decision boundary")
        story = ("Input Data \u2192 Initial Boundary \u2192 Prediction \u2192 Error \u2192 Weight Update "
                 "\u2192 Boundary Moves \u2192 Repeat \u2192 Correct Classification")
        ax.text(0.5, 0.775, story, ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.45", fc="#e3ecf8", ec="none"))
        glossary = [
            ("What is a perceptron?", "The simplest neural network: ONE neuron that outputs 0 or 1."),
            ("Input features  x\u2081, x\u2082", "The numbers that describe a data point (two features = a point in 2-D)."),
            ("Weights  w\u2081, w\u2082", "How important each feature is. These are what the perceptron LEARNS."),
            ("Bias  b", "Shifts the decision boundary away from the origin."),
            ("Weighted sum", "z = w\u2081x\u2081 + w\u2082x\u2082 + b"),
            ("Step activation", "\u0177 = 1 if z \u2265 0, otherwise 0"),
            ("Error", "error = y \u2212 \u0177   (0 when correct, \u00b11 when wrong)"),
            ("Learning rate  \u03b7", "The size of each correction step."),
            ("Epoch / Convergence", "One full pass over the data  /  an epoch with zero mistakes."),
        ]
        y = 0.67
        for term, text in glossary:
            ax.text(0.06, y, term, fontsize=12, fontweight="bold", color=NAVY, va="center")
            ax.text(0.31, y, text, fontsize=12, va="center")
            y -= 0.068
        ax.text(0.5, 0.045, "Blue = Class 0   \u2022   Red = Class 1   \u2022   Gold ring = sample being processed   "
                            "\u2022   Black line = decision boundary", ha="center", fontsize=10.5, color="#555555")

    def _draw_apps(self):
        ax = self._card("Applications and Summary", "Where the perceptron idea is used")
        items = [("Basic binary classification", "e.g. pass / fail, spam / not spam from a few numeric features"),
                 ("Pattern recognition", "simple, linearly separable patterns"),
                 ("Understanding neural-network fundamentals",
                  "weights, bias, activation and learning are the building blocks of deep networks"),
                 ("Simple linearly separable problems", "fast, tiny and easy to explain")]
        y = 0.72
        for head, text in items:
            ax.text(0.08, y, "\u25cf  " + head, fontsize=14, fontweight="bold", color=NAVY, va="center")
            ax.text(0.11, y - 0.055, text, fontsize=12, color="#444444", va="center")
            y -= 0.12
        ax.text(0.5, 0.17, "Key idea: wrong prediction \u2192 error \u2192 weights move \u2192 boundary moves \u2192 repeat "
                           "until every point is correct.", ha="center", fontsize=12.5, fontweight="bold",
                color=GREEN, bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GREEN))
        ax.text(0.5, 0.07, "A single perceptron converges ONLY when the classes are linearly separable.",
                ha="center", fontsize=12, color="#444444")

    # ---------- before vs after ----------
    def _draw_compare(self):
        w0, b0 = self.w0, self.b0
        w1, b1 = self.model.w, self.model.b
        mis0 = (self.X @ w0 + b0 >= 0).astype(int) != self.y
        mis1 = (self.X @ w1 + b1 >= 0).astype(int) != self.y
        self._draw_plot(self.ax_c1, self.X, self.y, w0, b0, mis=mis0,
                        title=f"BEFORE training \u2014 wrong boundary\n{int(mis0.sum())} of {self.n} points misclassified",
                        title_color=RED)
        good = int(mis1.sum()) == 0
        self._draw_plot(self.ax_c2, self.X, self.y, w1, b1, mis=mis1,
                        title=(f"AFTER training \u2014 learned boundary\n{int(mis1.sum())} misclassified "
                               f"({self.final_epochs} epochs, {self.total_updates} weight updates)"),
                        title_color=GREEN if good else ORANGE)
        for ax, (w, b) in ((self.ax_c1, (w0, b0)), (self.ax_c2, (w1, b1))):
            ax.text(0.02, 0.97, f"w\u2081={w[0]:+.2f}  w\u2082={w[1]:+.2f}  b={b:+.2f}", transform=ax.transAxes,
                    va="top", fontsize=9.5, family="monospace", bbox=dict(boxstyle="round", fc="white", ec="#c9d3e3"))

    # ---------- XOR limitation ----------
    def _draw_xor(self, v):
        Xx, yx = self.xor_data
        e = v["epoch"]
        w, b, errs = self.xor_hist[e - 1]
        mis = (Xx @ w + b >= 0).astype(int) != yx
        self._draw_plot(self.ax_c1, Xx, yx, w, b, mis=mis,
                        title=f"XOR data \u2014 epoch {e}: the boundary keeps moving, {errs} update(s) needed",
                        title_color=ORANGE)
        ax = self.ax_c2
        ax.clear()
        history = [h[2] for h in self.xor_hist[:e]]
        ax.plot(range(1, e + 1), history, "o-", color=RED, lw=2.2, label="errors in each epoch")
        ax.axhline(0, color=GREEN, ls="--", lw=2, label="0 errors = converged")
        ax.set_xlim(0.5, XOR_EPOCHS + 0.5)
        ax.set_ylim(-1, max(h[2] for h in self.xor_hist) + 3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Errors (weight updates)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)
        ax.set_title("Errors per epoch never reach zero", fontsize=10, color=ORANGE)
        if v["final"]:
            msg = ("Limitation: A single-layer perceptron cannot solve non-linearly separable problems "
                   "such as XOR.")
            ax.text(0.5, 0.45, textwrap.fill(msg, 34), transform=ax.transAxes, ha="center", va="center",
                    fontsize=12.5, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.6", fc=ORANGE, ec="none"), zorder=10)
