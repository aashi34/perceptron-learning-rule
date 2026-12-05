"""
main.py  -  run this file to start the project.

    python main.py                  interactive animation (the main attraction)
    python main.py --lr 0.5         start with a different learning rate
    python main.py --text           no window: print the training log in the terminal
    python main.py --save demo.mp4  render the whole animation to a video (needs ffmpeg)
    python main.py --save demo.gif  ... or to an animated GIF (no extra software needed)
"""
import argparse

import numpy as np

from perceptron import Perceptron, bad_initial_weights, make_linearly_separable_dataset


def parse_args():
    p = argparse.ArgumentParser(description="Perceptron Learning Rule - animated demo")
    p.add_argument("--lr", type=float, default=0.1, help="learning rate eta (default 0.1)")
    p.add_argument("--seed", type=int, default=3, help="random seed for data + start weights (default 3)")
    p.add_argument("--points", type=int, default=12, help="training points per class (default 12)")
    p.add_argument("--max-epochs", type=int, default=50, help="stop after this many epochs (default 50)")
    p.add_argument("--text", action="store_true", help="console mode: print training, no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation as .mp4 or .gif instead of showing it")
    p.add_argument("--fps", type=int, default=10, help="frames per second when saving (default 10)")
    return p.parse_args()


def run_text_mode(X, y, w0, b0, args):
    """Train without any graphics so you can see the numbers."""
    model = Perceptron(w0, b0, args.lr)
    print(f"Start : w = {np.round(model.w, 3)}, b = {model.b:+.3f}, "
          f"misclassified = {int(np.sum(model.predict(X) != y))}/{len(y)}")
    history, converged = model.fit(X, y, args.max_epochs)
    for h in history:
        print(f"Epoch {h['epoch']:2d}: errors = {h['errors']:2d}   w = {np.round(h['w'], 3)}   b = {h['b']:+.3f}")
    status = "converged" if converged else "did NOT converge"
    print(f"Result: {status} after {len(history)} epochs; "
          f"final misclassified = {int(np.sum(model.predict(X) != y))}/{len(y)}")


def main():
    args = parse_args()

    # The data is two groups of points that a straight line CAN separate.
    X, y = make_linearly_separable_dataset(args.points, args.seed)
    rng = np.random.default_rng(args.seed)
    w0, b0 = bad_initial_weights(X, y, rng)          # deliberately poor starting boundary

    if args.text:
        run_text_mode(X, y, w0, b0, args)
        return

    if args.save:                                    # headless rendering needs no window
        import matplotlib
        matplotlib.use("Agg")
    from visualization import PerceptronAnimator     # imported AFTER the backend choice

    animator = PerceptronAnimator(X, y, w0, b0, learning_rate=args.lr, max_epochs=args.max_epochs,
                                  interactive=not args.save)
    if args.save:
        animator.save(args.save, fps=args.fps)
    else:
        animator.show()


if __name__ == "__main__":
    main()
