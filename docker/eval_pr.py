"""Precision/recall summary for SSGM result.txt using the same score parser and
ground truth as analyze-scenenet-209.py (scene 209, source frame 67, 300 frames)."""
import sys, re
txt = open(sys.argv[1] if len(sys.argv) > 1 else "result.txt").read()
blocks = txt.split("query")[1:]
scores = []
for b in blocks:
    p1 = float(re.search(r"P1: ([0-9.]+)", b).group(1))
    if p1 < 0.2:
        scores.append(0.0); continue
    p2 = float(re.search(r"P2: ([0-9.]+)", b).group(1))
    p3 = float(re.search(r"max_same_angle_count is : ([0-9.]+)", b).group(1))
    scores.append(p1 + 5 * p2 + 2 * p3)
n = len(scores)
gt = [1 if (0 <= i <= 74 or 167 <= i <= 213 or 293 <= i <= 299) else 0 for i in range(n)]
print("[eval] frames scored: %d, positives in GT: %d" % (n, sum(gt)))
best = (0, 0, 0, 0); r_at_p1 = 0.0; pr = []
for t in sorted(set(scores), reverse=True):
    tp = sum(1 for s, g in zip(scores, gt) if s >= t and g)
    fp = sum(1 for s, g in zip(scores, gt) if s >= t and not g)
    fn = sum(gt) - tp
    p = tp / (tp + fp) if tp + fp else 0; r = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * p * r / (p + r) if p + r else 0
    pr.append((r, p))
    if f1 > best[0]: best = (f1, p, r, t)
    if p == 1.0: r_at_p1 = max(r_at_p1, r)
pr = [(0.0, 1.0)] + sorted(pr)
ap = sum((pr[i + 1][0] - pr[i][0]) * (pr[i + 1][1] + pr[i][1]) / 2 for i in range(len(pr) - 1))
print("[eval] max F1 = %.3f at threshold %.2f (P=%.3f, R=%.3f)" % (best[0], best[3], best[1], best[2]))
print("[eval] recall at 100%% precision = %.3f" % r_at_p1)
print("[eval] P-R area (trapezoid over distinct thresholds) = %.3f" % ap)
