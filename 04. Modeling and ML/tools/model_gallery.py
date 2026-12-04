"""Small, offline model demonstrations for section 2.2 of the lecture."""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np
from IPython.display import HTML
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK = "#276BB0", "#DE793D", "#25364A"
COLORS = [BLUE, ORANGE]
CMAP = LinearSegmentedColormap.from_list("class_probability", ["#BDD7F0", "#FFFFFF", "#F4C7A5"])
LIMITS = ((-1.55, 2.55), (-0.95, 1.65))
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 15,
    "axes.labelsize": 12, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "figure.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#B6C2CF", "savefig.facecolor": "white",
}
PANELS = [
    ("linear", 'Linear', 'One line for all examples',
     'A fitted line predicts delivery time from distance. Dashed lines show residuals.'),
    ("logistic", 'Logreg', 'Weighted sum → probability',
     'Logistic regression separates two classes with a line. The sigmoid turns a score into a probability.'),
    ("knn", "kNN", 'Let the nearest neighbors decide',
     'Four of the five nearest neighbors are triangles and one is a circle. The triangles win the vote.'),
    ("tree", 'Tree', 'One question at a time',
     'A depth-two tree splits the plane using feature thresholds. The actual conditions are shown on the right.'),
    ("forest", 'Forest', 'Different trees → one prediction',
     'Three trees trained on bootstrap samples make different predictions. The forest averages their probabilities.'),
    ("boosting", 'Boosting', 'Each new step uses the previous errors',
     'Boosting boundaries after one, six and thirty-six trees. Rings mark the largest errors from the previous displayed stage.'),
    ("network", 'Neural net', 'Learning to transform the features',
     "Left: the neural network's curved boundary in the original coordinates. Right: the same examples in the last hidden layer, where the boundary is a straight line."),
]


def _figure(title, caption):
    fig = plt.figure(figsize=(11.4, 4.8))
    fig.text(.04, .94, title, fontsize=21, weight="bold")
    fig.text(.04, .055, caption, fontsize=15)
    return fig


def _points(ax, x, y, *, alpha=.95, size=32):
    for label, marker in [(0, "o"), (1, "^")]:
        ax.scatter(*x[y == label].T, s=size, marker=marker, c=COLORS[label],
                   edgecolors="white", linewidths=.5, alpha=alpha, zorder=3)


def _axes(ax, limits=LIMITS, ticks=False):
    ax.set(xlim=limits[0], ylim=limits[1], xlabel="$x_1$", ylabel="$x_2$")
    ax.set_aspect("equal", adjustable="box")
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])


def _mesh(limits=LIMITS):
    xx, yy = np.meshgrid(np.linspace(*limits[0], 180), np.linspace(*limits[1], 130))
    return xx, yy, np.c_[xx.ravel(), yy.ravel()]


def _surface(ax, predict, x, y, *, limits=LIMITS, points=True):
    xx, yy, grid = _mesh(limits)
    probability = predict(grid).reshape(xx.shape)
    ax.contourf(xx, yy, probability, levels=np.linspace(0, 1, 17), cmap=CMAP, vmin=0, vmax=1)
    if probability.min() < .5 < probability.max():
        ax.contour(xx, yy, probability, levels=[.5], colors=[INK], linewidths=1.5)
    if points:
        _points(ax, x, y)
    _axes(ax, limits)


def _arrow(fig, start, end):
    fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure,
                                  arrowstyle="-|>", mutation_scale=17,
                                  linewidth=1.7, color="#7D8DA1"))


def _linear():
    rng = np.random.default_rng(17)
    distance = np.linspace(.5, 10, 26)
    minutes = 5 + 1.7 * distance + rng.normal(0, 2, len(distance))
    model = LinearRegression().fit(distance[:, None], minutes)
    fig = _figure('Linear regression', PANELS[0][2])
    ax = fig.add_axes([.08, .24, .52, .59])
    ax.scatter(distance, minutes, c=BLUE, s=36, edgecolor="white", zorder=3)
    xx = np.linspace(0, 10.5, 100)
    ax.plot(xx, model.predict(xx[:, None]), c=INK, lw=2)
    for i in [2, 6, 10, 17, 21]:
        ax.plot([distance[i]] * 2, [minutes[i], model.predict([[distance[i]]])[0]],
                ls="--", color="#8B98A7", lw=1.4)
    query = 7.5
    prediction = model.predict([[query]])[0]
    ax.scatter(query, prediction, marker="*", s=230, color=ORANGE, edgecolor="white", zorder=5)
    ax.set(xlabel='Distance, km', ylabel='Time, min', xlim=(0, 10.5), ylim=(0, 27))
    fig.text(.68, .74, f"ŷ = {model.intercept_:.1f} + {model.coef_[0]:.1f} · x", fontsize=19)
    fig.text(.68, .53, '7.5 km', fontsize=21)
    fig.text(.68, .32, f'≈ {prediction:.0f} min', fontsize=32, weight="bold", color=ORANGE)
    _arrow(fig, (.735, .49), (.735, .415))
    return fig


def _logistic(x, y):
    model = LogisticRegression(C=1).fit(x, y)
    fig = _figure('Logistic regression', PANELS[1][2])
    ax = fig.add_axes([.07, .25, .41, .57])
    _surface(ax, lambda a: model.predict_proba(a)[:, 1], x, y)
    right = fig.add_axes([.60, .27, .34, .52])
    z = np.linspace(-6, 6, 300)
    right.plot(z, 1 / (1 + np.exp(-z)), color=INK, lw=2.6)
    right.axhline(.5, color="#9BA7B5", lw=1, ls="--")
    right.axvline(0, color="#9BA7B5", lw=1, ls="--")
    right.set(xlabel="$z = w_1 x_1 + w_2 x_2 + b$", ylabel="$P(y=1)$",
              ylim=(-.04, 1.04), yticks=[0, .5, 1], xticks=[-6, 0, 6])
    query = np.array([[.6, .1]])
    score = model.decision_function(query)[0]
    p = model.predict_proba(query)[0, 1]
    ax.scatter(*query[0], s=230, marker="*", color="white", edgecolor=INK, zorder=5)
    right.scatter(score, p, s=150, marker="*", color=ORANGE, edgecolor="white", zorder=5)
    right.annotate(f"{p:.0%}", (score, p), xytext=(12, -40), textcoords="offset points", fontsize=16)
    return fig


def _knn(x, y):
    query = np.array([[.6, .1]])
    distances, indices = NearestNeighbors(n_neighbors=5).fit(x).kneighbors(query)
    indices = indices[0]
    votes = y[indices]
    fig = _figure('k-nearest neighbors', PANELS[2][2])
    ax = fig.add_axes([.07, .24, .52, .61])
    _points(ax, x, y, alpha=.3)
    for index in indices:
        ax.plot([query[0, 0], x[index, 0]], [query[0, 1], x[index, 1]],
                color="#7C8DA2", lw=1.1, zorder=1)
    _points(ax, x[indices], votes, size=75)
    ax.add_patch(Circle(query[0], distances[0, -1], fill=False, ls="--", lw=1.4, edgecolor=INK))
    ax.scatter(*query[0], marker="*", color="white", edgecolor=INK, s=250, zorder=6)
    _axes(ax)
    vote_ax = fig.add_axes([.68, .57, .25, .17])
    vote_ax.set(xlim=(-.6, 4.6), ylim=(-.6, .6))
    for i, label in enumerate(sorted(votes)):
        vote_ax.scatter(i, 0, s=180, marker=["o", "^"][label], color=COLORS[label])
    vote_ax.axis("off")
    fig.text(.68, .79, '5 neighbors', fontsize=20)
    fig.text(.68, .40, f'{int(sum(votes))} out of 5', fontsize=32, weight="bold", color=ORANGE)
    fig.text(.68, .30, 'Class ▲', fontsize=19, color=ORANGE)
    return fig


def _tree(x, y):
    model = DecisionTreeClassifier(max_depth=2, random_state=42).fit(x, y)
    fig = _figure('Decision tree', PANELS[3][2])
    ax = fig.add_axes([.06, .24, .42, .60])
    _surface(ax, lambda a: model.predict_proba(a)[:, 1], x, y)
    tree_ax = fig.add_axes([.52, .25, .45, .57])
    tree_ax.set(xlim=(0, 1), ylim=(0, 1))
    tree_ax.axis("off")
    tree = model.tree_

    def draw(node, left, right, depth):
        center, height = (left + right) / 2, .91 - .37 * depth
        leaf = tree.children_left[node] == tree.children_right[node]
        label = int(tree.value[node].ravel().argmax())
        text = ["●", "▲"][label] if leaf else f"$x_{tree.feature[node] + 1}$ ≤ {tree.threshold[node]:.2f}"
        tree_ax.text(center, height, text, ha="center", va="center",
                     fontsize=20 if leaf else 13, color=COLORS[label] if leaf else INK,
                     bbox=dict(boxstyle="round,pad=.45", fc="white", ec=COLORS[label] if leaf else "#A5B2C0"), zorder=3)
        if not leaf:
            for child, a, b, answer in [(tree.children_left[node], left, center, 'yes'),
                                        (tree.children_right[node], center, right, 'no')]:
                end = ((a + b) / 2, height - .37)
                tree_ax.plot([center, end[0]], [height, end[1]], color="#9CAABC", lw=1.4)
                tree_ax.text((center + end[0]) / 2, height - .16, answer, ha="center", fontsize=11,
                             bbox=dict(fc="white", ec="none", pad=1))
                draw(child, a, b, depth + 1)

    draw(0, 0, 1, 0)
    return fig


def _forest(x, y):
    model = RandomForestClassifier(n_estimators=3, max_depth=3, max_features=1,
                                   bootstrap=True, random_state=12).fit(x, y)
    fig = _figure('Random forest', PANELS[4][2])
    for i, tree in enumerate(model.estimators_):
        ax = fig.add_axes([.07, .68 - i * .235, .25, .18])
        _surface(ax, lambda a, tree=tree: tree.predict_proba(a)[:, 1], x, y, points=False)
        ax.set(xlabel="", ylabel="")
        ax.text(-.20, .5, str(i + 1), transform=ax.transAxes, va="center", fontsize=18, color="#738196")
        _arrow(fig, (.34, .765 - i * .235), (.51, .535))
    ax = fig.add_axes([.56, .26, .38, .56])
    _surface(ax, lambda a: model.predict_proba(a)[:, 1], x, y)
    ax.set_title('Average probability', pad=12)
    return fig


def _boosting(x, y):
    model = GradientBoostingClassifier(n_estimators=36, max_depth=2, learning_rate=.12,
                                       random_state=42).fit(x, y)
    xx, yy, grid = _mesh()
    grid_stages = list(model.staged_predict_proba(grid))
    data_stages = list(model.staged_predict_proba(x))
    fig = _figure('Gradient boosting', PANELS[5][2])
    stages = [1, 6, 36]
    for i, stage in enumerate(stages):
        ax = fig.add_axes([.055 + i * .324, .28, .27, .52])
        p = grid_stages[stage - 1][:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, p, levels=np.linspace(0, 1, 17), cmap=CMAP, vmin=0, vmax=1)
        ax.contour(xx, yy, p, levels=[.5], colors=[INK], linewidths=1.3)
        _points(ax, x, y, size=22)
        _axes(ax)
        ax.set_title(['1 tree', '6 trees', '36 trees'][i], pad=15)
        if i:
            ax.set_ylabel("")
            previous = data_stages[stages[i - 1] - 1][:, 1]
            hardest = np.argsort(np.abs(y - previous))[-5:]
            ax.scatter(*x[hardest].T, s=115, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=5)
            _arrow(fig, (.335 + (i - 1) * .324, .535), (.371 + (i - 1) * .324, .535))
    fig.text(.055, .18, '○  Largest errors from the previous displayed stage', fontsize=11, color="#63758B")
    return fig


def _network(x, y):
    model = MLPClassifier(hidden_layer_sizes=(8, 2), activation="tanh", solver="lbfgs",
                          alpha=.1, max_iter=1500, random_state=42).fit(x, y)
    hidden = x.copy()
    for weights, bias in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        hidden = np.tanh(hidden @ weights + bias)

    def last_layer(h):
        return (1 / (1 + np.exp(-(h @ model.coefs_[-1] + model.intercepts_[-1])))).ravel()

    np.testing.assert_allclose(last_layer(hidden), model.predict_proba(x)[:, 1], atol=1e-10)
    fig = _figure('Neural net', PANELS[6][2])
    ax = fig.add_axes([.055, .26, .39, .56])
    _surface(ax, lambda a: model.predict_proba(a)[:, 1], x, y)
    ax.set_title('Original features', pad=12)
    right = fig.add_axes([.605, .26, .33, .56])
    _surface(right, last_layer, hidden, y, limits=((-1.12, 1.12), (-1.12, 1.12)))
    right.set(xlabel="$h_1$", ylabel="$h_2$")
    right.set_title('Learned features', pad=12)
    query_index = 37
    for axes, point in [(ax, x[query_index]), (right, hidden[query_index])]:
        axes.scatter(*point, s=160, facecolors="none", edgecolors=INK, linewidths=1.5, zorder=6)
    _arrow(fig, (.47, .535), (.58, .535))
    fig.text(.525, .59, 'Layers', ha="center", fontsize=15)
    fig.text(.525, .42, "2 → 8 → 2", ha="center", fontsize=12, color="#63758B")
    return fig


def render_panels(output_dir=None):
    """Fit deterministic toy models without changing the notebook's random state."""
    output_dir = Path(output_dir) if output_dir else ROOT / "outputs/v3"
    output_dir.mkdir(parents=True, exist_ok=True)
    x, y = make_moons(n_samples=90, noise=.15, random_state=19)
    paths = []
    builders = [_linear, _logistic, _knn, _tree, _forest, _boosting, _network]
    with plt.rc_context(STYLE):
        for (slug, *_), builder in zip(PANELS, builders):
            fig = builder() if slug == "linear" else builder(x, y)
            path = output_dir / f"models_22_{slug}.png"
            fig.savefig(path, dpi=145)
            plt.close(fig)
            paths.append(path)
    return paths


def model_gallery(output_dir=None):
    """Return an embedded, script-free gallery; also save its standalone HTML."""
    paths = render_panels(output_dir)
    uid = "models-" + uuid4().hex[:10]
    radio, tabs, slides, selectors = [], [], [], []
    for i, ((slug, name, caption, alt), path) in enumerate(zip(PANELS, paths)):
        tab_id = f"{uid}-{slug}"
        radio.append(f'<input class="model-choice" type="radio" name="{uid}" id="{tab_id}"'
                     f' aria-label="{escape(name)}" {"checked" if i == 0 else ""}>')
        tabs.append(f'<label for="{tab_id}">{i + 1}. {escape(name)}</label>')
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        slides.append(f'<figure class="model-slide panel-{i}" aria-label="{escape(name)}">'
                      f'<img src="data:image/png;base64,{encoded}" alt="{escape(alt)}" '
                      f'width="1653" height="696"></figure>')
        selectors.append(f'#{tab_id}:checked ~ .model-slides .panel-{i} {{ display: block; }}')
        selectors.append(f'#{tab_id}:checked ~ .model-tabs label[for="{tab_id}"] '
                         '{ background: #25364A; color: white; border-color: #25364A; }')
        selectors.append(f'#{tab_id}:focus-visible ~ .model-tabs label[for="{tab_id}"] '
                         '{ outline: 3px solid #DE793D; outline-offset: 2px; }')
        if slug not in {"linear", "knn"}:
            selectors.append(f'#{tab_id}:checked ~ .model-footnote .model-scale {{ visibility:visible; }}')
    styles = f"""
    #{uid} {{ width:100%; max-width:1140px; margin:12px auto; color:#25364A;
        font-family:system-ui,sans-serif; background:white; border:1px solid #DDE4EB;
        border-radius:14px; padding:14px 12px 10px; box-sizing:border-box; }}
    #{uid} .model-choice {{ position:absolute; opacity:0; width:1px; height:1px; }}
    #{uid} .model-tabs {{ display:flex; flex-wrap:wrap; gap:6px; padding:0 4px 10px; }}
    #{uid} .model-tabs label {{ margin:0; cursor:pointer; border:1px solid #DDE4EB;
        border-radius:7px; padding:8px 10px; font-size:14px; line-height:1.35;
        font-weight:500; background:#F4F7FA; user-select:none; }}
    #{uid} .model-tabs label:hover {{ background:#E6EEF6; }}
    #{uid} .model-slide {{ display:none; margin:0; padding:0; }}
    #{uid} .model-slide img {{ display:block; width:100%; height:auto; margin:0; }}
    #{uid} .model-footnote {{ margin:0 14px; font-size:11px; color:#718096;
        display:flex; justify-content:space-between; align-items:center; gap:12px; }}
    #{uid} .model-scale {{ display:inline-flex; align-items:center; gap:6px; visibility:hidden; }}
    #{uid} .model-gradient {{ display:inline-block; width:72px; height:8px;
        background:linear-gradient(90deg,#BDD7F0,#FFFFFF,#F4C7A5); border:1px solid #DDE4EB; }}
    {''.join(selectors)}
    @media print {{ #{uid} .model-tabs {{ display:none; }}
        #{uid} .model-slide {{ display:block !important; break-inside:avoid; }} }}
    """
    fragment = (f'<style>{styles}</style><section id="{uid}" aria-label="Model demonstrations">'
                + "".join(radio) + '<div class="model-tabs">' + "".join(tabs) + '</div>'
                + '<div class="model-slides">' + "".join(slides) + '</div>'
                + '<p class="model-footnote">Toy data<span class="model-scale" '
                'aria-label="Background color: probability of the triangle class from zero to one">'
                'P(▲)&nbsp; 0 <span class="model-gradient"></span> 1</span></p></section>')
    standalone = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                  '<meta name="viewport" content="width=device-width, initial-scale=1">'
                  '<title>AI in ML · Common models</title></head>'
                  '<body style="margin:24px;background:#F5F7FA">' + fragment + '</body></html>')
    (paths[0].parent / "models_22_gallery.html").write_text(standalone, encoding="utf-8")
    return HTML(fragment)


if __name__ == "__main__":
    model_gallery()
    print("Saved seven model demonstrations and outputs/v3/models_22_gallery.html")
