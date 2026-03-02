import streamlit as st
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import numpy as np
from sklearn.datasets import make_moons, make_circles, make_classification
from sklearn.model_selection import train_test_split

def generate_dataset(name, noise):
    if name == "Moons":
        X, y = make_moons(n_samples=500, noise=noise, random_state=42)

    elif name == "Circles":
        X, y = make_circles(n_samples=500, noise=noise, factor=0.5, random_state=42)

    elif name == "Classification":
        X, y = make_classification(
            n_samples=500,
            n_features=2,
            n_redundant=0,
            n_informative=2,
            n_clusters_per_class=1,
            class_sep=1.0,
            random_state=42
        )

    return train_test_split(X, y, test_size=0.3, random_state=42)


def train_models(X_train, X_test, y_train, y_test, max_depth, n_estimators):
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    forest = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )

    tree.fit(X_train, y_train)
    forest.fit(X_train, y_train)

    tree_acc = tree.score(X_test, y_test)
    forest_acc = forest.score(X_test, y_test)

    return tree, forest, tree_acc, forest_acc


def plot_decision_boundary(model, X, y, title):
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    fig, ax = plt.subplots()

    ax.contourf(xx, yy, Z, alpha=0.3)
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolor="k", s=20)

    ax.set_title(title)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

    return fig


st.title("Decision Tree vs Random Forest Visualizer")

st.sidebar.header("Controls")

dataset_name = st.sidebar.selectbox(
    "Dataset",
    ["Moons", "Circles", "Classification"]
)

noise = st.sidebar.slider("Noise Level", 0.0, 0.5, 0.2)
max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
n_estimators = st.sidebar.slider("Number of Trees (Random Forest)", 1, 200, 50)

X_train, X_test, y_train, y_test = generate_dataset(dataset_name, noise)

tree, forest, tree_acc, forest_acc = train_models(
    X_train, X_test, y_train, y_test,
    max_depth,
    n_estimators
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Decision Tree")
    fig1 = plot_decision_boundary(tree, X_train, y_train, "Decision Tree Boundary")
    st.pyplot(fig1)
    st.metric("Accuracy", f"{tree_acc:.3f}")

with col2:
    st.subheader("Random Forest")
    fig2 = plot_decision_boundary(forest, X_train, y_train, "Random Forest Boundary")
    st.pyplot(fig2)
    st.metric("Accuracy", f"{forest_acc:.3f}")

st.markdown("---")

st.markdown("""
### Why Random Forest Looks Smoother

A single decision tree can change a lot even if the data changes a little.

Random Forest builds many trees on different samples and averages their predictions.

Because of this averaging, the final decision boundary becomes more stable and smoother.
""")

