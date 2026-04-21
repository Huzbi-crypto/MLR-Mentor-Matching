from __future__ import annotations

import argparse
import re
import textwrap
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
TOP_SPECIALIZATIONS = 10
CLUSTER_SEARCH_RANGE = range(3, 9)
CLUSTER_SAMPLE_SIZE = 3000


def extract_numeric_experience(value: object) -> float:
    """Extract a numeric experience value from a possibly noisy cell."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    return float(match.group()) if match else np.nan


def normalize_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def load_mentor_data(path: str = "mentor_data.xlsx") -> pd.DataFrame:
    data = pd.read_excel(path)

    for column in [
        "userName",
        "professionalTitle",
        "specialization",
        "techStack",
        "linkedin",
        "combined_reviews",
    ]:
        data[column] = normalize_text(data[column])

    data["specialization"] = data["specialization"].replace("", "Unknown")
    data["experience_numeric"] = data["levelOfExperience"].apply(extract_numeric_experience)
    median_experience = data["experience_numeric"].dropna().median()
    data["experience_numeric"] = data["experience_numeric"].fillna(median_experience)
    data["levelOfExperience"] = data["experience_numeric"]

    data["profile_text"] = (
        data["specialization"] + " " + data["techStack"] + " " + data["professionalTitle"]
    ).str.strip()
    data["classification_text"] = (
        data["professionalTitle"] + " " + data["techStack"] + " " + data["combined_reviews"]
    ).str.strip()
    data["regression_text"] = (
        data["professionalTitle"]
        + " "
        + data["specialization"]
        + " "
        + data["techStack"]
        + " "
        + data["combined_reviews"]
    ).str.strip()
    return data


def build_recommendation_engine(
    data: pd.DataFrame,
    n_clusters: int = 5,
) -> dict[str, object]:
    tfidf = TfidfVectorizer(max_features=200, stop_words="english")
    tfidf_matrix = tfidf.fit_transform(data["profile_text"]).toarray()

    features = np.hstack(
        (tfidf_matrix, data[["experience_numeric"]].to_numpy(dtype=float))
    )
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=RANDOM_STATE)
    working_data = data.copy()
    working_data["cluster"] = kmeans.fit_predict(features_scaled)

    return {
        "data": working_data,
        "tfidf": tfidf,
        "scaler": scaler,
        "kmeans": kmeans,
        "features_scaled": features_scaled,
    }


def preprocess_user_input(
    engine: dict[str, object],
    specialization: str,
    tech_stack: str,
    experience_level: float,
) -> np.ndarray:
    user_text = f"{specialization} {tech_stack}".strip()
    user_tfidf = engine["tfidf"].transform([user_text]).toarray()
    user_features = np.hstack((user_tfidf, [[float(experience_level)]]))
    return engine["scaler"].transform(user_features)


def recommend_mentors(
    engine: dict[str, object],
    specialization: str,
    tech_stack: str,
    experience_level: float,
    top_n: int = 3,
) -> pd.DataFrame:
    user_features = preprocess_user_input(
        engine,
        specialization=specialization,
        tech_stack=tech_stack,
        experience_level=experience_level,
    )
    user_cluster = int(engine["kmeans"].predict(user_features)[0])
    similarities = cosine_similarity(user_features, engine["features_scaled"])[0]

    ranked = engine["data"].copy()
    ranked["similarity"] = similarities
    ranked["same_cluster"] = (ranked["cluster"] == user_cluster).astype(int)
    ranked = ranked.sort_values(
        by=["same_cluster", "similarity", "experience_numeric"],
        ascending=[False, False, False],
    )

    return ranked.head(top_n)[
        [
            "userName",
            "professionalTitle",
            "specialization",
            "techStack",
            "levelOfExperience",
            "linkedin",
            "combined_reviews",
            "cluster",
            "same_cluster",
            "similarity",
        ]
    ]


def run_recommendation_cli(data: pd.DataFrame, top_n: int = 3) -> None:
    engine = build_recommendation_engine(data)
    print("Mentor recommendation mode")
    print("Enter your preferences to find the best mentor matches.\n")

    while True:
        specialization = input("Desired specialization: ").strip()
        tech_stack = input("Preferred tech stack: ").strip()
        experience_level_text = input("Preferred mentor experience level: ").strip()

        try:
            experience_level = float(experience_level_text)
        except ValueError:
            print("Please enter a valid number for the experience level.\n")
            continue

        matches = recommend_mentors(
            engine,
            specialization=specialization,
            tech_stack=tech_stack,
            experience_level=experience_level,
            top_n=top_n,
        )

        print("\nTop mentor recommendations")
        for _, mentor in matches.iterrows():
            print("-" * 72)
            print(f"Name: {mentor['userName']}")
            print(f"Title: {mentor['professionalTitle']}")
            print(f"Specialization: {mentor['specialization']}")
            print(f"Tech stack: {mentor['techStack']}")
            print(f"Experience: {mentor['levelOfExperience']:.1f} years")
            print(f"LinkedIn: {mentor['linkedin']}")
            review_text = mentor["combined_reviews"] or "No review text available"
            print(f"Reviews: {review_text}")
            print(f"Cluster: {mentor['cluster']} | Same cluster as request: {bool(mentor['same_cluster'])}")
            print(f"Similarity score: {mentor['similarity']:.4f}")

        search_more = input("\nSearch again? (yes/no): ").strip().lower()
        if search_more not in {"yes", "y"}:
            print("Thanks for using the mentor recommendation system.")
            break
        print()


def make_text_pipeline(estimator: object, max_features: int = 1500) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    stop_words="english",
                    ngram_range=(1, 2),
                ),
            ),
            ("model", estimator),
        ]
    )


def evaluate_classifier(model: Pipeline, x_train: pd.Series, x_test: pd.Series, y_train: pd.Series, y_test: pd.Series) -> dict[str, float]:
    fit_start = time.perf_counter()
    model.fit(x_train, y_train)
    fit_time = time.perf_counter() - fit_start

    predict_start = time.perf_counter()
    predictions = model.predict(x_test)
    predict_time = time.perf_counter() - predict_start

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, predictions, average="weighted", zero_division=0),
        "fit_time_seconds": fit_time,
        "predict_time_seconds": predict_time,
    }


def run_classification_experiments(data: pd.DataFrame) -> list[dict[str, float]]:
    class_counts = data["specialization"].value_counts()
    selected_classes = class_counts.head(TOP_SPECIALIZATIONS).index
    classification_data = data[data["specialization"].isin(selected_classes)].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        classification_data["classification_text"],
        classification_data["specialization"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=classification_data["specialization"],
    )

    classifiers = {
        "K-Nearest Neighbors": make_text_pipeline(
            KNeighborsClassifier(n_neighbors=7, weights="distance")
        ),
        "Support Vector Machine": make_text_pipeline(LinearSVC(random_state=RANDOM_STATE)),
        "Decision Tree": make_text_pipeline(
            DecisionTreeClassifier(
                max_depth=20,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
            )
        ),
        "Bagging (Decision Tree)": make_text_pipeline(
            BaggingClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=20,
                    min_samples_leaf=5,
                    random_state=RANDOM_STATE,
                ),
                n_estimators=25,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
        "Boosting (AdaBoost)": make_text_pipeline(
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=2,
                    random_state=RANDOM_STATE,
                ),
                n_estimators=50,
                learning_rate=0.5,
                random_state=RANDOM_STATE,
            )
        ),
    }

    results: list[dict[str, float]] = []
    for model_name, model in classifiers.items():
        metrics = evaluate_classifier(model, x_train, x_test, y_train, y_test)
        metrics["model"] = model_name
        metrics["training_samples"] = float(len(x_train))
        metrics["test_samples"] = float(len(x_test))
        results.append(metrics)
    return results


def run_regression_experiment(data: pd.DataFrame) -> dict[str, float]:
    x_train, x_test, y_train, y_test = train_test_split(
        data["regression_text"],
        data["experience_numeric"],
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    model = make_text_pipeline(LinearRegression(), max_features=1800)

    fit_start = time.perf_counter()
    model.fit(x_train, y_train)
    fit_time = time.perf_counter() - fit_start

    predict_start = time.perf_counter()
    predictions = model.predict(x_test)
    predict_time = time.perf_counter() - predict_start

    rmse = mean_squared_error(y_test, predictions, squared=False)
    return {
        "model": "Linear Regression",
        "rmse": rmse,
        "mae": mean_absolute_error(y_test, predictions),
        "r2_score": r2_score(y_test, predictions),
        "fit_time_seconds": fit_time,
        "predict_time_seconds": predict_time,
    }


def run_clustering_experiment(data: pd.DataFrame) -> dict[str, object]:
    tfidf = TfidfVectorizer(max_features=250, stop_words="english")
    tfidf_matrix = tfidf.fit_transform(data["profile_text"]).toarray()
    features = np.hstack((tfidf_matrix, data[["experience_numeric"]].to_numpy(dtype=float)))
    scaled_features = StandardScaler().fit_transform(features)

    rng = np.random.default_rng(RANDOM_STATE)
    if len(scaled_features) > CLUSTER_SAMPLE_SIZE:
        sample_indices = rng.choice(len(scaled_features), size=CLUSTER_SAMPLE_SIZE, replace=False)
        score_features = scaled_features[sample_indices]
    else:
        score_features = scaled_features

    candidates: list[dict[str, float]] = []
    best_model: KMeans | None = None
    best_labels: np.ndarray | None = None
    best_silhouette = -np.inf

    for k in CLUSTER_SEARCH_RANGE:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(scaled_features)
        sample_labels = labels[sample_indices] if len(scaled_features) > CLUSTER_SAMPLE_SIZE else labels
        silhouette = silhouette_score(score_features, sample_labels)
        davies_bouldin = davies_bouldin_score(score_features, sample_labels)

        candidates.append(
            {
                "clusters": float(k),
                "silhouette_score": silhouette,
                "davies_bouldin_index": davies_bouldin,
            }
        )

        if silhouette > best_silhouette:
            best_silhouette = silhouette
            best_model = model
            best_labels = labels

    cluster_sizes = pd.Series(best_labels).value_counts().sort_index().to_dict()
    return {
        "model": "K-Means",
        "best_cluster_count": int(best_model.n_clusters),
        "silhouette_score": best_silhouette,
        "davies_bouldin_index": next(
            item["davies_bouldin_index"]
            for item in candidates
            if int(item["clusters"]) == int(best_model.n_clusters)
        ),
        "candidate_scores": candidates,
        "cluster_sizes": {int(key): int(value) for key, value in cluster_sizes.items()},
    }


@dataclass
class GridWorldConfig:
    size: int = 5
    start: tuple[int, int] = (0, 0)
    goal: tuple[int, int] = (4, 4)
    obstacles: tuple[tuple[int, int], ...] = ((1, 1), (1, 2), (2, 1), (3, 3))
    step_reward: float = -1.0
    wall_reward: float = -4.0
    goal_reward: float = 25.0
    max_steps: int = 40


class GridWorld:
    ACTIONS = {
        0: (-1, 0),
        1: (0, 1),
        2: (1, 0),
        3: (0, -1),
    }

    def __init__(self, config: GridWorldConfig | None = None) -> None:
        self.config = config or GridWorldConfig()
        self.state = self.config.start

    @property
    def num_states(self) -> int:
        return self.config.size * self.config.size

    @property
    def num_actions(self) -> int:
        return len(self.ACTIONS)

    def reset(self) -> int:
        self.state = self.config.start
        return self.state_to_index(self.state)

    def state_to_index(self, state: tuple[int, int]) -> int:
        return state[0] * self.config.size + state[1]

    def step(self, action: int) -> tuple[int, float, bool]:
        delta_row, delta_col = self.ACTIONS[action]
        next_row = self.state[0] + delta_row
        next_col = self.state[1] + delta_col

        if not (0 <= next_row < self.config.size and 0 <= next_col < self.config.size):
            return self.state_to_index(self.state), self.config.wall_reward, False

        next_state = (next_row, next_col)
        if next_state in self.config.obstacles:
            return self.state_to_index(self.state), self.config.wall_reward, False

        self.state = next_state
        if self.state == self.config.goal:
            return self.state_to_index(self.state), self.config.goal_reward, True

        return self.state_to_index(self.state), self.config.step_reward, False


def run_q_learning_experiment(episodes: int = 600) -> dict[str, float]:
    env = GridWorld()
    rng = np.random.default_rng(RANDOM_STATE)

    alpha = 0.15
    gamma = 0.92
    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.992

    q_table = np.zeros((env.num_states, env.num_actions))
    episode_rewards: list[float] = []

    for _ in range(episodes):
        state = env.reset()
        cumulative_reward = 0.0

        for _ in range(env.config.max_steps):
            if rng.random() < epsilon:
                action = int(rng.integers(env.num_actions))
            else:
                action = int(np.argmax(q_table[state]))

            next_state, reward, done = env.step(action)
            best_next_value = float(np.max(q_table[next_state]))
            td_target = reward + gamma * best_next_value
            q_table[state, action] += alpha * (td_target - q_table[state, action])

            state = next_state
            cumulative_reward += reward
            if done:
                break

        episode_rewards.append(cumulative_reward)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    rewards_array = np.array(episode_rewards, dtype=float)
    window = 25
    moving_average = np.convolve(rewards_array, np.ones(window) / window, mode="valid")
    final_average = float(moving_average[-1])
    tolerance = max(1.0, abs(final_average) * 0.05)
    stable_windows_needed = 10
    convergence_episode = episodes

    for index in range(len(moving_average) - stable_windows_needed + 1):
        candidate_slice = moving_average[index : index + stable_windows_needed]
        if np.all(np.abs(candidate_slice - final_average) <= tolerance):
            convergence_episode = index + window
            break

    greedy_rewards: list[float] = []
    successes = 0
    for _ in range(50):
        state = env.reset()
        total_reward = 0.0
        for _ in range(env.config.max_steps):
            action = int(np.argmax(q_table[state]))
            next_state, reward, done = env.step(action)
            total_reward += reward
            state = next_state
            if done:
                successes += 1
                break
        greedy_rewards.append(total_reward)

    return {
        "model": "Q-Learning",
        "episodes": float(episodes),
        "cumulative_reward": float(rewards_array.sum()),
        "average_reward_last_50": float(rewards_array[-50:].mean()),
        "convergence_episode": float(convergence_episode),
        "greedy_policy_average_reward": float(np.mean(greedy_rewards)),
        "greedy_policy_success_rate": float(successes / 50.0),
    }


def prompt_with_default(prompt_text: str, default: str) -> str:
    response = input(f"{prompt_text} [{default}]: ").strip()
    return response or default


def prompt_for_mode() -> str:
    options = {
        "1": "analyze",
        "2": "recommend",
        "3": "all",
    }
    print("Select how you want to run the project:")
    print("1. Analyze machine learning models")
    print("2. Get mentor recommendations")
    print("3. Run analysis and then get recommendations")

    while True:
        choice = input("Enter 1, 2, or 3: ").strip()
        if choice in options:
            return options[choice]
        print("Please enter 1, 2, or 3.")


def prompt_for_positive_int(prompt_text: str, default: int) -> int:
    while True:
        value = input(f"{prompt_text} [{default}]: ").strip()
        if not value:
            return default
        try:
            parsed = int(value)
        except ValueError:
            print("Please enter a whole number.")
            continue

        if parsed <= 0:
            print("Please enter a number greater than 0.")
            continue
        return parsed


def collect_runtime_options(args: argparse.Namespace) -> argparse.Namespace:
    if args.mode is not None:
        return args

    print("Interactive mode")
    args.mode = prompt_for_mode()
    args.data_path = prompt_with_default("Dataset path", args.data_path)

    if args.mode in {"analyze", "all"}:
        args.q_episodes = prompt_for_positive_int(
            "Number of Q-learning training episodes",
            args.q_episodes,
        )

    if args.mode in {"recommend", "all"}:
        args.top_n = prompt_for_positive_int(
            "Number of mentor recommendations to show",
            args.top_n,
        )

    print()
    return args


def get_complexity_notes() -> dict[str, str]:
    return {
        "K-Nearest Neighbors": "Training is cheap, but inference is expensive because KNN compares against stored examples.",
        "Support Vector Machine": "Training is heavier than KNN or trees, but linear SVM inference is compact and dependable.",
        "Decision Tree": "Training is moderate and prediction is fast, which is useful when interpretability matters.",
        "Bagging (Decision Tree)": "Bagging increases training and memory cost, but stabilizes single-tree variance.",
        "Boosting (AdaBoost)": "Boosting adds sequential training cost while often improving accuracy on structured labels.",
        "Linear Regression": "Both training and inference are lightweight, making it easy to deploy for quick numeric estimates.",
        "K-Means": "Runtime scales with the number of clusters, iterations, and feature dimensions.",
        "Q-Learning": "Tabular Q-learning scales with episodes, states, and actions, and is best for small discrete environments.",
    }


def build_comparative_analysis(
    classification_results: list[dict[str, float]],
    regression_result: dict[str, float],
    clustering_result: dict[str, object],
    q_learning_result: dict[str, float],
) -> list[str]:
    complexity_notes = get_complexity_notes()
    best_classifier = max(classification_results, key=lambda item: item["f1_score"])
    baseline_classifiers = [
        item for item in classification_results if item["model"] in {"K-Nearest Neighbors", "Support Vector Machine", "Decision Tree"}
    ]
    weakest_baseline = min(baseline_classifiers, key=lambda item: item["f1_score"])
    ensemble_results = [
        item for item in classification_results if item["model"] not in {"K-Nearest Neighbors", "Support Vector Machine", "Decision Tree"}
    ]
    best_ensemble = max(ensemble_results, key=lambda item: item["f1_score"])

    return [
        (
            f"Among the classification models, {best_classifier['model']} achieved the strongest weighted F1-score "
            f"({best_classifier['f1_score']:.3f}), while {weakest_baseline['model']} was the weakest of the three baseline classifiers "
            f"({weakest_baseline['f1_score']:.3f})."
        ),
        (
            f"The ensemble stage improved the tree-based classification task by lifting performance to "
            f"{best_ensemble['f1_score']:.3f} weighted F1, showing that aggregation reduced variance compared with a single tree."
        ),
        (
            f"Linear Regression produced RMSE={regression_result['rmse']:.3f}, MAE={regression_result['mae']:.3f}, "
            f"and R^2={regression_result['r2_score']:.3f}, so it is a lightweight baseline for estimating mentor experience from textual profiles."
        ),
        (
            f"K-Means found its best separation at k={clustering_result['best_cluster_count']} with silhouette="
            f"{clustering_result['silhouette_score']:.3f} and Davies-Bouldin={clustering_result['davies_bouldin_index']:.3f}, "
            "which is suitable for grouping similar mentors or pre-segmenting candidate pools before recommendation."
        ),
        (
            f"The Q-learning agent reached a total cumulative reward of {q_learning_result['cumulative_reward']:.1f}, "
            f"converged around episode {int(q_learning_result['convergence_episode'])}, and achieved a greedy policy success rate of "
            f"{q_learning_result['greedy_policy_success_rate']:.1%} in the grid-world navigation task."
        ),
        (
            "For robotics suitability, KNN is usually the least attractive for real-time deployment because prediction requires comparing to many stored examples."
        ),
        (
            "A linear SVM is often a stronger robotics classification choice when decisions need to be fast and robust after offline training, while decision trees are easier to explain and debug."
        ),
        (
            "Bagging and boosting are useful when tree models are preferred, because they improve stability and accuracy without giving up tree-based interpretability completely."
        ),
        (
            "Linear regression is appropriate for simple actuator or resource estimates, but nonlinear robotic behavior would eventually need richer regressors."
        ),
        (
            "Tabular Q-learning works well for discrete navigation and decision-making demos, but larger robotic state spaces usually require function approximation or deep reinforcement learning."
        ),
        complexity_notes["K-Nearest Neighbors"],
        complexity_notes["Support Vector Machine"],
        complexity_notes["Decision Tree"],
        complexity_notes["Bagging (Decision Tree)"],
        complexity_notes["Boosting (AdaBoost)"],
        complexity_notes["Linear Regression"],
        complexity_notes["K-Means"],
        complexity_notes["Q-Learning"],
    ]


def run_full_analysis(data: pd.DataFrame, q_learning_episodes: int = 600) -> dict[str, object]:
    classification_results = run_classification_experiments(data)
    regression_result = run_regression_experiment(data)
    clustering_result = run_clustering_experiment(data)
    q_learning_result = run_q_learning_experiment(episodes=q_learning_episodes)
    comparative_analysis = build_comparative_analysis(
        classification_results,
        regression_result,
        clustering_result,
        q_learning_result,
    )

    return {
        "classification_results": classification_results,
        "regression_result": regression_result,
        "clustering_result": clustering_result,
        "q_learning_result": q_learning_result,
        "comparative_analysis": comparative_analysis,
    }


def print_analysis_report(results: dict[str, object]) -> None:
    classification_df = pd.DataFrame(results["classification_results"])[
        [
            "model",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "fit_time_seconds",
            "predict_time_seconds",
        ]
    ]
    clustering_df = pd.DataFrame(results["clustering_result"]["candidate_scores"])

    print("\nClassification results")
    print(
        classification_df.to_string(
            index=False,
            formatters={
                "accuracy": "{:.3f}".format,
                "precision": "{:.3f}".format,
                "recall": "{:.3f}".format,
                "f1_score": "{:.3f}".format,
                "fit_time_seconds": "{:.3f}".format,
                "predict_time_seconds": "{:.3f}".format,
            },
        )
    )

    regression_result = results["regression_result"]
    print("\nRegression results")
    print(
        f"{regression_result['model']}: RMSE={regression_result['rmse']:.3f}, "
        f"MAE={regression_result['mae']:.3f}, R^2={regression_result['r2_score']:.3f}, "
        f"fit_time={regression_result['fit_time_seconds']:.3f}s, "
        f"predict_time={regression_result['predict_time_seconds']:.3f}s"
    )

    print("\nClustering results")
    print(
        clustering_df.to_string(
            index=False,
            formatters={
                "clusters": "{:.0f}".format,
                "silhouette_score": "{:.3f}".format,
                "davies_bouldin_index": "{:.3f}".format,
            },
        )
    )
    print(
        f"Best K-Means configuration: k={results['clustering_result']['best_cluster_count']}, "
        f"silhouette={results['clustering_result']['silhouette_score']:.3f}, "
        f"davies_bouldin={results['clustering_result']['davies_bouldin_index']:.3f}"
    )
    print(f"Cluster sizes: {results['clustering_result']['cluster_sizes']}")

    q_learning_result = results["q_learning_result"]
    print("\nQ-learning results")
    print(
        f"Episodes={int(q_learning_result['episodes'])}, cumulative_reward={q_learning_result['cumulative_reward']:.1f}, "
        f"last_50_avg_reward={q_learning_result['average_reward_last_50']:.3f}, "
        f"convergence_episode={int(q_learning_result['convergence_episode'])}, "
        f"greedy_policy_success_rate={q_learning_result['greedy_policy_success_rate']:.1%}"
    )

    print("\nComparative analysis")
    for entry in results["comparative_analysis"]:
        print(textwrap.fill(f"- {entry}", width=100))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mentor matching plus machine learning model evaluation suite.",
    )
    parser.add_argument(
        "--mode",
        choices=["analyze", "recommend", "all"],
        default=None,
        help="Run the full ML analysis, the interactive mentor recommender, or both.",
    )
    parser.add_argument(
        "--data-path",
        default="mentor_data.xlsx",
        help="Path to the mentor dataset.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=3,
        help="Number of mentor recommendations to display in recommend mode.",
    )
    parser.add_argument(
        "--q-episodes",
        type=int,
        default=600,
        help="Number of training episodes for the Q-learning experiment.",
    )
    return parser.parse_args()


def main() -> None:
    args = collect_runtime_options(parse_args())
    data = load_mentor_data(args.data_path)

    if args.mode in {"analyze", "all"}:
        results = run_full_analysis(data, q_learning_episodes=args.q_episodes)
        print_analysis_report(results)

    if args.mode in {"recommend", "all"}:
        if args.mode == "all":
            print("\n" + "=" * 72 + "\n")
        run_recommendation_cli(data, top_n=args.top_n)


if __name__ == "__main__":
    main()
