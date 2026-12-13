import math
import os
from typing import Tuple, List

import matplotlib.pyplot as plt
import numpy as np

from ..common.logger.logger import print_log
from ..repo.repo import Repo


class Visualizer:
    SPLIT_COL = 'split'
    BATCH_COL = 'batch'
    EPOCH_COL = 'epoch'
    DEVICE_COL = 'device'
    _BASE_COLS = {SPLIT_COL, BATCH_COL, EPOCH_COL, DEVICE_COL}

    @staticmethod
    def _feature_columns(columns) -> list[str]:
        return [col for col in columns if col not in Visualizer._BASE_COLS]

    @staticmethod
    def display_df(
            repo: Repo
    ):
        df = repo.observer.get_pandas()
        if df.empty:
            return df

        df = df.drop(columns=[Visualizer.BATCH_COL, Visualizer.DEVICE_COL], errors='ignore')

        return df.groupby(
            [Visualizer.EPOCH_COL, Visualizer.SPLIT_COL]
        ).mean(numeric_only=True)

    @staticmethod
    def visualize_repo(
            repo: Repo,
            style_no: int = 12,
            n_cols: int = 3,
            cell_size: Tuple[float, float] = (5.0, 2.5),
            wspace: float = 1 / 3,
            hspace: float = 1 / 3,
    ):
        df = repo.observer.get_pandas()
        features_2_draw = Visualizer._feature_columns(df.columns)
        if df.empty or not features_2_draw:
            print_log(
                title="Visualizer",
                content="No tracked features to visualize",
            )
            return

        plt.style.use(
            plt.style.available[style_no]
        )

        all_splits = ['train', 'val']
        n_rows = math.ceil(len(features_2_draw) / n_cols)

        fig, axs = plt.subplots(nrows=n_rows, ncols=n_cols, squeeze=False)

        fig.suptitle(
            f"Repo: {repo.repo_name}/{repo.experiment}",
        )

        fig.set_size_inches(
            w=cell_size[0] * n_cols,
            h=cell_size[1] * n_rows,
        )

        fig.subplots_adjust(
            wspace=wspace,
            hspace=hspace,
        )

        for idx, feature in enumerate(features_2_draw):
            row_idx, col_idx = idx // n_cols, idx % n_cols

            for split in all_splits:
                split_df = df[df[Visualizer.SPLIT_COL] == split]
                if split_df.empty:
                    continue

                grouped_df = split_df.groupby(Visualizer.EPOCH_COL)
                y_data = grouped_df[feature].mean()
                x_data = y_data.index

                if np.all(np.isnan(y_data)):
                    continue

                axs[row_idx, col_idx].plot(
                    x_data, y_data,
                    label=f"{split}",
                )

            axs[row_idx, col_idx].set_xlabel(Visualizer.EPOCH_COL)
            axs[row_idx, col_idx].set_ylabel(feature)
            axs[row_idx, col_idx].legend()

        for idx in range(len(features_2_draw), n_cols * n_rows):
            row_idx, col_idx = idx // n_cols, idx % n_cols
            fig.delaxes(axs[row_idx, col_idx])

        plt.show()

    @staticmethod
    def visualize_comparison(
            repos: List[Repo],
            style_no: int = 12,
            cell_size: Tuple[float, float] = (7.0, 2.5),
            wspace: float = 1 / 5,
            hspace: float = 1 / 3,
    ):
        if not repos:
            print_log(title="Visualizer", content="No repositories to compare")
            return

        all_features_set = set()
        for repo in repos:
            all_features_set.update(Visualizer._feature_columns(repo.observer.get_pandas().columns))

        all_features = sorted(all_features_set)
        if not all_features:
            print_log(title="Visualizer", content="No tracked features to compare")
            return

        plt.style.use(
            plt.style.available[style_no]
        )

        all_splits = ['train', 'val']
        n_cols = len(all_splits)
        n_rows = len(all_features)

        fig, axs = plt.subplots(
            nrows=n_rows,
            ncols=n_cols,
            squeeze=False,
        )

        fig.set_size_inches(
            w=cell_size[0] * n_cols,
            h=cell_size[1] * n_rows,
        )

        fig.subplots_adjust(
            wspace=wspace,
            hspace=hspace,
        )

        fig.suptitle(
            "Repos: " + ", ".join([r.repo_name + '/' + r.experiment for r in repos])
        )

        for row_idx, feature in enumerate(all_features):
            for col_idx, col in enumerate(all_splits):
                flag_del_cell = True

                for repo in repos:
                    df = repo.observer.get_pandas()
                    if df.empty or feature not in df.columns:
                        continue

                    split_df = df[df[Visualizer.SPLIT_COL] == col]
                    if split_df.empty:
                        continue

                    grouped_df = split_df.groupby(Visualizer.EPOCH_COL)
                    y_data = grouped_df[feature].mean()
                    x_data = y_data.index

                    if np.all(np.isnan(y_data)):
                        continue

                    flag_del_cell = False
                    axs[row_idx, col_idx].plot(
                        x_data, y_data,
                        label=f"{repo.repo_name}/{repo.experiment}",
                    )

                if flag_del_cell:
                    fig.delaxes(axs[row_idx, col_idx])
                else:
                    axs[row_idx, col_idx].set_xlabel(Visualizer.EPOCH_COL)
                    axs[row_idx, col_idx].set_ylabel(f"{col} {feature}")
                    axs[row_idx, col_idx].legend()

        plt.show()

    @staticmethod
    def visualize_experiments(
            repo_name: str,
            style_no: int = 12,
            cell_size: Tuple[float, float] = (7.0, 2.5),
            wspace: float = 1 / 5,
            hspace: float = 1 / 3,
            huggingface_repo_id: str | None = None,
            exclude: set[str] | tuple[str, ...] = (
                    '.cache',
            )
    ):
        folders = [
            name for name in os.listdir(repo_name)
            if os.path.isdir(os.path.join(repo_name, name))
        ]

        folders = list(set(folders) - set(exclude))

        print_log(
            title='Experiments',
            content=", ".join(folders),
        )

        repos: list[Repo] = [
            Repo(
                repo_name=repo_name,
                experiment=e,
                huggingface_repo_id=huggingface_repo_id
            )
            for e in folders
        ]

        Visualizer.visualize_comparison(
            repos=repos,
            style_no=style_no,
            cell_size=cell_size,
            wspace=wspace,
            hspace=hspace,
        )
