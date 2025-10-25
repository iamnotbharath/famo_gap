from argparse import ArgumentParser
import os

import csv
import json
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from tqdm import trange, tqdm
import wandb

from experiments.quantum_chemistry.models import Net
from experiments.quantum_chemistry.utils import (
    Complete,
    MyTransform,
    delta_fn,
    multiply_indx,
)
from experiments.quantum_chemistry.utils import target_idx as targets
from experiments.utils import (
    common_parser,
    extract_weight_method_parameters_from_args,
    get_device,
    set_logger,
    set_seed,
    str2bool,
)
from methods.weight_methods import WeightMethods

set_logger()


@torch.no_grad()
def evaluate(model, loader, std, scale_target):
    model.eval()
    data_size = 0.0
    task_losses = 0.0
    for i, data in enumerate(loader):
        data = data.to(device)
        out = model(data)
        if scale_target:
            task_losses += F.l1_loss(
                out * std.to(device), data.y * std.to(device), reduction="none"
            ).sum(
                0
            )  # MAE
        else:
            task_losses += F.l1_loss(out, data.y, reduction="none").sum(0)  # MAE
        data_size += len(data.y)

    model.train()

    avg_task_losses = task_losses / data_size

    # Report meV instead of eV.
    avg_task_losses = avg_task_losses.detach().cpu().numpy()
    avg_task_losses[multiply_indx] *= 1000

    delta_m = delta_fn(avg_task_losses)
    return dict(
        avg_loss=avg_task_losses.mean(),
        avg_task_losses=avg_task_losses,
        delta_m=delta_m,
    )


def main(
    data_path: str,
    batch_size: int,
    device: torch.device,
    method: str,
    weight_method_params: dict,
    lr: float,
    method_params_lr: float,
    n_epochs: int,
    targets: list = None,
    scale_target: bool = True,
    main_task: int = None,
    train_subset: int = -1,
    val_subset: int = -1,
    test_subset: int = -1,
    num_workers: int = 0,
):
    dim = 64
    model = Net(n_tasks=len(targets), num_features=11, dim=dim).to(device)

    transform = T.Compose([MyTransform(targets), Complete(), T.Distance(norm=False)])
    dataset = QM9(data_path, transform=transform).shuffle()

    # Split datasets.
    def _select_range(start: int, count: int):
        if count is None or count < 0:
            return dataset[start:]
        end = start + count
        return dataset[start:end]

    test_dataset = _select_range(0, test_subset)
    val_dataset = _select_range(10000, val_subset)
    train_dataset = _select_range(20000, train_subset)

    std = None
    if scale_target:
        mean = train_dataset.data.y[:, targets].mean(dim=0, keepdim=True)
        std = train_dataset.data.y[:, targets].std(dim=0, keepdim=True)

        dataset.data.y[:, targets] = (dataset.data.y[:, targets] - mean) / std

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    weight_method = WeightMethods(
        method,
        n_tasks=len(targets),
        device=device,
        **weight_method_params[method],
    )

    optimizer = torch.optim.Adam(
        [
            dict(params=model.parameters(), lr=lr),
            dict(params=weight_method.parameters(), lr=method_params_lr),
        ],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.7, patience=5, min_lr=0.00001
    )

    epoch_iterator = trange(n_epochs)

    best_val = np.inf
    best_test = np.inf
    best_test_delta = np.inf
    best_val_delta = np.inf
    best_test_results = None
    best_epoch = -1

    avg_cost = np.zeros([n_epochs, 13*2], dtype=np.float32)
    deltas = np.zeros([n_epochs], dtype=np.float32)

    # some extra statistics we save during training
    loss_list = []
    epoch_records = []
    initial_lr = optimizer.param_groups[0]["lr"]

    for epoch in epoch_iterator:
        lr = scheduler.optimizer.param_groups[0]["lr"]
        for j, data in enumerate(
            tqdm(train_loader, leave=False, desc="train batches")
        ):
            model.train()

            data = data.to(device)
            optimizer.zero_grad()

            out, features = model(data, return_representation=True)

            losses = F.mse_loss(out, data.y, reduction="none").mean(0)

            loss, extra_outputs = weight_method.backward(
                losses=losses,
                shared_parameters=list(model.shared_parameters()),
                task_specific_parameters=list(model.task_specific_parameters()),
                last_shared_parameters=list(model.last_shared_parameters()),
                representation=features,
            )

            loss_list.append(losses.detach().cpu())
            optimizer.step()

            if "famo" in args.method:
                with torch.no_grad():
                    out_ = model(data, return_representation=False)
                    new_losses = F.mse_loss(out_, data.y, reduction="none").mean(0)
                    weight_method.method.update(new_losses.detach())

        val_loss_dict = evaluate(model, val_loader, std=std, scale_target=scale_target)
        test_loss_dict = evaluate(
            model, test_loader, std=std, scale_target=scale_target
        )
        val_loss = val_loss_dict["avg_loss"]
        val_delta = val_loss_dict["delta_m"]
        test_loss = test_loss_dict["avg_loss"]
        test_delta = test_loss_dict["delta_m"]

        if method == "stl":
            best_val_criteria = val_loss_dict["avg_task_losses"][main_task] <= best_val
        else:
            best_val_criteria = val_delta <= best_val_delta

        if best_val_criteria:
            best_val = val_loss
            best_test = test_loss
            best_test_results = test_loss_dict
            best_val_delta = val_delta
            best_test_delta = test_delta
            best_epoch = epoch

        avg_cost[epoch,0] = val_loss
        avg_cost[epoch,1] = val_delta
        avg_cost[epoch,2:2+11] = val_loss_dict["avg_task_losses"]
        avg_cost[epoch,13] = test_loss
        avg_cost[epoch,14:14+11] = test_loss_dict["avg_task_losses"]
        deltas[epoch] = test_delta

        epoch_records.append(
            dict(
                epoch=epoch,
                lr=lr,
                train_loss=float(losses.mean().item()),
                val_loss=float(val_loss),
                val_delta=float(val_delta),
                test_loss=float(test_loss),
                test_delta=float(test_delta),
                best_val=float(best_val),
                best_val_delta=float(best_val_delta),
                best_test=float(best_test),
                best_test_delta=float(best_test_delta),
            )
        )

        # for logger
        epoch_iterator.set_description(
            f"epoch {epoch} | lr={lr} | train loss {losses.mean().item():.3f} | val loss: {val_loss:.3f} | "
            f"test loss: {test_loss:.3f} | best test loss {best_test:.3f} | best_test_delta {best_test_delta:.3f}"
        )

        if wandb.run is not None:
            wandb.log({"Learning Rate": lr}, step=epoch)
            wandb.log({"Train Loss": losses.mean().item()}, step=epoch)
            wandb.log({"Val Loss": val_loss}, step=epoch)
            wandb.log({"Val Delta": val_delta}, step=epoch)
            wandb.log({"Test Loss": test_loss}, step=epoch)
            wandb.log({"Test Delta": test_delta}, step=epoch)
            wandb.log({"Best Test Loss": best_test}, step=epoch)
            wandb.log({"Best Test Delta": best_test_delta}, step=epoch)

        scheduler.step(
            val_loss_dict["avg_task_losses"][main_task]
            if method == "stl"
            else val_delta
        )

        if "famo" in args.method:
            if args.scale_y:
                name = (
                    f"{args.method}_gamma{args.gamma}_epochs{n_epochs}_"
                    f"wlr{args.method_params_lr}_scale_sd{args.seed}"
                )
            else:
                name = (
                    f"{args.method}_gamma{args.gamma}_epochs{n_epochs}_"
                    f"wlr{args.method_params_lr}_sd{args.seed}"
                )
        elif "stl" in args.method:
            name = f"{args.method}_epochs{n_epochs}_task{args.main_task}_sd{args.seed}"
        else:
            name = f"{args.method}_epochs{n_epochs}_sd{args.seed}"

        os.makedirs("./save", exist_ok=True)

        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        run_dir = os.path.join("save", name, timestamp)
        os.makedirs(run_dir, exist_ok=True)

        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(
                dict(
                    method=method,
                    gamma=getattr(args, "gamma", None),
                    initial_lr=initial_lr,
                    method_params_lr=method_params_lr,
                    batch_size=batch_size,
                    n_epochs=n_epochs,
                    train_subset=train_subset,
                    val_subset=val_subset,
                    test_subset=test_subset,
                    num_workers=num_workers,
                    seed=args.seed,
                    scale_target=scale_target,
                    main_task=main_task,
                    device=str(device),
                ),
                f,
                indent=2,
            )

        metrics_path = os.path.join(run_dir, "metrics.csv")
        metrics_fieldnames = [
            "epoch",
            "lr",
            "train_loss",
            "val_loss",
            "val_delta",
            "test_loss",
            "test_delta",
            "best_val",
            "best_val_delta",
            "best_test",
            "best_test_delta",
        ]
        with open(metrics_path, "w", newline="") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=metrics_fieldnames)
            writer.writeheader()
            for record in epoch_records:
                writer.writerow(record)

        summary_lines = [
            f"Run name: {name}",
            f"Timestamp (UTC): {timestamp}",
            f"Total epochs: {n_epochs}",
            f"Best validation delta observed at epoch {best_epoch}: {best_val_delta:.6f}",
            f"Corresponding test delta: {best_test_delta:.6f}",
            f"Validation loss at that epoch: {best_val:.6f}",
            f"Test loss at that epoch: {best_test:.6f}",
            "Interpretation:",
            "  • Lower delta values indicate more balanced task performance.",
            "  • Compare these numbers across gamma settings to identify trends.",
        ]
        with open(os.path.join(run_dir, "summary.txt"), "w") as f:
            f.write("\n".join(summary_lines))

        torch.save({
            "avg_cost": avg_cost,
            "losses": loss_list,
            "delta_m": deltas,
        }, os.path.join(run_dir, f"{name}.stats"))


if __name__ == "__main__":
    parser = ArgumentParser("QM9", parents=[common_parser])
    parser.set_defaults(
        data_path=os.path.join(os.getcwd(), "dataset"),
        lr=1e-3,
        n_epochs=1,
        batch_size=120,
        method="famo",
        num_workers=4,
        train_subset=10000,
        val_subset=2000,
        test_subset=2000,
    )
    parser.add_argument("--scale-y", default=False, type=str2bool)
    parser.add_argument("--wandb_project", type=str, default=None, help="Name of Weights & Biases Project.")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Name of Weights & Biases Entity.")
    parser.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        help="Number of data-loading workers to use (set to 0 if you hit multiprocessing issues).",
    )
    parser.add_argument(
        "--train-subset",
        dest="train_subset",
        type=int,
        help="Number of training graphs from the QM9 split to use (-1 keeps the full split).",
    )
    parser.add_argument(
        "--val-subset",
        dest="val_subset",
        type=int,
        help="Number of validation graphs from the QM9 split to use (-1 keeps the full split).",
    )
    parser.add_argument(
        "--test-subset",
        dest="test_subset",
        type=int,
        help="Number of test graphs from the QM9 split to use (-1 keeps the full split).",
    )
    default_args = parser.parse_args([])
    args = parser.parse_args()

    locked_parameters = {
        key
        for key in vars(default_args).keys()
        if key not in {"gamma", "n_epochs", "wandb_project", "wandb_entity"}
    }

    for key in locked_parameters:
        if getattr(args, key) != getattr(default_args, key):
            raise ValueError(
                f"Parameter '{key}' is locked. Only '--gamma' may be changed via CLI."
            )

    # set seed
    set_seed(args.seed)

    if args.wandb_project is not None:
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, config=args)

    weight_method_params = extract_weight_method_parameters_from_args(args)

    device = get_device(gpus=args.gpu)
    main(
        data_path=args.data_path,
        batch_size=args.batch_size,
        device=device,
        method=args.method,
        weight_method_params=weight_method_params,
        lr=args.lr,
        method_params_lr=args.method_params_lr,
        n_epochs=args.n_epochs,
        targets=targets,
        scale_target=args.scale_y,
        main_task=args.main_task,
        train_subset=args.train_subset,
        val_subset=args.val_subset,
        test_subset=args.test_subset,
        num_workers=args.num_workers,
    )

    if wandb.run is not None:
        wandb.finish()
