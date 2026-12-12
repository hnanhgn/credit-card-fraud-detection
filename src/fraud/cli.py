import argparse

from .ensemble import blend
from .outputs import config, history
from .train import train


def main():
    parser = argparse.ArgumentParser(description="S6E11 credit card fraud experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("train")
    one.add_argument("name")
    one.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    one.add_argument("--trials", type=int, default=0)
    one.add_argument("--groups", nargs="+")
    pipeline = commands.add_parser("pipeline")
    combine = commands.add_parser("blend")
    combine.add_argument(
        "runs", nargs="+", help="Input folders in the order specified by the ensemble config"
    )
    report = commands.add_parser("results")
    for cmd in (pipeline, combine):
        cmd.add_argument("--ensemble", choices=["three_models", "lightgbm"], default="three_models")
    for cmd in (one, pipeline, combine, report):
        cmd.add_argument(
            "--quick", action="store_true", help="5000 train / 1000 test, 12 boosting rounds"
        )
    args = parser.parse_args()
    if args.command == "results":
        print(history(args.quick).to_string(index=False))
        return
    if args.command == "train":
        if args.trials < 0:
            parser.error("trials must be non-negative")
        path = train(
            args.name, quick=args.quick, device=args.device, trials=args.trials, groups=args.groups
        )
    else:
        models = config(args.ensemble)["models"]
        if args.command == "pipeline":
            runs = {name: train(name, quick=args.quick) for name in models}
        else:
            if len(args.runs) != len(models):
                parser.error(f"Provide folders for {models}")
            runs = dict(zip(models, args.runs))
        path = blend(runs, name=args.ensemble, quick=args.quick)
    print(path)
    print((path / "metrics.json").read_text(encoding="utf-8"))
